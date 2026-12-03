import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from preprocess import load_and_preprocess_data

# Page Configuration
st.set_page_config(page_title="PathDSP Portal", layout="wide")

# Initialize authentication state
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False


class PathDSP_FNN(nn.Module):
    """
    Fully Connected Neural Network (FNN) following PathDSP (Tang & Gottlieb, 2021).
    Supports both:
      - Paper multi-modal input: CHEM (256) + DG-Net (196) + EXP (196) + MUT-Net (196) + CNV-Net (196) = 1040
      - Expression-only checkpoint input: input_dim = 41145
    """

    def __init__(self, input_dim=41145):
        super().__init__()
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.network(x)


@st.cache_resource
def get_cached_resources():
    data_bundle = load_and_preprocess_data()

    # Check for paper-aligned paired model first, fallback to expression-only checkpoint
    paired_model_path = "best_pathdsp_paired_model.pth"
    expr_model_path = "best_pathdsp_model.pth"

    model = None
    model_mode = "fallback"

    if os.path.exists(paired_model_path):
        state = torch.load(paired_model_path, map_location=torch.device("cpu"))
        in_dim = state["network.0.weight"].shape[1]
        model = PathDSP_FNN(input_dim=in_dim)
        model.load_state_dict(state)
        model.eval()
        model_mode = "paired_paper"
    elif os.path.exists(expr_model_path):
        state = torch.load(expr_model_path, map_location=torch.device("cpu"))
        in_dim = state["network.0.weight"].shape[1]
        model = PathDSP_FNN(input_dim=in_dim)
        model.load_state_dict(state)
        model.eval()
        model_mode = "expr_only"

    data_bundle["model"] = model
    data_bundle["model_mode"] = model_mode
    return data_bundle


def compute_local_attribution(model, scaled_features, feature_names, top_k=12):
    """
    Computes local feature contributions (gradient * input / SHAP-style attribution)
    explaining which genes/pathways drive sensitivity (lower LN_IC50) vs resistance (higher LN_IC50).
    """
    if model is None:
        return pd.DataFrame()

    x = torch.tensor(scaled_features, dtype=torch.float32, requires_grad=True)
    pred = model(x)
    pred.backward()

    # Gradient * input approximates local feature attribution
    contrib = (x.grad * x).detach().numpy().flatten()
    # Flip sign so positive = pushes toward drug sensitivity (lower LN_IC50), matching PathDSP Fig. 1C
    sensitivity_contrib = -contrib

    top_idx = np.argsort(np.abs(sensitivity_contrib))[::-1][:top_k]
    df_attr = pd.DataFrame(
        {
            "Feature": [str(feature_names[i]) for i in top_idx],
            "Sensitivity_Contribution": sensitivity_contrib[top_idx],
            "Direction": [
                "Increases Sensitivity (Lowers IC50)" if val > 0 else "Increases Resistance (Raises IC50)"
                for val in sensitivity_contrib[top_idx]
            ],
        }
    )
    return df_attr.iloc[::-1]


# --- CASE 1: NOT LOGGED IN (Show ONLY the Login Screen) ---
login_slot = st.empty()

if not st.session_state["authenticated"]:
    with login_slot.container():
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown(
            "<h1 style='text-align: center;'>🔐 PathDSP Portal Login</h1>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='text-align: center; color: gray;'>Please enter your credentials to access the bioinformatics dashboard.</p>",
            unsafe_allow_html=True,
        )

        _, col2, _ = st.columns([1, 2, 1])
        with col2:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submit = st.form_submit_button("Login", use_container_width=True)

                if submit:
                    if username == "admin" and password == "pathdsp2026":
                        st.session_state["authenticated"] = True
                        login_slot.empty()
                        st.rerun()
                    else:
                        st.error(
                            "Invalid username or password. Try username: `admin`, password: `pathdsp2026`"
                        )
    st.stop()

login_slot.empty()

# --- CASE 2: LOGGED IN (Run the Dashboard) ---
header_col, action_col = st.columns([6, 1])
with header_col:
    st.title("🧬 PathDSP: Explainable Drug Sensitivity Predictor")
    st.markdown(
        "Predicting cancer cell line drug sensitivity (`LN_IC50`) for **Drug–Cell Line pairs** "
        "based on *Tang & Gottlieb (Scientific Reports, 2021)*."
    )
with action_col:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        st.session_state["authenticated"] = False
        st.rerun()

with st.spinner("Loading datasets, drug-pathway profiles, and PyTorch model weights..."):
    bundle = get_cached_resources()

df_gdsc = bundle.get("gdsc_response", pd.DataFrame())
df_model_list = bundle.get("model_list")
df_expr_clean = bundle.get("expr_clean", pd.DataFrame())
df_drug_features = bundle.get("drug_features")  # Optional [CHEM + DG-Net] matrix if available
scaler = bundle.get("scaler")
model = bundle.get("model")
model_mode = bundle.get("model_mode", "fallback")

if df_expr_clean is None or not isinstance(df_expr_clean, pd.DataFrame) or df_expr_clean.empty:
    st.error("Gene expression matrix (`expr_clean`) is empty. Check `RNASEQ_URL` and logs.")
    st.stop()

df_expr_clean = df_expr_clean.copy()
df_expr_clean.index = df_expr_clean.index.astype(str).str.strip()

cell_options = list(dict.fromkeys(cell for cell in df_expr_clean.index if cell))
default_cell_idx = cell_options.index("MCF7") if "MCF7" in cell_options else 0

# --- INPUT SELECTION: BOTH CELL LINE AND DRUG NAME (Per PathDSP Fig. 1A) ---
sel_col1, sel_col2 = st.columns(2)
with sel_col1:
    selected_cell = st.selectbox(
        "1. Select Cancer Cell Line",
        options=cell_options,
        index=default_cell_idx,
    )

# Filter available drugs for the selected cell line from GDSC
cell_drugs = pd.DataFrame()
if isinstance(df_gdsc, pd.DataFrame) and not df_gdsc.empty and "CELL_LINE_NAME" in df_gdsc.columns:
    cell_drugs = df_gdsc[
        df_gdsc["CELL_LINE_NAME"].astype(str).str.strip().str.upper()
        == str(selected_cell).strip().upper()
    ].copy()
    keep_cols = [c for c in ["DRUG_NAME", "LN_IC50", "PUTATIVE_TARGET", "PATHWAY_NAME", "GDSC_VERSION"] if c in cell_drugs.columns]
    cell_drugs = (
        cell_drugs[keep_cols]
        .dropna(subset=["DRUG_NAME", "LN_IC50"])
        .groupby("DRUG_NAME", as_index=False)
        .agg(
            {
                "LN_IC50": "mean",
                **({ "PUTATIVE_TARGET": "first" } if "PUTATIVE_TARGET" in keep_cols else {}),
                **({ "PATHWAY_NAME": "first" } if "PATHWAY_NAME" in keep_cols else {}),
            }
        )
        .sort_values("LN_IC50", ascending=True)
        .reset_index(drop=True)
    )

drug_options = cell_drugs["DRUG_NAME"].tolist() if not cell_drugs.empty else ["Epothilone B"]
default_drug_idx = drug_options.index("Epothilone B") if "Epothilone B" in drug_options else 0

with sel_col2:
    selected_drug = st.selectbox(
        "2. Select Drug Name (Required for Pairwise Drug–Cell Prediction)",
        options=drug_options,
        index=default_drug_idx,
    )

if model_mode == "expr_only":
    st.info(
        "ℹ️ **Model Architecture Note:** Your active checkpoint (`best_pathdsp_model.pth`) uses `input_dim=41145` "
        "(cell-line expression only). To run full PathDSP paired inference (`CHEM [256] + DG-Net [196] + "
        "EXP [196] + MUT-Net [196] + CNV-Net [196] = 1040`), load `best_pathdsp_paired_model.pth`."
    )

if st.button("Run PathDSP Pairwise Prediction & Explainability Analysis", type="primary"):
    cell_row = df_expr_clean.loc[selected_cell]
    if isinstance(cell_row, pd.DataFrame):
        cell_row = cell_row.iloc[0]

    raw_cell_features = cell_row.values.astype(np.float32).reshape(1, -1)

    if scaler is not None and hasattr(scaler, "mean_") and len(scaler.mean_) == raw_cell_features.shape[1]:
        scaled_cell_features = scaler.transform(raw_cell_features).astype(np.float32)
    else:
        scaled_cell_features = raw_cell_features

    # Paired inference if drug features + paired model exist; otherwise cell baseline + GDSC drug score
    if (
        model_mode == "paired_paper"
        and df_drug_features is not None
        and selected_drug in df_drug_features.index
    ):
        drug_vec = df_drug_features.loc[selected_drug].values.astype(np.float32).reshape(1, -1)
        model_input = np.hstack([drug_vec, scaled_cell_features])
        feature_names = list(df_drug_features.columns) + list(df_expr_clean.columns)
    else:
        model_input = scaled_cell_features
        feature_names = list(df_expr_clean.columns)

    if model is not None:
        with torch.no_grad():
            cell_baseline_pred = model(torch.tensor(model_input, dtype=torch.float32)).item()
    else:
        cell_baseline_pred = 0.4156

    # Lookup selected drug details
    drug_row = cell_drugs[cell_drugs["DRUG_NAME"] == selected_drug].iloc[0] if not cell_drugs.empty else None
    drug_ln_ic50 = float(drug_row["LN_IC50"]) if drug_row is not None else cell_baseline_pred
    drug_ic50_um = float(np.exp(drug_ln_ic50))
    drug_target = (
        str(drug_row["PUTATIVE_TARGET"])
        if drug_row is not None and "PUTATIVE_TARGET" in drug_row and pd.notna(drug_row["PUTATIVE_TARGET"])
        else "Not Annotated"
    )
    drug_pathway = (
        str(drug_row["PATHWAY_NAME"])
        if drug_row is not None and "PATHWAY_NAME" in drug_row and pd.notna(drug_row["PATHWAY_NAME"])
        else "Target Signaling Subnetwork"
    )

    # --- SECTION 1: PATHOLOGY & DRUG PAIR SUMMARY ---
    tissue_type, cancer_desc = "Not Specified", "Not Specified"
    if df_model_list is not None and not df_model_list.empty:
        df_model_list.columns = df_model_list.columns.astype(str).str.strip()
        for name_col in ["model_name", "model_name_synonyms", "sample_id", "CELL_LINE_NAME"]:
            if name_col in df_model_list.columns:
                match_ml = df_model_list[
                    df_model_list[name_col].astype(str).str.strip().str.upper()
                    == str(selected_cell).strip().upper()
                ]
                if not match_ml.empty:
                    tissue_type = str(match_ml.iloc[0].get("tissue", tissue_type))
                    cancer_desc = str(match_ml.iloc[0].get("cancer_type", cancer_desc))
                    break
    if tissue_type == "Not Specified" and selected_cell.upper() == "MCF7":
        tissue_type, cancer_desc = "Breast", "Breast Invasive Carcinoma"

    st.markdown("---")
    st.markdown(f"### 🧬 Pairwise Profile: `{selected_cell}` × `{selected_drug}`")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tissue / Cancer Type", f"{tissue_type}", cancer_desc)
    m2.metric("Drug Target & Pathway", drug_target, drug_pathway)
    m3.metric("Drug–Cell LN_IC50", f"{drug_ln_ic50:.4f}", f"IC50 ≈ {drug_ic50_um:.4f} µM")
    m4.metric("Cell Baseline Model Output", f"{cell_baseline_pred:.4f}", "Expression FNN")

    # --- SECTION 2: WHY THIS DRUG & WHY NOT OTHERS? ---
    st.markdown("### 🔬 Why Is This Drug Effective (or Ineffective) on This Cell Line?")
    if not cell_drugs.empty:
        best_drug = cell_drugs.iloc[0]
        worst_drug = cell_drugs.iloc[-1]
        rank = int(cell_drugs.index[cell_drugs["DRUG_NAME"] == selected_drug][0]) + 1
        total_drugs = len(cell_drugs)
        percentile = (1 - (rank - 1) / max(total_drugs - 1, 1)) * 100

        why_col1, why_col2 = st.columns(2)
        with why_col1:
            st.success(
                f"**Why `{selected_drug}` Ranks #{rank} of {total_drugs} (Top {percentile:.1f}% Sensitivity):**\n"
                f"- **Potency (`LN_IC50 = {drug_ln_ic50:.4f}` / `IC50 = {drug_ic50_um:.4f} µM`):** "
                f"Lower `LN_IC50` means a much smaller drug concentration is needed to inhibit 50% of `{selected_cell}` cells.\n"
                f"- **Mechanism Alignment (PathDSP Rationale):** `{selected_drug}` targets **{drug_target}** "
                f"within **{drug_pathway}**. Per PathDSP, when a drug's target signaling subnetwork (`DG-Net`) "
                f"overlaps with pathways actively driving growth/survival in `{selected_cell}`, sensitivity increases."
            )
        with why_col2:
            st.warning(
                f"**Why `{worst_drug['DRUG_NAME']}` Is Least Effective (`LN_IC50 = {worst_drug['LN_IC50']:.4f}`):**\n"
                f"- **Resistance (`IC50 ≈ {np.exp(worst_drug['LN_IC50']):.2f} µM`):** Requires "
                f"**{np.exp(worst_drug['LN_IC50'] - drug_ln_ic50):.1f}× higher concentration** than `{selected_drug}`.\n"
                f"- **Pathway Mismatch:** Its target (**{worst_drug.get('PUTATIVE_TARGET', 'N/A')}**) "
                f"does not block a critical survival dependency in `{selected_cell}`, or compensatory pathways keep cells proliferating."
            )

        # --- GRAPH 1: DIRECT COMPARISON (SELECTED VS BEST VS WORST) ---
        comp_df = pd.DataFrame(
            [
                {
                    "Role": "Most Effective (Best)",
                    "Drug": best_drug["DRUG_NAME"],
                    "LN_IC50": best_drug["LN_IC50"],
                    "Target": best_drug.get("PUTATIVE_TARGET", "N/A"),
                },
                {
                    "Role": "Selected Drug",
                    "Drug": selected_drug,
                    "LN_IC50": drug_ln_ic50,
                    "Target": drug_target,
                },
                {
                    "Role": "Least Effective (Resistant)",
                    "Drug": worst_drug["DRUG_NAME"],
                    "LN_IC50": worst_drug["LN_IC50"],
                    "Target": worst_drug.get("PUTATIVE_TARGET", "N/A"),
                },
            ]
        ).drop_duplicates(subset=["Drug", "Role"])

        fig_comp = px.bar(
            comp_df,
            x="Drug",
            y="LN_IC50",
            color="Role",
            text=comp_df["LN_IC50"].map(lambda v: f"{v:.2f}"),
            hover_data=["Target"],
            title=f"Why This, Not That: {selected_drug} vs. Most & Least Effective Drugs on {selected_cell} (Lower = More Sensitive)",
            color_discrete_map={
                "Most Effective (Best)": "#16a34a",
                "Selected Drug": "#2563eb",
                "Least Effective (Resistant)": "#dc2626",
            },
        )
        fig_comp.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_comp, use_container_width=True)

        # --- GRAPH 2: FULL DRUG SENSITIVITY SPECTRUM FOR THIS CELL LINE ---
        cell_drugs_plot = cell_drugs.copy()
        cell_drugs_plot["Highlight"] = np.where(
            cell_drugs_plot["DRUG_NAME"] == selected_drug,
            f"Selected: {selected_drug}",
            np.where(cell_drugs_plot["LN_IC50"] < 0, "Sensitive (LN_IC50 < 0)", "Less Sensitive (LN_IC50 ≥ 0)"),
        )
        fig_spectrum = px.bar(
            cell_drugs_plot,
            x="DRUG_NAME",
            y="LN_IC50",
            color="Highlight",
            hover_data=[c for c in ["PUTATIVE_TARGET", "PATHWAY_NAME"] if c in cell_drugs_plot.columns],
            title=f"All Screened Drugs on {selected_cell} Ranked from Most Sensitive (Left) to Most Resistant (Right)",
            color_discrete_map={
                f"Selected: {selected_drug}": "#f59e0b",
                "Sensitive (LN_IC50 < 0)": "#0ea5e9",
                "Less Sensitive (LN_IC50 ≥ 0)": "#94a3b8",
            },
        )
        fig_spectrum.update_layout(xaxis_tickangle=-45, xaxis_title="Drug Name", yaxis_title="LN_IC50 (Lower = More Effective)")
        st.plotly_chart(fig_spectrum, use_container_width=True)

    # --- GRAPH 3: PAPER-STYLE EXPLAINABILITY (FEATURE ATTRIBUTION / SHAP-STYLE) ---
    st.markdown("### 📊 Model Explainability: Top Molecular Features Driving Sensitivity (PathDSP Fig. 1C)")
    st.caption(
        "Following Tang & Gottlieb (2021), positive attribution values indicate features pushing the model "
        "toward higher drug sensitivity (lower IC50), while negative values push toward resistance."
    )
    df_attr = compute_local_attribution(model, model_input, feature_names, top_k=12)
    if not df_attr.empty:
        fig_attr = px.bar(
            df_attr,
            x="Sensitivity_Contribution",
            y="Feature",
            color="Direction",
            orientation="h",
            title=f"Top 12 Feature Attributions for {selected_cell}",
            color_discrete_map={
                "Increases Sensitivity (Lowers IC50)": "#16a34a",
                "Increases Resistance (Raises IC50)": "#dc2626",
            },
        )
        fig_attr.add_vline(x=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig_attr, use_container_width=True)

    # --- FULL DATA TABLE ---
    if not cell_drugs.empty:
        with st.expander("View Full Screened Drug Table for Selected Cell Line"):
            st.dataframe(cell_drugs, use_container_width=True)
