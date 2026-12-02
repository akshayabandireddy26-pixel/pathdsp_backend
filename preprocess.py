import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _download_if_configured(env_var_name: str, dest_path: str) -> None:
    """Download a file via gdown if a URL/ID is set in env and the local file is missing."""
    if os.path.exists(dest_path):
        return
    url_or_id = os.environ.get(env_var_name, "").strip()
    if not url_or_id:
        return
    try:
        import gdown

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        gdown.download(url_or_id, dest_path, quiet=False, fuzzy=True)
    except Exception as exc:
        print(f"Warning: could not download {dest_path} from {env_var_name}: {exc}")


def load_and_preprocess_data():
    cache_file = "cache_bundle.pkl"

    # Load pre-compiled cache immediately if present
    if os.path.exists(cache_file):
        print("Loading from fast local cache...")
        return joblib.load(cache_file)

    print("Building datasets...")
    data_dir = "Data"
    os.makedirs(data_dir, exist_ok=True)

    # Optional: download from Google Drive if environment variables are set
    gdsc1_path = os.path.join(data_dir, "GDSC1_fitted_dose_response_27Oct23.xlsx")
    gdsc2_path = os.path.join(data_dir, "GDSC2_fitted_dose_response_27Oct23.xlsx")
    expr_path = os.path.join(data_dir, "rnaseq_merged_rsem_tpm_20260323.csv")

    _download_if_configured("GDSC1_URL", gdsc1_path)
    _download_if_configured("GDSC2_URL", gdsc2_path)
    _download_if_configured("RNASEQ_URL", expr_path)

    # 1. Load GDSC1 & GDSC2 Dose Response Data
    gdsc_frames = []
    if os.path.exists(gdsc1_path):
        df_gdsc1 = pd.read_excel(gdsc1_path)
        df_gdsc1["GDSC_VERSION"] = "GDSC1"
        gdsc_frames.append(df_gdsc1)

    if os.path.exists(gdsc2_path):
        df_gdsc2 = pd.read_excel(gdsc2_path)
        df_gdsc2["GDSC_VERSION"] = "GDSC2"
        gdsc_frames.append(df_gdsc2)

    df_gdsc = pd.concat(gdsc_frames, ignore_index=True) if gdsc_frames else pd.DataFrame()

    # 2. Load Metadata files safely
    cell_details_path = os.path.join(data_dir, "Cell_Lines_Details.xlsx")
    df_cell_details = pd.read_excel(cell_details_path) if os.path.exists(cell_details_path) else None

    df_model_list, df_mutations = None, None
    for filename in os.listdir(data_dir):
        path = os.path.join(data_dir, filename)
        if not os.path.isfile(path):
            continue
        lower_name = filename.lower()
        if "model" in lower_name and lower_name.endswith((".csv", ".xlsx")):
            df_model_list = pd.read_csv(path, low_memory=False) if lower_name.endswith(".csv") else pd.read_excel(path)
        if "mutation" in lower_name and lower_name.endswith((".csv", ".xlsx")):
            df_mutations = pd.read_csv(path, low_memory=False) if lower_name.endswith(".csv") else pd.read_excel(path)

    # 3. Load Gene Expression Matrix (RNA-Seq TPM) if present
    df_expr_clean = pd.DataFrame()
    scaler = StandardScaler()

    if os.path.exists(expr_path):
        df_expr = pd.read_csv(expr_path, low_memory=False)
        model_names = df_expr.iloc[0, 3:].values
        gene_symbols = df_expr.iloc[3:, 2].values
        expr_matrix = df_expr.iloc[3:, 3:].values.astype(float)

        df_expr_clean = pd.DataFrame(expr_matrix.T, index=model_names, columns=gene_symbols)
        df_expr_clean = df_expr_clean.loc[:, ~df_expr_clean.columns.duplicated()].fillna(0)

        if df_expr_clean.size > 0:
            scaler.fit(df_expr_clean.values.astype(np.float32))

    bundle = {
        "gdsc_response": df_gdsc,
        "cell_details": df_cell_details,
        "model_list": df_model_list,
        "mutations": df_mutations,
        "expr_clean": df_expr_clean,
        "scaler": scaler,
    }

    # Save local cache only if data was actually loaded
    if not df_expr_clean.empty or not df_gdsc.empty:
        try:
            joblib.dump(bundle, cache_file)
        except Exception as exc:
            print(f"Warning: could not write {cache_file}: {exc}")

    return bundle
