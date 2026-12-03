import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _download_if_configured(env_var_name: str, dest_path: str) -> None:
    """Download a file via gdown if a URL/ID is set in env and the local file is missing."""
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return
    url_or_id = os.environ.get(env_var_name, "").strip()
    if not url_or_id:
        return
    try:
        import gdown

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        gdown.download(url_or_id, dest_path, quiet=False, fuzzy=True)
    except Exception as exc:
        print(f"Download failed for {dest_path} ({env_var_name}): {exc}")


def load_and_preprocess_data():
    cache_file = "cache_bundle.pkl"

    # Load pre-compiled cache only if expr_clean actually has data
    if os.path.exists(cache_file):
        try:
            cached = joblib.load(cache_file)
            cached_expr = cached.get("expr_clean")
            if isinstance(cached_expr, pd.DataFrame) and not cached_expr.empty:
                print("Loading from fast local cache...")
                return cached
        except Exception as exc:
            print(f"Warning: could not read {cache_file}: {exc}")

    print("Building datasets...")
    data_dir = "Data"
    os.makedirs(data_dir, exist_ok=True)

    gdsc1_path = os.path.join(data_dir, "GDSC1_fitted_dose_response_27Oct23.xlsx")
    gdsc2_path = os.path.join(data_dir, "GDSC2_fitted_dose_response_27Oct23.xlsx")
    expr_path = os.path.join(data_dir, "rnaseq_merged_rsem_tpm_20260323.csv")
    model_list_path = os.path.join(data_dir, "Model_List.csv")

    _download_if_configured("GDSC1_URL", gdsc1_path)
    _download_if_configured("GDSC2_URL", gdsc2_path)
    _download_if_configured("RNASEQ_URL", expr_path)
    _download_if_configured("MODEL_LIST_URL", model_list_path)

    # 1. Load GDSC1 & GDSC2 Dose Response Data
    gdsc_frames = []
    if os.path.exists(gdsc1_path) and os.path.getsize(gdsc1_path) > 0:
        df_gdsc1 = pd.read_excel(gdsc1_path)
        df_gdsc1["GDSC_VERSION"] = "GDSC1"
        gdsc_frames.append(df_gdsc1)

    if os.path.exists(gdsc2_path) and os.path.getsize(gdsc2_path) > 0:
        df_gdsc2 = pd.read_excel(gdsc2_path)
        df_gdsc2["GDSC_VERSION"] = "GDSC2"
        gdsc_frames.append(df_gdsc2)

    df_gdsc = pd.concat(gdsc_frames, ignore_index=True) if gdsc_frames else pd.DataFrame()

    # 2. Load Metadata files safely
    cell_details_path = os.path.join(data_dir, "Cell_Lines_Details.xlsx")
    df_cell_details = (
        pd.read_excel(cell_details_path)
        if os.path.exists(cell_details_path) and os.path.getsize(cell_details_path) > 0
        else None
    )

    df_model_list, df_mutations = None, None
    for filename in os.listdir(data_dir):
        path = os.path.join(data_dir, filename)
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            continue
        lower_name = filename.lower()
        if "model" in lower_name and lower_name.endswith((".csv", ".xlsx")):
            df_model_list = (
                pd.read_csv(path, low_memory=False)
                if lower_name.endswith(".csv")
                else pd.read_excel(path)
            )
        if "mutation" in lower_name and lower_name.endswith((".csv", ".xlsx")):
            df_mutations = (
                pd.read_csv(path, low_memory=False)
                if lower_name.endswith(".csv")
                else pd.read_excel(path)
            )

    # 3. Load Gene Expression Matrix (RNA-Seq TPM)
    df_expr_clean = pd.DataFrame()
    scaler = StandardScaler()

    if os.path.exists(expr_path) and os.path.getsize(expr_path) > 0:
        df_expr = pd.read_csv(expr_path, low_memory=False)
        model_names = df_expr.iloc[0, 3:].astype(str).str.strip().values
        gene_symbols = df_expr.iloc[3:, 2].astype(str).str.strip().values
        expr_matrix = df_expr.iloc[3:, 3:].values.astype(float)

        df_expr_clean = pd.DataFrame(expr_matrix.T, index=model_names, columns=gene_symbols)
        df_expr_clean = df_expr_clean.loc[:, ~df_expr_clean.columns.duplicated()].fillna(0)

        if not df_expr_clean.empty:
            scaler.fit(df_expr_clean.values.astype(np.float32))

    bundle = {
        "gdsc_response": df_gdsc,
        "cell_details": df_cell_details,
        "model_list": df_model_list,
        "mutations": df_mutations,
        "expr_clean": df_expr_clean,
        "scaler": scaler,
    }

    if not df_expr_clean.empty:
        try:
            joblib.dump(bundle, cache_file)
        except Exception as exc:
            print(f"Warning: could not write {cache_file}: {exc}")

    return bundle
