import pandas as pd
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_FOLDER = os.path.join(BASE_DIR, "setup_information")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
CSV_FILE = os.path.join(OUTPUT_FOLDER, "m5_without_atr.csv")


def get_next_setup_id():
    if os.path.exists(CSV_FILE):
        try:
            df_existing = pd.read_csv(CSV_FILE)
            if "setup_id" in df_existing.columns:
                return df_existing["setup_id"].max() + 1
        except:
            pass
    return 1


def save_setup_info(direction, df_candles, feature_cols, NUM_CANDLES, shap_df=None):
    setup_id = get_next_setup_id()

    # Build feature snapshot
    setup_dict = {"setup_id": setup_id, "order": direction}
    for c in range(NUM_CANDLES):
        for col in feature_cols:
            setup_dict[f"{col}_{c+1}"] = df_candles[col].iloc[c] if col in df_candles.columns else None

    # Duplicate check
    feature_columns = [f"{col}_{i+1}" for i in range(NUM_CANDLES) for col in feature_cols]
    if os.path.exists(CSV_FILE):
        df_existing = pd.read_csv(CSV_FILE)
        if set(feature_columns).issubset(df_existing.columns):
            df_compare = df_existing[feature_columns].round(3)
            new_row_series = pd.Series({k: setup_dict[k] for k in feature_columns}).round(3)
            if (df_compare == new_row_series).all(axis=1).any():
                return  # Skip identical setup

    # Save to CSV
    df_save = pd.DataFrame([setup_dict])
    df_save = df_save.reindex(sorted(df_save.columns), axis=1)  # consistent column order

    if os.path.exists(CSV_FILE):
        df_save.to_csv(CSV_FILE, mode='a', index=False, header=False)
    else:
        df_save.to_csv(CSV_FILE, index=False)

    print(f"✅ Setup info saved | setup_id: {setup_id}")