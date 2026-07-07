# features/extend_features.py
import pandas as pd
import numpy as np
import os

# ---------------------------------
# CONFIG
# ---------------------------------

INPUT_FILES = [
    "outputs/XAUUSD_M5_extended.csv",
    "outputs/XAUUSD_M15_extended.csv"
]

CANDLE_BLOCKS = [3, 4, 5]
FUTURE_N = [3, 4, 5]

BASE_FEATURE_COLS = [
    "BodySize",
    "BodyToRange",
    "UpperWickRatio",
    "LowerWickRatio",
    "Range",
    "VolumeRatio",
    "CandleType",
    "HighVolume",
    "ConsecHigherVolume"
]

# ---------------------------------
# Target direction
# ---------------------------------

def get_direction(df, i, n):
    if i + n >= len(df):
        return np.nan
    return int(df['Close'].iloc[i + n] > df['Close'].iloc[i])

# ---------------------------------
# Dataset builder
# ---------------------------------

def build_dataset(df, candles, future_n, feature_cols):
    rows = []
    n_rows = len(df)

    for i in range(candles - 1, n_rows - future_n):
        row = {}

        for c in range(candles):
            idx = i - (candles - 1 - c)

            for col in feature_cols:
                row[f"{col}_{c+1}"] = df[col].iloc[idx]

            row[f"Hour_{c+1}"] = df['Hour'].iloc[idx]
            row[f"Minute_{c+1}"] = df['Minute'].iloc[idx]
            row[f"Day_{c+1}"] = df['Day'].iloc[idx]
            row[f"Month_{c+1}"] = df['Month'].iloc[idx]

        target = get_direction(df, i, future_n)
        if np.isnan(target):
            continue

        row["Target"] = target
        rows.append(row)

    return pd.DataFrame(rows)

# ---------------------------------
# Run
# ---------------------------------

if __name__ == "__main__":
    out_folder = "ml_datasets/scenario2_extended"
    os.makedirs(out_folder, exist_ok=True)

    for file in INPUT_FILES:
        df = pd.read_csv(file)

        # Detect ATR columns automatically
        atr_cols = [col for col in df.columns if col.startswith("ATR_")]

        feature_cols = BASE_FEATURE_COLS + atr_cols

        tf = file.split("_")[1]  # M5 or M15

        for c in CANDLE_BLOCKS:
            for n in FUTURE_N:
                dataset = build_dataset(df, c, n, feature_cols)
                if dataset.empty:
                    continue

                out_file = f"{out_folder}/scenario2_{tf}_{c}candles_future{n}.csv"
                dataset.to_csv(out_file, index=False)
                print(f"Saved → {out_file}   Rows: {len(dataset)}")
