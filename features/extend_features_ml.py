#features/extend_features_ml.py
import pandas as pd
import numpy as np
import os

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

def build_dataset_vectorized(df, candles, future_n, feature_cols):
    """
    Vectorized version: no Python loops over rows or columns.
    """
    n_rows = len(df)
    if n_rows < candles + future_n:
        return pd.DataFrame()  # not enough rows

    # Shift features for past N candles
    feature_arrays = {}
    for c in range(candles):
        for col in feature_cols:
            feature_arrays[f"{col}_{c+1}"] = df[col].shift(candles - 1 - c)
        # Time features
        for t_col in ["Hour", "Minute", "Day", "Month"]:
            feature_arrays[f"{t_col}_{c+1}"] = df[t_col].shift(candles - 1 - c)

    dataset = pd.DataFrame(feature_arrays)

    # Target
    dataset["Target"] = (df["Close"].shift(-future_n) > df["Close"]).astype(int)

    # Drop rows with NaN (from shifting)
    dataset.dropna(inplace=True)
    dataset.reset_index(drop=True, inplace=True)
    return dataset

if __name__ == "__main__":
    out_folder = "ml_datasets/scenario2_extended"
    os.makedirs(out_folder, exist_ok=True)

    for file in INPUT_FILES:
        df = pd.read_csv(file)

        # Detect ATR columns automatically
        atr_cols = [col for col in df.columns if col.startswith("ATR_")]
        if not atr_cols:
            raise ValueError(f"No ATR columns found in {file}")

        feature_cols = BASE_FEATURE_COLS + atr_cols

        tf = "M5" if "M5" in file else "M15"

        # Ensure datetime columns exist
        df['Time'] = pd.to_datetime(df['Time'])
        df['Hour'] = df['Time'].dt.hour
        df['Minute'] = df['Time'].dt.minute
        df['Day'] = df['Time'].dt.day
        df['Month'] = df['Time'].dt.month

        for c in CANDLE_BLOCKS:
            for n in FUTURE_N:
                dataset = build_dataset_vectorized(df, c, n, feature_cols)
                if dataset.empty:
                    continue

                out_file = f"{out_folder}/scenario2_{tf}_{c}candles_future{n}.csv"
                dataset.to_csv(out_file, index=False)
                print(f"Saved → {out_file}   Rows: {len(dataset)}")
