# feature/cp_dataset_ml.py
import pandas as pd
import numpy as np
import os

# ---------------------------------
# CONFIG
# ---------------------------------
INPUT_FILES = [
    "outputs/XAUUSD_M5_features.csv",
    "outputs/XAUUSD_M15_features.csv"
]

CANDLE_BLOCKS = [3, 4]       # how many past candles
FUTURE_N = [3, 4]            # how many candles ahead to check direction

# Features to use from candle_properties
FEATURE_COLS = [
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
    """1 if price goes up after n candles, else 0"""
    if i + n >= len(df):
        return np.nan  # skip if out of bounds
    future_close = df['Close'].iloc[i + n]
    current_close = df['Close'].iloc[i]
    return int(future_close > current_close)

# --------------------------------- 
# Time features 
# ---------------------------------

def add_time_features(df):
    df['Time'] = pd.to_datetime(df['Time'])
    df['Hour'] = df['Time'].dt.hour
    df['Minute'] = df['Time'].dt.minute
    df['Day'] = df['Time'].dt.day
    df['Month'] = df['Time'].dt.month
    return df

# ---------------------------------
# Dataset builder
# ---------------------------------
def build_dataset(df, candles, future_n):
    rows = []
    n_rows = len(df)

    for i in range(candles - 1, n_rows - future_n):
        row = {}

        # Collect features for past N candles
        for c in range(candles):
            idx = i - (candles - 1 - c)
            for col in FEATURE_COLS:
                row[f"{col}_{c+1}"] = df[col].iloc[idx]

            # Add time features
            row[f"Hour_{c+1}"] = df['Hour'].iloc[idx]
            row[f"Minute_{c+1}"] = df['Minute'].iloc[idx]
            row[f"Day_{c+1}"] = df['Day'].iloc[idx]
            row[f"Month_{c+1}"] = df['Month'].iloc[idx]


        # Target
        target = get_direction(df, i, future_n)
        if np.isnan(target):
            continue  # skip incomplete row at end
        row["Target"] = target

        rows.append(row)

    return pd.DataFrame(rows)

# ---------------------------------
# Run
# ---------------------------------
if __name__ == "__main__":
    out_folder = "ml_datasets/scenario1"
    os.makedirs(out_folder, exist_ok=True)

    for file in INPUT_FILES:
        df = pd.read_csv(file)
        df = add_time_features(df)
        
        for c in CANDLE_BLOCKS:
            for n in FUTURE_N:
                dataset = build_dataset(df, c, n)
                if dataset.empty:
                    continue

                tf = file.split("_")[1]  # M5 or M15
                out_file = f"{out_folder}/scenario1_{tf}_{c}candles_future{n}.csv"
                dataset.to_csv(out_file, index=False)
                print(f"Saved → {out_file}   Rows: {len(dataset)}")
