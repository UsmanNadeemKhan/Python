# feature/cp_dataset_ml_revised.py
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

CANDLE_BLOCKS = [3, 4, 5]       # past candles
FUTURE_N = [1,2 ,3]               # future candles for target evaluation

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
# Target direction (revised)
# ---------------------------------
def get_direction_revised(df, i, n):
    if i + n >= len(df):
        return np.nan

    closes = df['Close'].values
    entry = closes[i]
    future = closes[i+1:i+1+n]

    buy_valid  = (future >= entry).all()   # none closed below
    sell_valid = (future <= entry).all()   # none closed above

    if buy_valid and not sell_valid:
        return 1      # BUY
    elif sell_valid and not buy_valid:
        return 0      # SELL
    else:
        return -1     # Mixed movement → neutral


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
# Past candle features (vectorized)
# ---------------------------------
def add_past_features(df, candles=3):
    df_out = pd.DataFrame()
    for c in range(candles):
        shift = candles - 1 - c
        for col in FEATURE_COLS:
            df_out[f"{col}_{c+1}"] = df[col].shift(shift)
        for tcol in ['Hour','Minute','Day','Month']:
            df_out[f"{tcol}_{c+1}"] = df[tcol].shift(shift)
    return df_out

# ---------------------------------
# Dataset builder
# ---------------------------------
def build_dataset(df, candles, future_n):
    df = df.copy()

    # vectorized past features
    df_features = add_past_features(df, candles)

    closes = df['Close'].values
    n_rows = len(df)
    targets = np.full(n_rows, np.nan)

    for i in range(n_rows - future_n):
        entry = closes[i]
        future = closes[i+1:i+1+future_n]

        buy_valid  = (future >= entry).all()
        sell_valid = (future <= entry).all()

        if buy_valid and not sell_valid:
            targets[i] = 1
        elif sell_valid and not buy_valid:
            targets[i] = 0
        else:
            targets[i] = 2  # neutral

    df['Target'] = targets
    df_final = pd.concat([df_features, df['Target']], axis=1)
    df_final.dropna(inplace=True)

    return df_final


# ---------------------------------
# Run
# ---------------------------------
if __name__ == "__main__":
    out_folder = "ml_datasets/scenario1_revised"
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
