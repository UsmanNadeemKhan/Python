# testing/predict.py

import xgboost as xgb
import pandas as pd
import numpy as np
import time
import os
import sys

# Allow importing your feature calculator
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from features.calc_features import calculate_candle_features

MODEL_PATH = "models/scenario1_xgb.json"

INPUT_FILE = "C:/ML_Trading/input.csv"
OUTPUT_FILE = "C:/ML_Trading/output.txt"

CONF_THRESHOLD = 0.80
NUM_CANDLES = 3

FEATURE_COLS = [
    "BodySize", "BodyToRange", "UpperWickRatio", "LowerWickRatio",
    "Range", "VolumeRatio", "CandleType", "HighVolume", "ConsecHigherVolume"
]

print("✅ Python ML bridge running...")

# Load model once
model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)

while True:
    try:
        if os.path.exists(INPUT_FILE):

            # ---------------- READ CANDLE DATA FROM MT5 ----------------
            df = pd.read_csv(INPUT_FILE)

            # Expecting columns: Time, Open, High, Low, Close, Volume
            df["Time"] = pd.to_datetime(df["Time"])
            df = calculate_candle_features(df, lookback_volume=NUM_CANDLES)

            # Add time features
            df["Hour"] = df["Time"].dt.hour
            df["Minute"] = df["Time"].dt.minute
            df["Day"] = df["Time"].dt.day
            df["Month"] = df["Time"].dt.month

            # ---------------- BUILD MODEL INPUT ROW ----------------
            row = {}
            ordered_columns = []

            for c in range(NUM_CANDLES):
                for col in FEATURE_COLS:
                    name = f"{col}_{c+1}"
                    row[name] = df[col].iloc[c]
                    ordered_columns.append(name)

                for tcol in ["Hour", "Minute", "Day", "Month"]:
                    name = f"{tcol}_{c+1}"
                    row[name] = df[tcol].iloc[c]
                    ordered_columns.append(name)

            X_live = pd.DataFrame([row])[ordered_columns]

            # ---------------- PREDICTION ----------------
            proba = model.predict_proba(X_live)[0]
            confidence = float(np.max(proba))
            direction = "BUY" if np.argmax(proba) == 1 else "SELL"

            if confidence < CONF_THRESHOLD:
                decision = "NO_TRADE"
            else:
                decision = direction

            # ---------------- WRITE RESULT FOR MT5 ----------------
            with open(OUTPUT_FILE, "w") as f:
                f.write(f"{decision},{round(confidence,3)}")

            os.remove(INPUT_FILE)  # mark as processed

    except Exception as e:
        print("Prediction error:", e)

    time.sleep(0.1)
