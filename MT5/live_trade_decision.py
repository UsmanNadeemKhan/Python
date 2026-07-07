#MT5/live_trade_decision.py
import MetaTrader5 as mt5
import pandas as pd
import xgboost as xgb
from datetime import datetime, timedelta
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from features.calc_features import calculate_candle_features

# ------------------------- CONFIG -------------------------
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M5
NUM_CANDLES = 3
CONF_THRESHOLD = 0.80

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_FILE = os.path.join(BASE_DIR, "models", "scenario1_xgb.json")

FEATURE_COLS = [
    "BodySize", "BodyToRange", "UpperWickRatio", "LowerWickRatio",
    "Range", "VolumeRatio", "CandleType", "HighVolume", "ConsecHigherVolume"
]

# ------------------------- LOAD MODEL -------------------------
model = xgb.XGBClassifier()
model.load_model(MODEL_FILE)


def get_live_decision():
    try:
        utc_from = datetime.now() - timedelta(minutes=(NUM_CANDLES + 1) * 5)
        rates = mt5.copy_rates_from(SYMBOL, TIMEFRAME, utc_from, NUM_CANDLES + 1)

        if rates is None or len(rates) < NUM_CANDLES + 1:
            raise ValueError("Not enough candles fetched")

        df = pd.DataFrame(rates[:-1])
        df["Time"] = pd.to_datetime(df["time"], unit="s")
        df = df[["Time", "open", "high", "low", "close", "tick_volume"]]
        df.columns = ["Time", "Open", "High", "Low", "Close", "Volume"]
        df = df.sort_values("Time").reset_index(drop=True)

        df = calculate_candle_features(df, lookback_volume=NUM_CANDLES)

        # Add time features
        df["Hour"] = df["Time"].dt.hour
        df["Minute"] = df["Time"].dt.minute
        df["Day"] = df["Time"].dt.day
        df["Month"] = df["Time"].dt.month

        # Build row in the SAME ORDER as training
        row = {}
        ordered_columns = []
        for c in range(NUM_CANDLES):
            for col in FEATURE_COLS:
                col_name = f"{col}_{c+1}"
                row[col_name] = df[col].iloc[c]
                ordered_columns.append(col_name)
            for time_col in ["Hour", "Minute", "Day", "Month"]:
                col_name = f"{time_col}_{c+1}"
                row[col_name] = df[time_col].iloc[c]
                ordered_columns.append(col_name)

        X_live = pd.DataFrame([row])
        # Ensure same column order as during training
        X_live = X_live[ordered_columns]

        proba = model.predict_proba(X_live)[0]
        confidence = float(np.max(proba))
        direction = "BUY" if proba.argmax() == 1 else "SELL"
        allow = confidence >= CONF_THRESHOLD

        return {"allow": allow, "direction": direction, "confidence": round(confidence, 3)}

    except Exception as e:
        print("Decision error:", e)
        # Optional: print live features to debug
        try:
            print("Live features row:", X_live.iloc[0].to_dict())
        except:
            pass
        return {"allow": False, "direction": None, "confidence": 0.0}
