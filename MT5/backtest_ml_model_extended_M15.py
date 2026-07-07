import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import datetime
import os
import matplotlib.pyplot as plt
import sys
import os

# Add parent folder to Python path so 'features' can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from features.calc_features import calculate_candle_features

# ------------------------- CONFIG -------------------------
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M15
NUM_CANDLES = 3
FUTURE_N = 3
CONF_THRESHOLD = 0.8
COOLDOWN_CANDLES = 1
SL_MAX_POINTS = 400
TP_MAX_POINTS = 1500
TRAILING = False  # True = dynamic trailing, False = fixed SL
START_BALANCE = 100.0
equity = START_BALANCE

LOG_FILE = "logs/backtest_logs.csv"
HOURLY_FILE = "logs/backtest_hourly_summary.csv"
DAILY_FILE = "logs/backtest_daily_summary.csv"
MODEL_FILE = "models/scenario2_extended_xgb_M15.json"

os.makedirs("logs", exist_ok=True)

# ------------------------- INIT MT5 -------------------------
if not mt5.initialize():
    raise ConnectionError(f"MT5 init failed: {mt5.last_error()}")
print("MT5 backtest starting...")

# ------------------------- FETCH DATA -------------------------
start_date = datetime(2025, 11, 1)
end_date = datetime(2026, 1, 28)

rates = mt5.copy_rates_range(SYMBOL, TIMEFRAME, start_date, end_date)
mt5.shutdown()

df = pd.DataFrame(rates)
df["Time"] = pd.to_datetime(df["time"], unit="s")
df = df.rename(columns={
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "tick_volume": "Volume"
})

# ------------------------- FEATURES -------------------------
df = calculate_candle_features(df, lookback_volume=NUM_CANDLES)
df = df[df["Time"] >= start_date]
df.reset_index(drop=True, inplace=True)

# ------------------------- ATR CALCULATION -------------------------
def compute_atr(data, period):
    high_low = data["High"] - data["Low"]
    high_close = np.abs(data["High"] - data["Close"].shift())
    low_close = np.abs(data["Low"] - data["Close"].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = true_range.rolling(period).mean()
    return atr

df["ATR_8"] = compute_atr(df, 8)
df["ATR_480"] = compute_atr(df, 480)

# Drop initial NaNs caused by ATR rolling
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)


# ------------------------- LOAD MODEL -------------------------
model = xgb.XGBClassifier()
model.load_model(MODEL_FILE)

# ------------------------- PREBUILD ML INPUTS FOR SPEED -------------------------
feature_cols = [
    "BodySize","BodyToRange","UpperWickRatio","LowerWickRatio",
    "Range","VolumeRatio","CandleType","HighVolume","ConsecHigherVolume",
    "ATR_480","ATR_8"
]
time_cols = ["Hour","Minute","Day","Month"]

rows = []
loop_indices = []

for i in range(NUM_CANDLES - 1, len(df) - FUTURE_N - 1):
    row = {}
    for c in range(NUM_CANDLES):
        idx = i - (NUM_CANDLES - 1 - c)
        for col in feature_cols:
            row[f"{col}_{c+1}"] = df[col].iloc[idx]
        for tcol in time_cols:
            row[f"{tcol}_{c+1}"] = df[tcol].iloc[idx]
    rows.append(row)
    loop_indices.append(i)

X_all = pd.DataFrame(rows)
probas_all = model.predict_proba(X_all)
conf_all = np.max(probas_all, axis=1)
dir_all = np.where(np.argmax(probas_all, axis=1) == 1, "BUY", "SELL")

# ------------------------- BACKTEST LOOP -------------------------
active_trade_index = -1
results = []
equity_curve = []

consec_wins = 0
consec_losses = 0
max_consec_wins = 0
max_consec_losses = 0

for k, i in enumerate(loop_indices):
    if i - active_trade_index < COOLDOWN_CANDLES:
        continue

    confidence = conf_all[k]
    direction = dir_all[k]
    if confidence < CONF_THRESHOLD:
        continue

    trade_type = "ModelBased"
    entry_idx = i + 1
    entry_price = df["Open"].iloc[entry_idx]

    sl_price = entry_price - SL_MAX_POINTS*0.01 if direction=="BUY" else entry_price + SL_MAX_POINTS*0.01
    tp_price = entry_price + TP_MAX_POINTS*0.01 if direction=="BUY" else entry_price - TP_MAX_POINTS*0.01

    close_reason = "Target_Horizon"
    profit_value = 0
    exit_idx = entry_idx

    trailing_stages_bt = {}
    POINT_VALUE = 0.01

    # ------------------------- TRADE LOOP -------------------------
    for j in range(FUTURE_N):
        idx = entry_idx + j
        if idx >= len(df):
            break
        high = df["High"].iloc[idx]
        low = df["Low"].iloc[idx]

        if TRAILING:
            thresholds = [400, 800, 1200, 1600, 2000]
            last_stage = trailing_stages_bt.get(entry_idx, 0)

            if direction == "BUY":
                current_profit_points = (high - entry_price) * 100
                crossed = max([t for t in thresholds if current_profit_points >= t], default=0)
                if crossed > last_stage:
                    trailing_stages_bt[entry_idx] = crossed
                    sl_price = max(sl_price, entry_price + max(0, crossed - 400)*0.01)
            else:
                current_profit_points = (entry_price - low) * 100
                crossed = max([t for t in thresholds if current_profit_points >= t], default=0)
                if crossed > last_stage:
                    trailing_stages_bt[entry_idx] = crossed
                    sl_price = min(sl_price, entry_price - max(0, crossed - 400)*0.01)

        # TP/SL check
        if direction=="BUY":
            if high >= tp_price:
                profit_value = (min(high,tp_price)-entry_price)*100*POINT_VALUE
                close_reason="TP_hit"; exit_idx=idx; break
            elif low <= sl_price:
                profit_value = (sl_price-entry_price)*100*POINT_VALUE
                close_reason="SL_hit"; exit_idx=idx; break
        else:
            if low <= tp_price:
                profit_value = (entry_price-max(low,tp_price))*100*POINT_VALUE
                close_reason="TP_hit"; exit_idx=idx; break
            elif high >= sl_price:
                profit_value = (entry_price-sl_price)*100*POINT_VALUE
                close_reason="SL_hit"; exit_idx=idx; break

    # Target horizon if no TP/SL
    if close_reason=="Target_Horizon":
        final_idx = min(entry_idx + FUTURE_N - 1, len(df)-1)
        exit_price = df["Close"].iloc[final_idx]
        profit_value = ((exit_price-entry_price) if direction=="BUY" else (entry_price-exit_price))*100*POINT_VALUE
        exit_idx = final_idx

    # ------------------------- UPDATE EQUITY -------------------------
    equity += profit_value
    equity_curve.append(equity)

    if profit_value>0:
        consec_wins+=1; consec_losses=0
    else:
        consec_losses+=1; consec_wins=0
    max_consec_wins = max(max_consec_wins, consec_wins)
    max_consec_losses = max(max_consec_losses, consec_losses)

    results.append({
        "Time": df["Time"].iloc[entry_idx],
        "Hour": df["Time"].iloc[entry_idx].hour,
        "DayOfWeek": df["Time"].iloc[entry_idx].day_name(),
        "Direction": direction,
        "ProfitValue": round(profit_value,3),
        "Confidence": round(confidence,3),
        "CloseReason": close_reason,
        "Equity": round(equity,3),
        "TradeType": trade_type,
        "EntryPrice": entry_price,
        "ExitPrice": df["Close"].iloc[exit_idx]
    })

    active_trade_index = i

# ------------------------- RESULTS -------------------------
df_results = pd.DataFrame(results)
df_results.to_csv(LOG_FILE, index=False)

# ------------------------- METRICS -------------------------
wins_df = df_results[df_results["ProfitValue"]>0]
loss_df = df_results[df_results["ProfitValue"]<0]
avg_win = wins_df["ProfitValue"].mean() if not wins_df.empty else 0
avg_loss = -loss_df["ProfitValue"].mean() if not loss_df.empty else 0
profit_factor = (wins_df["ProfitValue"].sum()/abs(loss_df["ProfitValue"].sum()) if not loss_df.empty else np.inf)
equity_series = pd.Series(equity_curve)
max_drawdown = (equity_series.cummax() - equity_series).max()

# ------------------------- HOURLY AND DAILY -------------------------
hour_stats = df_results.groupby("Hour").agg(
    total_trades=("ProfitValue","count"),
    wins=("ProfitValue", lambda x: (x>0).sum()),
    gross_profit=("ProfitValue", lambda x: x[x>0].sum()),
    gross_loss=("ProfitValue", lambda x: (-x[x<0]).sum()),
    net_profit=("ProfitValue","sum")
)
hour_stats["win_rate"] = (hour_stats["wins"]/hour_stats["total_trades"]).round(3)
hour_stats.to_csv(HOURLY_FILE)

day_stats = df_results.groupby("DayOfWeek").agg(
    total_trades=("ProfitValue","count"),
    wins=("ProfitValue", lambda x: (x>0).sum()),
    gross_profit=("ProfitValue", lambda x: x[x>0].sum()),
    gross_loss=("ProfitValue", lambda x: x[x<0].abs().sum()),
    net_profit=("ProfitValue","sum")
)
day_stats = day_stats.reindex(["Monday","Tuesday","Wednesday","Thursday","Friday"])
day_stats["win_rate"] = (day_stats["wins"]/day_stats["total_trades"]).round(3)
day_stats.to_csv(DAILY_FILE)

# ------------------------- DAILY STATISTICS -------------------------
daily_stats = df_results.groupby(df_results["Time"].dt.date).agg(
    daily_profit=("ProfitValue","sum"),
    max_profit=("ProfitValue","max"),
    max_loss=("ProfitValue","min")
)
daily_stats.to_csv(DAILY_FILE, mode='w')

# ------------------------- SUMMARY -------------------------
print("\n=== BACKTEST SUMMARY ===")
print(f"Total Trades: {len(df_results)}, Final Equity: {round(equity,2)}, Max Drawdown: {round(max_drawdown,3)}")
print(f"Avg Win: {round(avg_win,3)}, Avg Loss: {round(avg_loss,3)}, Profit Factor: {round(profit_factor,3)}")
print(f"Max Consecutive Wins: {max_consec_wins}, Max Consecutive Losses: {max_consec_losses}")

print("\n=== HOURLY PERFORMANCE ===")
print(hour_stats.sort_values("win_rate", ascending=False))

print("\n=== DAY-OF-WEEK PERFORMANCE ===")
print(day_stats)

print("\n=== DAILY P/L MAX/MIN ===")
print(daily_stats)

# ------------------------- EQUITY CURVE -------------------------
plt.ion()
plt.figure(figsize=(12,6))
plt.plot(equity_curve, color='blue', linewidth=2)
plt.title(f'Equity Curve for {SYMBOL}')
plt.xlabel('Trade Number')
plt.ylabel('Equity ($)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.axhline(START_BALANCE, color='red', linestyle='--', label='Starting Balance')
plt.legend()
plt.tight_layout()
plt.show(block=True)
