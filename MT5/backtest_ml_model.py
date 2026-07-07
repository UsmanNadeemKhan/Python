import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import datetime
import os
from features.calc_features import calculate_candle_features
import matplotlib.pyplot as plt

# ------------------------- CONFIG -------------------------
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M5
NUM_CANDLES = 3
FUTURE_N = 3
CONF_THRESHOLD = 0.8
COOLDOWN_CANDLES = 1
SL_MAX_POINTS = 500
TP_MAX_POINTS = 1500
TRAILING = True  # True = dynamic trailing, False = fixed SL
START_BALANCE = 100.0
equity = START_BALANCE

LOG_FILE = "logs/backtest_logs.csv"
HOURLY_FILE = "logs/backtest_hourly_summary.csv"
DAILY_FILE = "logs/backtest_daily_summary.csv"
MODEL_FILE = "models/scenario1_xgb.json"

os.makedirs("logs", exist_ok=True)

# ------------------------- INIT MT5 -------------------------
if not mt5.initialize():
    raise ConnectionError(f"MT5 init failed: {mt5.last_error()}")
print("MT5 backtest starting...")

# ------------------------- FETCH DATA -------------------------
start_date = datetime(2026, 1, 1)
end_date = datetime(2026, 2, 1)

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
df = df[df["Time"] >= start_date]  # Keep only candles on/after start_date
df.reset_index(drop=True, inplace=True)

# ------------------------- LOAD MODEL -------------------------
model = xgb.XGBClassifier()
model.load_model(MODEL_FILE)

# ------------------------- BACKTEST LOOP -------------------------
active_trade_index = -1
results = []
equity_curve = []

consec_wins = 0
consec_losses = 0
max_consec_wins = 0
max_consec_losses = 0

for i in range(NUM_CANDLES - 1, len(df) - FUTURE_N - 1):
    if i - active_trade_index < COOLDOWN_CANDLES:
        continue

    # --- Prepare features for model ---
    row = {}
    for c in range(NUM_CANDLES):
        idx = i - (NUM_CANDLES - 1 - c)
        for col in ["BodySize","BodyToRange","UpperWickRatio","LowerWickRatio",
                    "Range","VolumeRatio","CandleType","HighVolume","ConsecHigherVolume"]:
            row[f"{col}_{c+1}"] = df[col].iloc[idx]
        row[f"Hour_{c+1}"] = df["Hour"].iloc[idx]
        row[f"Minute_{c+1}"] = df["Minute"].iloc[idx]
        row[f"Day_{c+1}"] = df["Day"].iloc[idx]
        row[f"Month_{c+1}"] = df["Month"].iloc[idx]

    X = pd.DataFrame([row])
    proba = model.predict_proba(X)[0]
    confidence = float(np.max(proba))
    direction = "BUY" if np.argmax(proba) == 1 else "SELL"

    if confidence < CONF_THRESHOLD:
        continue

    trade_type = "ModelBased"
    entry_idx = i + 1
    entry_price = df["Open"].iloc[entry_idx]

    # --- Initial SL/TP ---
    sl_price = entry_price - SL_MAX_POINTS*0.01 if direction=="BUY" else entry_price + SL_MAX_POINTS*0.01
    tp_price = entry_price + TP_MAX_POINTS*0.01 if direction=="BUY" else entry_price - TP_MAX_POINTS*0.01

    close_reason = "Target_Horizon"
    profit_value = 0
    exit_idx = entry_idx

    # ------------------------- TRADE LOOP WITH EA-MATCHED TRAILING -------------------------
    trailing_stages_bt = {}  # key: entry_idx, value: last crossed stage

    for j in range(FUTURE_N):
        idx = entry_idx + j
        if idx >= len(df):
            break
        high = df["High"].iloc[idx]
        low = df["Low"].iloc[idx]

        POINT_VALUE = 0.01  # micro account

        if TRAILING:
            if direction == "BUY":
                # Current profit in points
                current_profit_points = (high - entry_price) * 100
                thresholds = [400, 800, 1200, 1600, 2000]
                last_stage = trailing_stages_bt.get(entry_idx, 0)
                crossed = max([t for t in thresholds if current_profit_points >= t], default=0)

                if crossed > last_stage:
                    trailing_stages_bt[entry_idx] = crossed
                    if crossed == 400:
                        sl_price = max(sl_price, entry_price)  # break-even
                    else:
                        sl_price = max(sl_price, entry_price + (crossed - 400) * 0.01)

            else:  # SELL
                current_profit_points = (entry_price - low) * 100
                thresholds = [400, 800, 1200, 1600, 2000]
                last_stage = trailing_stages_bt.get(entry_idx, 0)
                crossed = max([t for t in thresholds if current_profit_points >= t], default=0)

                if crossed > last_stage:
                    trailing_stages_bt[entry_idx] = crossed
                    if crossed == 400:
                        sl_price = min(sl_price, entry_price)  # break-even
                    else:
                        sl_price = min(sl_price, entry_price - (crossed - 400) * 0.01)

        # Check TP/SL hits
        if direction == "BUY":
            if high >= tp_price:
                profit_value = (min(high, tp_price) - entry_price) * 100 * POINT_VALUE
                close_reason = "TP_hit"
                exit_idx = idx
                break
            elif low <= sl_price:
                profit_points = (sl_price - entry_price) * 100
                profit_value = min(sl_price, entry_price) - entry_price  # always negative or 0
                profit_value *= 100 * POINT_VALUE
                close_reason = "SL_hit"
                exit_idx = idx
                break
        else:  # SELL
            if low <= tp_price:
                profit_value = (entry_price - max(low, tp_price)) * 100 * POINT_VALUE
                close_reason = "TP_hit"
                exit_idx = idx
                break
            elif high >= sl_price:
                profit_points = (entry_price - sl_price) * 100
                profit_value = entry_price - max(sl_price, entry_price)  # always negative or 0
                profit_value *= 100 * POINT_VALUE
                close_reason = "SL_hit"
                exit_idx = idx
                break

    # TARGET HORIZON check if no TP/SL hit
    if close_reason == "Target_Horizon":
        final_idx = min(entry_idx + FUTURE_N - 1, len(df) - 1)
        exit_price = df["Close"].iloc[final_idx]
        profit_points = ((exit_price - entry_price) * 100 if direction=="BUY" else (entry_price - exit_price) * 100)
        profit_value = profit_points * POINT_VALUE
        exit_idx = final_idx


    # ------------------------- UPDATE EQUITY -------------------------
    equity += profit_value
    equity_curve.append(equity)
    if profit_value > 0:
        consec_wins += 1
        consec_losses = 0
    else:
        consec_losses += 1
        consec_wins = 0
    max_consec_wins = max(max_consec_wins, consec_wins)
    max_consec_losses = max(max_consec_losses, consec_losses)

    # ------------------------- LOG TRADE -------------------------
    results.append({
        "Time": df["Time"].iloc[entry_idx],
        "Hour": df["Time"].iloc[entry_idx].hour,
        "DayOfWeek": df["Time"].iloc[entry_idx].day_name(),
        "Direction": direction,
        "ProfitValue": round(profit_value, 3),
        "Confidence": round(confidence, 3),
        "CloseReason": close_reason,
        "Equity": round(equity, 3),
        "TradeType": trade_type,
        "EntryPrice": entry_price,
        "ExitPrice": df["Close"].iloc[exit_idx]
    })

    active_trade_index = i

# ------------------------- RESULTS -------------------------
df_results = pd.DataFrame(results)
df_results.to_csv(LOG_FILE, index=False)

# ------------------------- METRICS -------------------------
wins_df = df_results[df_results["ProfitValue"] > 0]
loss_df = df_results[df_results["ProfitValue"] < 0]

avg_win = wins_df["ProfitValue"].mean() if not wins_df.empty else 0
avg_loss = -loss_df["ProfitValue"].mean() if not loss_df.empty else 0
profit_factor = (wins_df["ProfitValue"].sum() / abs(loss_df["ProfitValue"].sum()) if not loss_df.empty else np.inf)
equity_series = pd.Series(equity_curve)
max_drawdown = (equity_series.cummax() - equity_series).max()

# ------------------------- DAILY P/L SUMMARY -------------------------
# Aggregate daily P/L
daily_pl = df_results.groupby(df_results["Time"].dt.date)["ProfitValue"].sum()

no_of_profitable_days = (daily_pl > 0).sum()
no_of_losing_days = (daily_pl < 0).sum()
no_of_breakeven_days = (daily_pl == 0).sum()

print("\n=== DAILY P/L SUMMARY ===")
print(f"Profitable Days: {no_of_profitable_days}")
print(f"Losing Days: {no_of_losing_days}")
print(f"Breakeven Days: {no_of_breakeven_days}")

# ------------------------- HOUR-WISE PERFORMANCE -------------------------
hour_stats = df_results.groupby("Hour").agg(
    total_trades=("ProfitValue","count"),
    wins=("ProfitValue", lambda x: (x>0).sum()),
    gross_profit=("ProfitValue", lambda x: x[x>0].sum()),
    gross_loss=("ProfitValue", lambda x: (-x[x<0]).sum()),  # safer, always positive
    net_profit=("ProfitValue","sum")
)
hour_stats["win_rate"] = (hour_stats["wins"]/hour_stats["total_trades"]).round(3)
hour_stats.to_csv(HOURLY_FILE)

# ------------------------- DAY-WISE PERFORMANCE -------------------------
day_stats = df_results.groupby("DayOfWeek").agg(
    total_trades=("ProfitValue","count"),
    wins=("ProfitValue", lambda x: (x>0).sum()),
    gross_profit=("ProfitValue", lambda x: x[x>0].sum()),
    gross_loss=("ProfitValue", lambda x: x[x<0].abs().sum()),
    net_profit=("ProfitValue","sum")
)
day_stats["win_rate"] = (day_stats["wins"]/day_stats["total_trades"]).round(3)
day_stats = day_stats.reindex(["Monday","Tuesday","Wednesday","Thursday","Friday"])
day_stats.to_csv(DAILY_FILE)

# ------------------------- CONSECUTIVE WINS/LOSSES -------------------------
consec_wins_list, consec_losses_list = [], []
temp_wins, temp_losses = 0,0
for profit in df_results["ProfitValue"]:
    if profit>0:
        temp_wins += 1
        if temp_losses:
            consec_losses_list.append(temp_losses)
            temp_losses=0
    else:
        temp_losses +=1
        if temp_wins:
            consec_wins_list.append(temp_wins)
            temp_wins=0
if temp_wins: consec_wins_list.append(temp_wins)
if temp_losses: consec_losses_list.append(temp_losses)
avg_consec_wins = np.mean(consec_wins_list) if consec_wins_list else 0
avg_consec_losses = np.mean(consec_losses_list) if consec_losses_list else 0

# ------------------------- SUMMARY -------------------------
print("\n=== BACKTEST SUMMARY ===")
print(f"Total Trades: {len(df_results)}, Final Equity: {round(equity,2)}, Max Drawdown: {round(max_drawdown,3)}")
print(f"Avg Win: {round(avg_win,3)}, Avg Loss: {round(avg_loss,3)}, Profit Factor: {round(profit_factor,3)}")
print(f"Max Consecutive Wins: {max_consec_wins}, Max Consecutive Losses: {max_consec_losses}")
print(f"Avg Consecutive Wins: {round(avg_consec_wins,3)}, Avg Consecutive Losses: {round(avg_consec_losses,3)}")
print(f"\nLogs saved: {LOG_FILE}, {HOURLY_FILE}, {DAILY_FILE}")

print("\n=== HOUR-WISE PERFORMANCE ===")
print(hour_stats.sort_values("win_rate", ascending=False))

print("\n=== DAY-OF-WEEK PERFORMANCE ===")
print(day_stats)

# ------------------------- DAILY P/L SUMMARY WITH MAX/MIN -------------------------
daily_stats = df_results.groupby(df_results["Time"].dt.date).agg(
    daily_profit=("ProfitValue","sum"),
    max_profit=("ProfitValue","max"),
    max_loss=("ProfitValue","min")
)

no_of_profitable_days = (daily_stats["daily_profit"] > 0).sum()
no_of_losing_days = (daily_stats["daily_profit"] < 0).sum()
no_of_breakeven_days = (daily_stats["daily_profit"] == 0).sum()

print("\n=== DAILY P/L SUMMARY ===")
print(f"Profitable Days: {no_of_profitable_days}")
print(f"Losing Days: {no_of_losing_days}")
print(f"Breakeven Days: {no_of_breakeven_days}")
print(daily_stats)

# Save to CSV along with max profit/loss
daily_stats.to_csv(DAILY_FILE)


# ------------------------- EQUITY CURVE -------------------------
plt.ion()  # non-blocking
plt.figure(figsize=(12,6))
plt.plot(equity_curve, color='blue', linewidth=2)
plt.title(f'Equity Curve for {SYMBOL}')
plt.xlabel('Trade Number')
plt.ylabel('Equity ($)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.axhline(START_BALANCE, color='red', linestyle='--', label='Starting Balance')
plt.legend()
plt.tight_layout()
plt.show(block=True)  # Waits for user to close the plot

