# MT5/python_EA.py

import math
import MetaTrader5 as mt5
import time
import sys
import os
from MT5.live_trade_decision import get_live_decision
import shap
from datetime import datetime, timezone, date, timedelta
import pandas as pd
import xgboost as xgb
import shap

MODEL_FILE = "models/scenario1_xgb.json"
model = xgb.XGBClassifier()
model.load_model(MODEL_FILE)

# Initialize SHAP explainer once
explainer = shap.TreeExplainer(model)

# Add parent folder to sys.path so Python can find 'features'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from features.calc_features import calculate_candle_features
# In python_EA.py (update this import)
from filing.save_setup_info import save_setup_info

# ------------------------- CONFIG -------------------------
SYMBOL = "XAUUSD"
LOT_SIZE = 0.01
SL_MAX_POINTS = 15000
TP_MAX_POINTS = 4000
BE_BUFFER_POINTS = 200
TRAILING = True
ENABLE_PROTECTION = False
DECISION_SCRIPT = "MT5/live_trade_decision.py"
TIMEFRAME_SECONDS = 5 * 60  # M5
FUTURE_N = 4
MAX_TRADE_DURATION = TIMEFRAME_SECONDS * FUTURE_N
COOLDOWN_CANDLES = 1
CHECK_INTERVAL = 2
ALLOWED_HOURS = [0, 2, 4, 5, 7, 10, 13, 14, 15, 16, 21]
MAGIC = 202601
MAX_DAILY_LOSS = 2.0  # % of account
max_adverse_points_reached = 0
current_trailing_stage = 0
MAX_SPREAD_POINTS = 40   # 50 points = 5 pip micro account
atr_5min_slow = 1440   #1440 candles
atr_5min_fast = 7 #7 candles
NUM_CANDLES = 3  # same as in live_trade_decision.py

last_trade_candle_time = None
last_trade_time = None
trade_open_time = None
entry_price = None
current_day_loss = 0.0
last_trade_day = None
last_candle_time = None
last_skip_reason = None
last_skip_candle_time = None

FEATURE_COLS = [
    "BodySize", "BodyToRange", "UpperWickRatio", "LowerWickRatio", "Range",
    "VolumeRatio", "CandleType", "HighVolume", "ConsecHigherVolume",
    "Hour", "Minute", "Day", "Month"
]


# ------------------------- MISSING DEFINITIONS -------------------------
feature_cols = FEATURE_COLS    # feature columns used in model

# Simple setup ID generator
_setup_counter = 0
def get_next_setup_id():
    global _setup_counter
    _setup_counter += 1
    return _setup_counter



# ------------------------- MT5 INIT -------------------------
if not mt5.initialize():
    raise RuntimeError(mt5.last_error())

print("MT5 connected — REVERSE + TRAILING MODE") 

def is_new_closed_candle():
    """
    Returns True if a new M5 candle just closed and we're within
    the first 5 seconds to execute the trade.
    """
    global last_candle_time

    tick = mt5.symbol_info_tick(SYMBOL)
    if not tick:
        return False

    server_time = datetime.fromtimestamp(tick.time, tz=timezone.utc)
    # Floor the minutes to the previous 5-minute boundary
    candle_minute = server_time.minute - (server_time.minute % 5)
    candle_time = datetime(
        year=server_time.year,
        month=server_time.month,
        day=server_time.day,
        hour=server_time.hour,
        minute=candle_minute,
        second=0,
        tzinfo=timezone.utc
    ).timestamp()

    # Only allow trade within first 5 seconds after candle closes
    seconds_since_candle_open = tick.time - candle_time
    if seconds_since_candle_open > 5:
        return False

    if last_candle_time != candle_time:
        last_candle_time = candle_time
        return True

    return False

# ------------------------- DAILY LOSS UPDATE -------------------------
def update_daily_loss(profit_value):
    global current_day_loss, last_trade_day

    today = date.today()
    if last_trade_day != today:
        current_day_loss = 0
        last_trade_day = today

    current_day_loss += profit_value



# ------------------------- HELPERS -------------------------
def server_hour_allowed():
    if not ENABLE_PROTECTION:
        return True
    tick = mt5.symbol_info_tick(SYMBOL)
    if not tick:
        return False
    server_time = datetime.fromtimestamp(tick.time, tz=timezone.utc)
    return server_time.hour in ALLOWED_HOURS

def cooldown_passed():
    if last_trade_time is None:
        return True
    return time.time() - last_trade_time >= TIMEFRAME_SECONDS * COOLDOWN_CANDLES

def get_position():
    pos = mt5.positions_get(symbol=SYMBOL)
    return pos[0] if pos else None

def is_spread_acceptable():
    tick = mt5.symbol_info_tick(SYMBOL)
    info = mt5.symbol_info(SYMBOL)
    if not tick or not info:
        return False

    point = info.point
    spread_points = (tick.ask - tick.bid) / point
    return spread_points <= MAX_SPREAD_POINTS

# ------------------------- ATR CONDITION -------------------------
def atr_condition_passed():
    """
    Only allow trade if current short-term volatility (fast ATR)
    is less than or equal to slow ATR * 1.3.
    Skips trade if market is too volatile.
    """
    import pandas as pd

    # Fetch M5 candles for ATR calculation
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, atr_5min_slow + 10)
    if rates is None or len(rates) < atr_5min_slow:
        return False

    df = pd.DataFrame(rates)
    df['high_low'] = df['high'] - df['low']
    df['high_close'] = (df['high'] - df['close'].shift()).abs()
    df['low_close'] = (df['low'] - df['close'].shift()).abs()
    df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)

    # EMA smoothed ATRs
    df['atr_slow'] = df['tr'].rolling(window=atr_5min_slow).mean()
    df['atr_fast'] = df['tr'].ewm(span=atr_5min_fast, adjust=False).mean()

    atr_slow_val = df['atr_slow'].iloc[-1]  # long-term ATR
    atr_fast_val = df['atr_fast'].iloc[-1]  # current short-term ATR
    print(f"ATR Condition Check | Fast ATR: {atr_fast_val:.3f} | Slow ATR * 1.3: {atr_slow_val * 1.3:.3f}")
    # Skip trade if short-term ATR exceeds slow ATR * 1.3
    return atr_fast_val <= atr_slow_val * 1.3

# ------------------------- TRAILING LOGIC (HARD-CODED 4k INTERVAL) -------------------------
TP_INTERVAL = 4000  # 4k points per stage (micro account)
trailing_stages = {}  # key: position.ticket, value: last stage number

def apply_reverse_tp_trailing(position):
    global trailing_stages

    tick = mt5.symbol_info_tick(SYMBOL)
    info = mt5.symbol_info(SYMBOL)
    if not tick or not info:
        return

    entry = position.price_open
    ticket = position.ticket
    point = info.point

    # Determine initial TP stage if first time tracking
    if ticket not in trailing_stages:
        trailing_stages[ticket] = 0
        return

    last_stage = trailing_stages[ticket]

    # Calculate adverse movement in points from entry
    if position.type == mt5.POSITION_TYPE_BUY:
        adverse_movement = (entry - tick.bid) / point  # positive if price drops
        initial_tp = entry + TP_INTERVAL * point  # stage 0 TP
    else:  # SELL
        adverse_movement = (tick.ask - entry) / point  # positive if price rises
        initial_tp = entry - TP_INTERVAL * point  # stage 0 TP

    # Only trail negative TP if adverse movement >= TP_INTERVAL
    if adverse_movement < TP_INTERVAL:
        return

    # Calculate stage based on negative movement
    stage = math.floor(adverse_movement / TP_INTERVAL)

    # Only trail if new stage is beyond last stage
    if stage <= last_stage:
        return

    # Compute new TP relative to initial TP (frozen positive TP)
    if position.type == mt5.POSITION_TYPE_BUY:
        new_tp = initial_tp - (stage * TP_INTERVAL * point)
    else:  # SELL
        new_tp = initial_tp + (stage * TP_INTERVAL * point)

    # Skip if TP change is too small
    if position.tp and abs(new_tp - position.tp) <= point:
        return

    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": SYMBOL,
        "sl": position.sl,
        "tp": new_tp,
        "magic": MAGIC
    }

    result = mt5.order_send(request)

    if result.retcode == mt5.TRADE_RETCODE_DONE:
        trailing_stages[ticket] = stage
        print(f"✅ TP TRAILED NEGATIVELY | Stage: {stage} | New TP: {new_tp}")
    else:
        print(f"❌ TP Update Failed | RETCODE: {result.retcode} | Attempted TP: {new_tp}")


# ------------------------- PLACE REVERSE TRADE -------------------------
def place_trade(direction):
    global last_trade_time, trade_open_time, entry_price, max_adverse_points_reached  ### FIX
    max_adverse_points_reached = 0  ### FIX
    tick = mt5.symbol_info_tick(SYMBOL)
    info = mt5.symbol_info(SYMBOL)
    if not tick or not info:
        return

    point = info.point
    tick = mt5.symbol_info_tick(SYMBOL)  # refresh tick right before order
    price = tick.ask if direction == "BUY" else tick.bid
    entry_price = price

    if direction == "BUY":
        sl = price - SL_MAX_POINTS * point
        tp = price + TP_MAX_POINTS * point
        order_type = mt5.ORDER_TYPE_BUY
    else:
        sl = price + SL_MAX_POINTS * point
        tp = price - TP_MAX_POINTS * point
        order_type = mt5.ORDER_TYPE_SELL

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": LOT_SIZE,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 10,
        "magic": MAGIC,
        "comment": "REVERSE_TRAIL",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    if result.retcode == mt5.TRADE_RETCODE_DONE:
        last_trade_time = time.time()
        trade_open_time = time.time()
        print(f"REVERSED TRADE OPENED | DIR: {direction} | ENTRY: {entry_price}")
    else:
        print("ORDER FAILED:", result.retcode)

# ------------------------- TIME EXIT -------------------------
def close_position(position):
    global trade_open_time, entry_price, current_day_loss, max_adverse_points_reached  ### FIX
    max_adverse_points_reached = 0  ### FIX
    tick = mt5.symbol_info_tick(SYMBOL)
    if not tick:
        return

    close_type = mt5.ORDER_TYPE_SELL if position.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
    price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask

    mt5.order_send({
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "position": position.ticket,
        "volume": position.volume,
        "type": close_type,
        "price": price,
        "deviation": 20,
        "magic": MAGIC,
        "comment": "TIME_EXIT"
    })

    entry = position.price_open
    point = mt5.symbol_info(SYMBOL).point

    if position.type == mt5.POSITION_TYPE_BUY:
        profit_points = (price - entry) / point
    else:
        profit_points = (entry - price) / point


    profit_value = profit_points * position.volume
    update_daily_loss(profit_value)
    print(f"TRADE CLOSED | P/L: {profit_value:.2f} | Current Day Loss: {current_day_loss:.2f}%")
    trade_open_time = None
    
    # Clear trailing memory for this trade
    if position.ticket in trailing_stages:
        del trailing_stages[position.ticket]

    

def time_exit_check():
    pos = get_position()
    if pos and trade_open_time:
        if time.time() - trade_open_time >= MAX_TRADE_DURATION:
            close_position(pos)

# ------------------------- MAIN LOOP -------------------------
try:
    while True:
        pos = get_position()
        # Check daily loss limit
        if current_day_loss <= -MAX_DAILY_LOSS:
            print("❌ Trade skipped — Daily loss limit reached")
            time.sleep(CHECK_INTERVAL)
            continue

        # Handle existing position
        if pos:
            if TRAILING:
                apply_reverse_tp_trailing(pos)
            time_exit_check()
            time.sleep(CHECK_INTERVAL)
            continue

        # Check server allowed hours
        if not server_hour_allowed():
            print("❌ Trade skipped — Server hour not allowed")
            time.sleep(CHECK_INTERVAL)
            continue

        # Check cooldown between trades
        if not cooldown_passed():
            time.sleep(CHECK_INTERVAL)
            continue

        # New closed candle
        if is_new_closed_candle():
            print(f"NEW CLOSED CANDLE @ {datetime.fromtimestamp(last_candle_time)}")

            # Prevent multiple trades on the same candle
            if last_trade_candle_time == last_candle_time:
                print("❌ Trade skipped — Already traded this candle")
                time.sleep(CHECK_INTERVAL)
                continue

            # Get model decision
            decision = get_live_decision()
            print("CANDLE DECISION JSON:", decision)

            # Fetch latest candles
            utc_from = datetime.now() - timedelta(minutes=(NUM_CANDLES + 1) * 5)
            rates = mt5.copy_rates_from(SYMBOL, mt5.TIMEFRAME_M5, utc_from, NUM_CANDLES)
            df_candles = pd.DataFrame(rates)

            if len(df_candles) < NUM_CANDLES:
                print(f"❌ Not enough candles fetched: {len(df_candles)} < {NUM_CANDLES}")
                continue

            # Prepare candle features
            df_candles["Time"] = pd.to_datetime(df_candles["time"], unit="s")
            df_candles = df_candles[["Time", "open", "high", "low", "close", "tick_volume"]]
            df_candles.columns = ["Time", "Open", "High", "Low", "Close", "Volume"]
            df_candles = calculate_candle_features(df_candles, lookback_volume=NUM_CANDLES)

            # Save setup info (without SHAP)
            save_setup_info("TEST", df_candles, FEATURE_COLS, NUM_CANDLES, shap_df=None)


            if not decision or not decision["allow"]:
                print("❌ Trade skipped — Decision denied by model")
                time.sleep(CHECK_INTERVAL)
                continue

            if not is_spread_acceptable():
                print("❌ Trade skipped — Spread too high")
                time.sleep(CHECK_INTERVAL)
                continue

            # ATR volatility check
            if not atr_condition_passed():
                print("❌ Trade skipped — ATR condition not met (market too volatile)")
                time.sleep(CHECK_INTERVAL)
                continue

            # Place trade
            print("✅ DECISION ACCEPTED | Direction:", decision["direction"])
            reversed_dir = "SELL" if decision["direction"] == "BUY" else "BUY"
            place_trade(reversed_dir)
            print(" ")

            # Lock this candle
            last_trade_candle_time = last_candle_time

        time.sleep(CHECK_INTERVAL)

except KeyboardInterrupt:
    print("EA stopped manually")

finally:
    mt5.shutdown()
    print("MT5 shutdown completed")
