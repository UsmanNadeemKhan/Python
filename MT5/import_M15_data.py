import pandas as pd
import os
import MetaTrader5 as mt5
from datetime import datetime, timedelta

# ---------------- CONFIG ----------------
DATA_FILE = os.path.join('data', 'XAUUSD_M5_MONTH.csv')
SYMBOL = 'XAUUSD'
TIMEFRAME = mt5.TIMEFRAME_M5
YEARS_TO_IMPORT = 30  # total years of data desired

# ---------------- FUNCTION ----------------
def import_and_update_m15_data(file_path=DATA_FILE):
    """Import existing M15 data CSV and append missing data from MT5 to reach 2 years"""
    # Initialize MT5
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize() failed, error code = {mt5.last_error()}")

    now = datetime.now()
    start_time = now - timedelta(days=YEARS_TO_IMPORT)

    # Load existing data
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df['Time'] = pd.to_datetime(df['Time'], format='%Y.%m.%d %H:%M')
        df = df.sort_values(by='Time').reset_index(drop=True)
        # Determine missing start time if file already has some data
        existing_start_time = df['Time'].iloc[0]
        if existing_start_time > start_time:
            utc_from = start_time
            utc_to = existing_start_time - timedelta(minutes=15)
        else:
            utc_from = None  # already has 2 years or more
    else:
        df = pd.DataFrame(columns=['Time','Open','High','Low','Close','Volume'])
        utc_from = start_time
        utc_to = now

    # Fetch missing data from MT5
    if utc_from is not None:
        rates = mt5.copy_rates_range(SYMBOL, TIMEFRAME, utc_from, utc_to)
        if rates is not None and len(rates) > 0:
            mt5_df = pd.DataFrame(rates)
            mt5_df['Time'] = pd.to_datetime(mt5_df['time'], unit='s')
            mt5_df = mt5_df[['Time', 'open', 'high', 'low', 'close', 'tick_volume']]
            mt5_df.columns = ['Time','Open','High','Low','Close','Volume']
            # Append new data
            df = pd.concat([mt5_df, df], ignore_index=True)
            df = df.drop_duplicates(subset='Time').sort_values(by='Time').reset_index(drop=True)
            # Save updated CSV
            df.to_csv(file_path, index=False)

    mt5.shutdown()
    return df

# ---------------- TEST ----------------
if __name__ == '__main__':
    data = import_and_update_m15_data()
    print(data.head())
    print(data.tail())
    print(f"Total candles after update: {len(data)}")