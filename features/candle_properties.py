# features/candle_properties.py
"""
calculated the following properties
BodySize
Upperwick
lowerwick
range
candletype
volumeRatio
"""

import pandas as pd
import os

def calculate_candle_features(input_file, output_file, lookback_volume=5):
    """
    Calculates candle features for SMC/VSA strategy and saves to CSV.
    
    Parameters:
        input_file (str): path to input CSV with OHLCV columns
        output_file (str): path to save processed CSV
        lookback_volume (int): number of previous candles for volume ratio
    """
    
    # Load CSV
    df = pd.read_csv(input_file)

    # Ensure required columns exist
    required_cols = ['Time', 'Open', 'High', 'Low', 'Close', 'Volume']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    # -------------------------
    # Candle properties
    # -------------------------
    df['BodySize'] = (df['Close'] - df['Open']).abs()
    df['UpperWick'] = df['High'] - df[['Open','Close']].max(axis=1)
    df['LowerWick'] = df[['Open','Close']].min(axis=1) - df['Low']
    df['Range'] = df['High'] - df['Low']

    df['BodyToRange'] = df['BodySize'] / df['Range'].replace(0,1)
    df['UpperWickRatio'] = df['UpperWick'] / df['BodySize'].replace(0,1)
    df['LowerWickRatio'] = df['LowerWick'] / df['BodySize'].replace(0,1)

    # Volume ratio vs last N candles
    # FIXED: Volume ratio - use only PAST candles
    vol_ratio_list = [1.0] * len(df)  # Initialize with 1.0
    for i in range(lookback_volume, len(df)):
        # Use candles from i-lookback_volume to i-1 (past only, not current)
        avg_vol = df['Volume'].iloc[i-lookback_volume:i].mean()
        current_vol = df['Volume'].iloc[i]
        vol_ratio_list[i] = current_vol / avg_vol if avg_vol != 0 else 1.0
    df['VolumeRatio'] = vol_ratio_list

    # Candle type: bullish = 1, bearish = 0
    df['CandleType'] = (df['Close'] > df['Open']).astype(int)

    # -------------------------
    # Volume features
    # -------------------------
    # Binary volume: 1 if current volume > previous, else 0
    df['HighVolume'] = (df['Volume'] > df['Volume'].shift(1)).astype(int)

    # Consecutive higher volume (CAB-style)
    n = len(df)
    consec_higher_vol = [0] * n
    for i in range(1, n):
        count = 0
        j = i - 1
        while j >= 0 and df['Volume'].iloc[i] > df['Volume'].iloc[j]:
            count += 1
            j -= 1
        consec_higher_vol[i] = count
    df['ConsecHigherVolume'] = consec_higher_vol

    # -------------------------
    # Round float columns
    # -------------------------
    float_cols = ['Open','High','Low','Close','BodySize','UpperWick','LowerWick',
                  'Range','BodyToRange','UpperWickRatio','LowerWickRatio','VolumeRatio']
    df[float_cols] = df[float_cols].round(3)

    # -------------------------
    # Save CSV
    # -------------------------
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"Candle properties calculated for {df.shape[0]} candles. Saved to {output_file}")


# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    calculate_candle_features("data/XAUUSD_M15.csv", "outputs/XAUUSD_M15_features.csv")
    calculate_candle_features("data/XAUUSD_M5.csv", "outputs/XAUUSD_M5_features.csv")
