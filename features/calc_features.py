import pandas as pd

def calculate_candle_features(df, lookback_volume=5, add_atr=False, timeframe='M5'):
    """
    Calculates all candle and volume features for SMC/VSA strategy.
    Returns a dataframe with added features.
    If add_atr=True, computes ATR features required for scenario2 models.
    timeframe: 'M5' or 'M15' (used to compute proper ATR periods)
    """
    df = df.copy()
    
    # Candle properties
    df['BodySize'] = (df['Close'] - df['Open']).abs()
    df['Range'] = df['High'] - df['Low']
    df['BodyToRange'] = df['BodySize'] / df['Range'].replace(0,1)
    df['UpperWick'] = df['High'] - df[['Open','Close']].max(axis=1)
    df['LowerWick'] = df[['Open','Close']].min(axis=1) - df['Low']
    df['UpperWickRatio'] = df['UpperWick'] / df['BodySize'].replace(0,1)
    df['LowerWickRatio'] = df['LowerWick'] / df['BodySize'].replace(0,1)
    
    # Volume features
    vol_ratio_list = [1.0] * len(df)
    for i in range(lookback_volume, len(df)):
        avg_vol = df['Volume'].iloc[i-lookback_volume:i].mean()
        current_vol = df['Volume'].iloc[i]
        vol_ratio_list[i] = current_vol / avg_vol if avg_vol != 0 else 1.0
    df['VolumeRatio'] = vol_ratio_list
    df['CandleType'] = (df['Close'] > df['Open']).astype(int)
    df['HighVolume'] = (df['Volume'] > df['Volume'].shift(1)).astype(int)
    
    consec_higher_vol = [0] * len(df)
    for i in range(1, len(df)):
        count = 0
        j = i - 1
        while j >= 0 and df['Volume'].iloc[i] > df['Volume'].iloc[j]:
            count += 1
            j -= 1
        consec_higher_vol[i] = count
    df['ConsecHigherVolume'] = consec_higher_vol

    # ATR features for scenario2
    if add_atr:
        if timeframe == 'M5':
            df['ATR_1440'] = df['Range'].rolling(288).mean().fillna(method='bfill')  # 1 day of M5 candles
            df['ATR_8'] = df['Range'].rolling(8).mean().fillna(method='bfill')
        elif timeframe == 'M15':
            df['ATR_480'] = df['Range'].rolling(32).mean().fillna(method='bfill')   # 1 day of M15 candles
            df['ATR_8'] = df['Range'].rolling(8).mean().fillna(method='bfill')

    # Round float columns
    float_cols = ['Open','High','Low','Close','BodySize','UpperWick','LowerWick',
                  'Range','BodyToRange','UpperWickRatio','LowerWickRatio','VolumeRatio']
    df[float_cols] = df[float_cols].round(3)

    # Time features
    df['Hour'] = df['Time'].dt.hour
    df['Minute'] = df['Time'].dt.minute
    df['Day'] = df['Time'].dt.day
    df['Month'] = df['Time'].dt.month
    
    return df
