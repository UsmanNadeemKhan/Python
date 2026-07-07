# testing/visualize_4_graphs_final3.py
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf

# ================== FILE PATHS ==================
PRICE_FILE = "data/XAUUSD_M5.csv"
PRED_FILE  = "model_results/scenario1/filtered_good_setups_with_ids.csv"

# ================== LOAD DATA ==================
price_df = pd.read_csv(PRICE_FILE)
price_df['Time'] = pd.to_datetime(price_df['Time'])
price_df.set_index('Time', inplace=True)
price_df = price_df.sort_index()

pred_df = pd.read_csv(PRED_FILE)

# ================== RECONSTRUCT TIME ==================
pred_df['Time'] = pd.to_datetime({
    'year': 2026,
    'month': pred_df['Month_3'],
    'day': pred_df['Day_3'],
    'hour': pred_df['Hour_3'],
    'minute': pred_df['Minute_3']
})
pred_df.set_index('Time', inplace=True)
pred_df = pred_df.sort_index()

# ================== ALIGN ORDER TIME ==================
nearest_idx = price_df.index.get_indexer(pred_df.index, method='nearest')
pred_df['OrderTime'] = price_df.index[nearest_idx]

# ================== PLOT ONE SETUP ==================
def plot_one_setup(df_subset, title, order_marker='^', order_color='red'):
    if df_subset.empty:
        print(f"No setups for {title}")
        return
    
    row = df_subset.iloc[0]

    # Collect setup candles
    setup_candles = []
    for i in [1,2,3]:
        t = pd.Timestamp(year=2026,
                         month=row[f'Month_{i}'],
                         day=row[f'Day_{i}'],
                         hour=row[f'Hour_{i}'],
                         minute=row[f'Minute_{i}'])
        idx = price_df.index.get_indexer([t], method='nearest')[0]
        setup_candles.append(price_df.index[idx])
    
    # Define window: 3 setup + 3 future candles
    order_idx = price_df.index.get_indexer([row['OrderTime']], method='nearest')[0]
    start_idx = max(order_idx - 2, 0)
    end_idx = min(order_idx + 3, len(price_df)-1)
    window_idx = price_df.index[start_idx:end_idx+1]
    price_window = price_df.loc[window_idx]

    # Plot candlesticks
    fig, axlist = mpf.plot(price_window, type='candle', style='charles',
                           returnfig=True, figsize=(10,5), volume=False, title=title)
    ax = axlist[0]

    # Plot setup candles on Close
    for t in setup_candles:
        if t in price_window.index:
            ax.scatter(t, price_window.loc[t, 'Close'], color='blue', s=100, edgecolors='black', zorder=5, label='Setup Candle')

    # Plot order execution on Close
    if row['OrderTime'] in price_window.index:
        ax.scatter(row['OrderTime'], price_window.loc[row['OrderTime'], 'Close'],
                   color=order_color, marker=order_marker, s=150, edgecolors='black', zorder=6, label='Order Execution')
    
    # Avoid duplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys())

    plt.show()

# ================== PLOT 4 GRAPHS ==================
plot_one_setup(pred_df[(pred_df['Predicted']==1) & (pred_df['Actual']==1)], 
               "BUY Correct Setup", order_marker='^', order_color='green')

plot_one_setup(pred_df[(pred_df['Predicted']==1) & (pred_df['Actual']==0)], 
               "BUY Wrong Setup", order_marker='x', order_color='lime')

plot_one_setup(pred_df[(pred_df['Predicted']==0) & (pred_df['Actual']==0)], 
               "SELL Correct Setup", order_marker='v', order_color='red')

plot_one_setup(pred_df[(pred_df['Predicted']==0) & (pred_df['Actual']==1)], 
               "SELL Wrong Setup", order_marker='x', order_color='orange')
