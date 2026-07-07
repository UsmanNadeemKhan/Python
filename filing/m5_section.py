import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_FILE = os.path.join(BASE_DIR, "setup_information", "m5_without_atr.csv")

if not os.path.exists(CSV_FILE):
    print("No setups logged yet.")
    exit()

df = pd.read_csv(CSV_FILE)

NUM_CANDLES = len([c for c in df.columns if c.startswith("candle") and "_body" in c])

for idx, row in df.iterrows():
    setup_id = row.get("setup_id", idx + 1)
    order_type = row.get("order", "N/A")

    print(f"\n{'='*40}")
    print(f"Setup ID: {setup_id}")
    print(f"Order Type (Model Prediction): {order_type}\n")

    print("Candles Info:")
    print(f"{'Candle':<8}{'Type':<10}{'Body':<10}{'UpperWick':<12}{'LowerWick':<12}{'Volume':<10}")

    for c in range(1, NUM_CANDLES + 1):
        c_type = row.get(f"candle{c}_candletype", "N/A")
        body   = row.get(f"candle{c}_body", "N/A")
        upper  = row.get(f"candle{c}_upperwick", "N/A")
        lower  = row.get(f"candle{c}_lowerwick", "N/A")
        volume = row.get(f"candle{c}_volume", "N/A")

        print(f"{c:<8}{c_type:<10}{body:<10}{upper:<12}{lower:<12}{volume:<10}")

    print("\nSHAP Feature Contributions (used by model):")
    shap_cols = [col for col in df.columns if col.startswith("shap_")]

    if shap_cols:
        shap_values = {col: row[col] for col in shap_cols if pd.notna(row[col]) and abs(row[col]) > 1e-9}

        if shap_values:
            for col, val in sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True):
                print(f"{col:<25}: {val}")
        else:
            print("All SHAP values are zero.")
    else:
        print("No SHAP values found.")
