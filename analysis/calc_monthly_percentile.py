import pandas as pd
import numpy as np
import json
import os

# -----------------------------------
# CONFIG
# -----------------------------------
INPUT_FILE = "model_results/scenario1/filtered_good_setups_with_ids.csv"
OUTPUT_DIR = "analysis/monthly_percentiles"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Percentile labels
PERCENTILE_LABELS = ["VS", "S", "M", "L", "EL"]
PERCENTILE_SPLITS = [0, 20, 40, 60, 80, 100]

# Features to calculate percentiles for
BASE_FEATURES = [
    "BodySize", "BodyToRange",
    "UpperWickRatio", "LowerWickRatio",
    "Range", "VolumeRatio"
]

CANDLES = [1, 2, 3]

# -----------------------------------
# LOAD DATA
# -----------------------------------
df = pd.read_csv(INPUT_FILE)

# Ensure Month column exists
if "Month_1" not in df.columns:
    raise ValueError("Month_1 column not found in dataset.")

df["Month"] = df["Month_1"]

# -----------------------------------
# PROCESS EACH MONTH
# -----------------------------------
for month, mdf in df.groupby("Month"):
    print(f"Processing Month: {month}  Rows: {len(mdf)}")

    percentile_map = {}

    for base_feat in BASE_FEATURES:
        for c in CANDLES:
            col = f"{base_feat}_{c}"
            if col not in mdf.columns:
                continue

            values = mdf[col].dropna()
            if len(values) < 10:
                continue

            bins = np.percentile(values, PERCENTILE_SPLITS)

            percentile_map[col] = {
                PERCENTILE_LABELS[i]: [
                    round(float(bins[i]), 3),
                    round(float(bins[i+1]), 3)
                ]
                for i in range(len(PERCENTILE_LABELS))
            }

    out_file = os.path.join(OUTPUT_DIR, f"percentiles_month_{int(month):02d}.json")
    with open(out_file, "w") as f:
        json.dump(percentile_map, f, indent=4, separators=(",", ": "))

    print(f"Saved → {out_file}")

print("\nMonthly percentile calculation completed for all 3 candles.")
