import pandas as pd
import json
import os

# -----------------------------
# CONFIG
# -----------------------------
INPUT_FILE = "model_results/scenario1/filtered_good_setups_with_ids.csv"
PERCENTILES_DIR = "analysis/monthly_percentiles"
OUTPUT_DIR = "analysis/fixed_setups_mql5_full"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BASE_FEATURES = [
    "BodySize", "BodyToRange",
    "UpperWickRatio", "LowerWickRatio",
    "Range", "VolumeRatio"
]
CANDLES = [1, 2, 3]

# -----------------------------
# LOAD FILTERED SETUPS
# -----------------------------
df = pd.read_csv(INPUT_FILE)
df["Month"] = df["Month_1"]

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def map_to_category(value, bins_dict):
    for cat, (low, high) in bins_dict.items():
        if low <= value <= high:
            return cat
    return None

def map_candle_type(value):
    return "Green" if value == 1 else "Red"

def volume_label(v):
    return "High" if v == 1 else "Low"

# -----------------------------
# PROCESS MONTHS
# -----------------------------
for month, mdf in df.groupby("Month"):
    print(f"\nProcessing Month: {month}  Rows: {len(mdf)}")

    percentile_file = os.path.join(PERCENTILES_DIR, f"percentiles_month_{int(month):02d}.json")
    with open(percentile_file, "r") as f:
        percentiles = json.load(f)

    month_setups = []

    for _, row in mdf.iterrows():
        setup = {}

        # ----------------------------------
        # NUMERIC FEATURES → PERCENTILE CATEGORY
        # ----------------------------------
        for feat in BASE_FEATURES:
            for c in CANDLES:
                col = f"{feat}_{c}"
                if col in row and col in percentiles:
                    setup[col] = map_to_category(row[col], percentiles[col])

        # ----------------------------------
        # CANDLE TYPE
        # ----------------------------------
        for c in CANDLES:
            col = f"CandleType_{c}"
            if col in row:
                setup[col] = map_candle_type(row[col])

        # ----------------------------------
        # VOLUME SEQUENCE (High/Low)
        # ----------------------------------
        setup["VolumeSequence"] = (
            f"{volume_label(row['HighVolume_1'])}-"
            f"{volume_label(row['HighVolume_2'])}-"
            f"{volume_label(row['HighVolume_3'])}"
        )

        # ----------------------------------
        # CONSECUTIVE HIGHER VOLUME SEQUENCE (REAL COUNTS)
        # ----------------------------------
        setup["ConsecutiveHigherVolumeSequence"] = (
            f"{int(row['ConsecHigherVolume_1'])}-"
            f"{int(row['ConsecHigherVolume_2'])}-"
            f"{int(row['ConsecHigherVolume_3'])}"
        )

        # ----------------------------------
        # 3-CANDLE COLOR SEQUENCE
        # ----------------------------------
        setup["Sequence"] = "-".join([setup.get(f"CandleType_{c}", "?") for c in CANDLES])

        # Reference data
        setup["Actual"] = row["Actual"]
        setup["Predicted"] = row["Predicted"]
        setup["Confidence"] = row["Confidence"]

        month_setups.append(setup)

    setups_df = pd.DataFrame(month_setups)

    # -----------------------------
    # REMOVE DUPLICATES (feature logic only)
    # -----------------------------
    unique_cols = [c for c in setups_df.columns if c not in ["Actual", "Predicted", "Confidence"]]
    setups_df = setups_df.drop_duplicates(subset=unique_cols).reset_index(drop=True)

    # -----------------------------
    # ASSIGN CONTINUOUS SETUP_ID
    # -----------------------------
    setups_df["Setup_ID"] = range(1, len(setups_df) + 1)
    setups_df = setups_df[["Setup_ID"] + [c for c in setups_df.columns if c != "Setup_ID"]]

    # -----------------------------
    # SAVE FILES SPLIT BY SEQUENCE
    # -----------------------------
    for seq, sdf in setups_df.groupby("Sequence"):
        out_file = os.path.join(OUTPUT_DIR, f"month_{int(month):02d}_{seq}.json")
        sdf.to_json(out_file, orient="records", indent=4)
        print(f"Saved → {out_file}  Rows: {len(sdf)}")

print("\n✅ Fixed setup preparation completed (with volume intelligence included).")
