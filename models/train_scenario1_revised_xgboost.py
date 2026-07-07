import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import os

# -------------------------
# CONFIG
# -------------------------

DATA_FILE = "ml_datasets/scenario1_revised/scenario1_M15_3candles_future3.csv"  # revised dataset
TARGET_COL = "Target"
PROB_THRESHOLD = 0.85
OUTPUT_DIR = "model_results/scenario1_revised/"
MODEL_FILE = "models/scenario1_xgb_M15_revised.json"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv(DATA_FILE)
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

# -------------------------
# MANUAL TRAIN / TEST SPLIT (TIME-ORDERED)
# -------------------------
n_rows = len(df)
test_size = int(0.3 * n_rows)  # first 30% for testing

X_test = X.iloc[:test_size].copy()
y_test = y.iloc[:test_size].copy()

X_train = X.iloc[test_size:].copy()
y_train = y.iloc[test_size:].copy()

# -------------------------
# TRAIN XGBOOST MODEL (multi-class)
# -------------------------
model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    eval_metric="mlogloss",
    use_label_encoder=False,
    objective="multi:softprob",
    num_class=3
)
model.fit(X_train, y_train)

# -------------------------
# PREDICTIONS (multi-class)
# -------------------------
pred = model.predict(X_test)          # predicted class 0/1/2
proba = model.predict_proba(X_test)   # shape = (n_samples, 3)
confidence = np.max(proba, axis=1)    # confidence of predicted class

# -------------------------
# FILTER HIGH-CONFIDENCE SETUPS
# -------------------------
mask = confidence >= PROB_THRESHOLD
filtered_X = X_test.iloc[mask].copy()
filtered_y = y_test.values[mask]
filtered_pred = pred[mask]
filtered_conf = confidence[mask]

# ROUND NUMERIC COLUMNS
numeric_cols = filtered_X.select_dtypes(include=[float, np.float64]).columns
filtered_X[numeric_cols] = filtered_X[numeric_cols].round(3)
filtered_conf = np.round(filtered_conf, 3)

# ADD ACTUAL, PREDICTED, CONFIDENCE
filtered_X["Actual"] = filtered_y
filtered_X["Predicted"] = filtered_pred
filtered_X["Confidence"] = filtered_conf

# -------------------------
# GROUP SIMILAR SETUPS
# -------------------------
group_cols = [col for col in filtered_X.columns if col.startswith("BodySize") 
              or col.startswith("BodyToRange") 
              or col.startswith("UpperWickRatio")
              or col.startswith("LowerWickRatio")
              or col.startswith("Range")
              or col.startswith("VolumeRatio")
              or col.startswith("CandleType")]

filtered_X["Setup_ID"] = filtered_X.groupby(group_cols).ngroup() + 1
total_setups_grouped = filtered_X["Setup_ID"].nunique()

# -------------------------
# BASIC STATS
# -------------------------
success = np.sum(filtered_X["Actual"] == filtered_X["Predicted"])
fail = len(filtered_X) - success

print("\n====== SETUP SUMMARY ======")
print("Total setups detected:", len(X_test))
print("Total setups taken (after filter):", len(filtered_X))
print("Total unique setups (grouped):", total_setups_grouped)
print("Successful trades:", success)
print("Failed trades:", fail)
if len(filtered_X) > 0:
    print("Accuracy:", round(success / len(filtered_X), 3))

# -------------------------
# CONFUSION MATRIX
# -------------------------
if len(filtered_X) > 0:
    print("\nConfusion Matrix:\n",
          confusion_matrix(filtered_X["Actual"], filtered_X["Predicted"]))

# -------------------------
# CONSECUTIVE WINS / LOSSES
# -------------------------
max_win = max_loss = win = loss = 0
for a, p in zip(filtered_X["Actual"], filtered_X["Predicted"]):
    if a == p:
        win += 1
        loss = 0
    else:
        loss += 1
        win = 0
    max_win = max(max_win, win)
    max_loss = max(max_loss, loss)

print("\nMax consecutive CORRECT predictions:", max_win)
print("Max consecutive WRONG predictions:", max_loss)

# -------------------------
# HOUR-WISE PERFORMANCE
# -------------------------
if "Hour_1" in filtered_X.columns:
    filtered_X["Hour"] = filtered_X["Hour_1"]
    hour_stats = filtered_X.groupby("Hour").agg(
        total_setups=("Predicted", "count"),
        successful=("Predicted", lambda x: (x == filtered_X.loc[x.index, "Actual"]).sum())
    )
    hour_stats["success_rate"] = (hour_stats["successful"] / hour_stats["total_setups"]).round(3)

    print("\n====== HOUR-WISE PERFORMANCE ======")
    print(hour_stats.sort_values("success_rate", ascending=False))
    hour_stats.to_csv(os.path.join(OUTPUT_DIR, "hour_performance_summary.csv"))

# -------------------------
# SAVE RESULTS
# -------------------------
filtered_X.to_csv(os.path.join(OUTPUT_DIR, "filtered_good_setups_with_ids.csv"), index=False)
print("\nSaved:")
print(f"- {os.path.join(OUTPUT_DIR, 'filtered_good_setups_with_ids.csv')}")
if "Hour_1" in filtered_X.columns:
    print(f"- {os.path.join(OUTPUT_DIR, 'hour_performance_summary.csv')}")

# Save trained model for live execution
model.save_model(MODEL_FILE)
print(f"Trained model saved at {MODEL_FILE}")
