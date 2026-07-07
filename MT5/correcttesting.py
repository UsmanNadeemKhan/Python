import pandas as pd
import numpy as np
import xgboost as xgb

# ------------------------- CONFIG -------------------------
FUTURE_N = 3
CONF_THRESHOLD = 0.9

# ------------------------- LOAD DATA -------------------------
X = pd.read_csv(r"D:\University\Trading\ml_datasets\scenario1_revised\scenario1_M15_3candles_future3.csv")
y = X.pop("Target")
X = X.apply(pd.to_numeric, errors='coerce')
y = y.apply(pd.to_numeric, errors='coerce')

df = pd.read_csv(r"outputs/XAUUSD_M15_features.csv")
df["Close"] = pd.to_numeric(df["Close"], errors='coerce')
closes = df["Close"].values

# ------------------------- TARGET FUNCTION -------------------------
def get_direction_revised(closes, i, n=FUTURE_N):
    if i + n >= len(closes):
        return np.nan
    entry = closes[i]
    future = closes[i+1:i+1+n]
    buy_valid  = (future >= entry).all()
    sell_valid = (future <= entry).all()
    if buy_valid and not sell_valid:
        return 1      # BUY
    elif sell_valid and not buy_valid:
        return 0      # SELL
    else:
        return -1     # Neutral

# ------------------------- ACTUAL TARGETS -------------------------
actual_targets = np.array([get_direction_revised(closes, i, FUTURE_N) for i in range(len(y))])
non_neutral_mask = actual_targets != -1
X = X[non_neutral_mask]
actual_targets = actual_targets[non_neutral_mask]

# ------------------------- LOAD MODEL -------------------------
model = xgb.XGBClassifier()
model.load_model("models/scenario1_xgb_M15_revised.json")

# ------------------------- PREDICTIONS -------------------------
probas = model.predict_proba(X)
preds = np.argmax(probas, axis=1)
confidences = np.max(probas, axis=1)

# Filter by confidence
mask = confidences >= CONF_THRESHOLD
filtered_preds = preds[mask]
filtered_targets = actual_targets[mask]

# ------------------------- CONSECUTIVE CORRECT/WRONG -------------------------
max_correct = max_wrong = correct = wrong = 0
correct_lengths = []
wrong_lengths = []

for p, a in zip(filtered_preds, filtered_targets):
    if p == a:
        correct += 1
        if wrong > 0:
            wrong_lengths.append(wrong)
            wrong = 0
    else:
        wrong += 1
        if correct > 0:
            correct_lengths.append(correct)
            correct = 0
    max_correct = max(max_correct, correct)
    max_wrong = max(max_wrong, wrong)

# Append last streaks
if correct > 0:
    correct_lengths.append(correct)
if wrong > 0:
    wrong_lengths.append(wrong)

avg_correct = np.mean(correct_lengths) if correct_lengths else 0
avg_wrong = np.mean(wrong_lengths) if wrong_lengths else 0

# ------------------------- OUTPUT -------------------------
print("Total predictions:", len(filtered_preds))
print("Number of BUY predictions:", np.sum(filtered_preds==1))
print("Number of SELL predictions:", np.sum(filtered_preds==0))
print("Number of actual BUY:", np.sum(filtered_targets==1))
print("Number of actual SELL:", np.sum(filtered_targets==0))
print("Max consecutive correct predictions:", max_correct)
print("Max consecutive wrong predictions:", max_wrong)
print("Average consecutive correct:", round(avg_correct, 2))
print("Average consecutive wrong:", round(avg_wrong, 2))
