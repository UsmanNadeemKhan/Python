import pandas as pd
import xgboost as xgb
import shap
import numpy as np

# -----------------------------
# FILE PATHS
# -----------------------------
MODEL_PATH = "models/scenario1_xgb.json"
DATA_PATH = "model_results/scenario1/filtered_good_setups_with_ids.csv"

# -----------------------------
# LOAD MODEL
# -----------------------------
model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv(DATA_PATH)

drop_cols = ["Actual", "Predicted", "Confidence", "Setup_ID"]
X = df.drop(columns=[col for col in drop_cols if col in df.columns])

print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features (before alignment)")

# -----------------------------
# ALIGN FEATURES WITH MODEL
# -----------------------------
model_features = model.get_booster().feature_names

# Add any missing columns as 0
for col in model_features:
    if col not in X.columns:
        print(f"Adding missing column: {col}")
        X[col] = 0

# Remove extra columns not used in training
extra_cols = [c for c in X.columns if c not in model_features]
if extra_cols:
    print(f"Removing extra columns: {extra_cols}")
    X = X.drop(columns=extra_cols)

# Ensure same order
X = X[model_features]

print(f"Final feature count after alignment: {X.shape[1]}")

# -----------------------------
# SHAP EXPLAINER
# -----------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# For binary classification shap_values can be list
if isinstance(shap_values, list):
    shap_values = shap_values[1]

# -----------------------------
# GLOBAL FEATURE IMPORTANCE
# -----------------------------
mean_abs_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "MeanAbsSHAP": mean_abs_shap
}).sort_values(by="MeanAbsSHAP", ascending=False)

print("\n====== TOP 15 MOST IMPORTANT FEATURES ======\n")
print(importance_df.head(15))

# Save results
importance_df.to_csv("analysis/shap_feature_importance.csv", index=False)

# -----------------------------
# OPTIONAL: PLOT SUMMARY
# -----------------------------
shap.summary_plot(shap_values, X, show=False)
import matplotlib.pyplot as plt
plt.tight_layout()
plt.savefig("analysis/shap_summary_plot.png")
print("\nSHAP results saved to analysis/ folder.")
