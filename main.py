import subprocess
import os

# -------------------------
# List of scripts in correct order
# -------------------------
scripts = [
    # 1. Candle properties
    "features/candle_properties.py",
    
    # 2. CAB features
    "features/cab_features.py",
    
    # 3. Volatility flags
    "features/volatility_flags.py",
    
    # 4. Scenario 1: plain candle datasets
    "features/cp_dataset_ml.py",
    
    # 5. Scenario 2: CAB-focused datasets
    "features/ml_dataset_cab.py",
    
    # 6. Scenario 2 next: CAB + next candles
    "features/ml_dataset_cab_nextAlso.py",
    
    # 7. Scenario 3: CAB + Volatility next
    "features/ml_dataset_volatility_cab_nextAlso.py",
    
    # 8. Scenario 3: CAB before candle
    "features/ml_dataset_volatility_cab.py",
    
    # 9. Scenario 3: candle properties + volatility
    "features/ml_dataset_volatility_cp.py"
]

# -------------------------
# Run each script sequentially
# -------------------------
for script in scripts:
    if not os.path.isfile(script):
        print(f"Script not found: {script}")
        continue

    print(f"Running → {script}")
    result = subprocess.run(["python", script], capture_output=True, text=True)

    # Print stdout and stderr
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print("ERROR:", result.stderr)

    print(f"Finished → {script}\n{'-'*50}")
