import os
import json
import joblib
import numpy as np

# 1. Inspect data and feature names
print("=== 1. FEATURE NAMES & SHAPES ===")
try:
    feature_names = joblib.load("data/feature_names.pkl")
    print(f"Feature count: {len(feature_names)}")
    print("Features:", feature_names)
except Exception as e:
    print("Error loading feature_names:", e)

try:
    X_train = joblib.load("data/X_train.pkl")
    X_test = joblib.load("data/X_test.pkl")
    y_train = joblib.load("data/y_train.pkl")
    y_test = joblib.load("data/y_test.pkl")
    print(f"X_train shape: {X_train.shape}, dtype: {X_train.dtype}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}, min: {np.min(y_train)}, max: {np.max(y_train)}, mean: {np.mean(y_train)}")
    print(f"y_test shape: {y_test.shape}, min: {np.min(y_test)}, max: {np.max(y_test)}, mean: {np.mean(y_test)}")
except Exception as e:
    print("Error loading train/test data:", e)

# 2. Inspect XGBoost Model
print("\n=== 2. XGBOOST MODEL ===")
try:
    xgb_model = joblib.load("models/xgb_regressor.pkl")
    print(f"Model type: {type(xgb_model)}")
    if hasattr(xgb_model, 'get_params'):
        print("XGBoost Params:", json.dumps(xgb_model.get_params(), indent=2, default=str))
    if hasattr(xgb_model, 'feature_importances_'):
        print("\nFeature Importances:")
        for name, imp in sorted(zip(feature_names, xgb_model.feature_importances_), key=lambda x: x[1], reverse=True):
            print(f"  {name}: {imp:.5f}")
except Exception as e:
    print("Error loading xgb model:", e)

# 3. Inspect Preprocessor
print("\n=== 3. PREPROCESSOR ===")
try:
    preproc = joblib.load("models/preprocessor.pkl")
    print(f"Preprocessor: {preproc}")
    if hasattr(preproc, 'transformers_'):
        print("Transformers:", preproc.transformers_)
except Exception as e:
    print("Error loading preprocessor:", e)

# 4. Inspect Notebook 03-modelling.ipynb
print("\n=== 4. NOTEBOOK 03-MODELLING METRICS ===")
try:
    with open("notebooks/03-modelling.ipynb", "r", encoding="utf-8") as f:
        nb = json.load(f)
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            outputs = cell.get("outputs", [])
            for out in outputs:
                text = "".join(out.get("text", []))
                if any(k in text.lower() for k in ["rmse", "mae", "r2", "r^2", "score", "best_params", "cv_results"]):
                    print("--- Code Snippet ---")
                    print(source[:200] + "...")
                    print("--- Output ---")
                    print(text)
except Exception as e:
    print("Error reading notebook 03:", e)

# 5. Inspect Tensorboard Logs
print("\n=== 5. TENSORBOARD LOGS ===")
try:
    import tensorboard.backend.event_processing.event_accumulator as ea
    log_dir = "logs/dqn_tensorboard"
    for run in sorted(os.listdir(log_dir)):
        run_path = os.path.join(log_dir, run)
        if os.path.isdir(run_path):
            print(f"\nRun: {run}")
            acc = ea.EventAccumulator(run_path)
            acc.Reload()
            tags = acc.Tags()
            print("  Scalar tags:", tags.get('scalars', []))
            for tag in tags.get('scalars', []):
                events = acc.Scalars(tag)
                steps = [e.step for e in events]
                vals = [e.value for e in events]
                print(f"    {tag}: count={len(vals)}, start_val={vals[0]:.4f} (step {steps[0]}), final_val={vals[-1]:.4f} (step {steps[-1]}), min={min(vals):.4f}, max={max(vals):.4f}")
except Exception as e:
    print("Error reading tensorboard events:", e)
