import json
from pathlib import Path
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# 1. Load config & data
cfg = yaml.safe_load(Path("config/config.yaml").read_text())
num_cols = cfg["features"]["numeric_cols"]
cat_cols = cfg["features"]["categorical_cols"]
target = cfg["data"]["target_col"]

df = pd.read_csv(cfg["data"]["raw_path"]).dropna(subset=[target])
y = df[target].astype(int)
x = df[num_cols + cat_cols].copy()

# 2. Split: 60% train / 20% val / 20% test
x_tv, x_test, y_tv, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
x_train, x_val, y_train, y_val = train_test_split(x_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=42)

# 3. Preprocessors (added cat_cols to both)
preprocessor_no_scale = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

preprocessor_scaled = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

# 4. MLflow setup (fixed set_experiment)
mlflow.set_tracking_uri(cfg["model"]["tracking_uri"])
mlflow.set_experiment(cfg["model"]["experiment_name"])

scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

# 5. Models (fixed lowercase "pipeline" and XGBoost trusted_types)
models = {
    "logistic_regression": {
        "pipeline": Pipeline([
            ("prep", preprocessor_no_scale),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "trusted_types": ["numpy.dtype"],
    },
    "xgboost": {
        "pipeline": Pipeline([
            ("prep", preprocessor_scaled),
            ("model", XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=5, scale_pos_weight=scale_pos, random_state=42, n_jobs=-1)),
        ]),
        "trusted_types": [
            "numpy.dtype",
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier",
        ],
    },
}

Path("artifacts").mkdir(exist_ok=True)
best_score = -1.0
best_version = None
best_model_name = None

for run_name, info in models.items():
    pipe = info["pipeline"]
    trusted_types = info["trusted_types"]

    with mlflow.start_run(run_name=run_name):
        pipe.fit(x_train, y_train)
        val_probs = pipe.predict_proba(x_val)[:, 1]
        test_probs = pipe.predict_proba(x_test)[:, 1]

        grid = np.linspace(0.1, 0.9, 81)
        best_t = max(grid, key=lambda t: f1_score(y_val, (val_probs >= t).astype(int), zero_division=0))

        metrics = {
            "val_pr_auc": float(average_precision_score(y_val, val_probs)),
            "val_roc_auc": float(roc_auc_score(y_val, val_probs)),
            "test_f1": float(f1_score(y_test, (test_probs >= best_t).astype(int))),
        }

        mlflow.log_params({"model_type": run_name, "threshold": round(float(best_t), 3)})
        mlflow.log_metrics(metrics)

        threshold_file = Path(f"artifacts/{run_name}_threshold.json")
        threshold_file.write_text(json.dumps({"threshold": round(float(best_t), 4)}))
        mlflow.log_artifact(str(threshold_file))

        try:
            reg = mlflow.sklearn.log_model(
                sk_model=pipe,
                name="model",
                registered_model_name=cfg["model"]["name"],
                skops_trusted_types=trusted_types,
            )
            print(f"Logged {run_name} -> v{reg.registered_model_version} | best_t={best_t:.2f} | {metrics}")

            if metrics["val_pr_auc"] > best_score:
                best_score = metrics["val_pr_auc"]
                best_version = str(reg.registered_model_version)
                best_model_name = run_name

        except MlflowException as e:
            print(f"[MLflow Error] Could not log {run_name}: {e}")

        except Exception as e:
            print(f"[Unexpected Error] {run_name} failed: {e}")

if best_version is not None:
    try:
        MlflowClient().set_registered_model_alias(
            cfg["model"]["name"],
            cfg["model"]["alias"],
            best_version,
        )
        winner_thresh = Path(f"artifacts/{best_model_name}_threshold.json").read_text()
        Path("artifacts/threshold.json").write_text(winner_thresh)
        print(f"\nDone! Promoted {best_model_name} (v{best_version}) with val_pr_auc={best_score:.4f}")

    except MlflowException as e:
        print(f"[MLflow Error] Could not promote model v{best_version}: {e}")
else:
    print("\nNo model was logged successfully, so nothing was promoted.")