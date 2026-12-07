"""Central configuration: paths, MLflow settings, model hyper-parameters, thresholds."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "german.data"
ARTIFACTS_DIR = ROOT / "artifacts"          # local export of the last trained bundle
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR = ROOT / "logs"
PREDICTION_LOG = LOGS_DIR / "predictions.jsonl"
SHAP_BASELINE = ROOT / "tests" / "shap_baseline.json"   # versioned SHAP ranking used by CI

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
MLFLOW_EXPERIMENT = "credit-default-xai"
REGISTERED_MODEL_NAME = "credit-default-xgb"
EXPLAINER_MODEL_NAME = "credit-default-xgb-explainer"
MODEL_ALIAS = "champion"

RANDOM_STATE = 42
TEST_SIZE = 0.2

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 2,
    "reg_lambda": 1.0,
    "eval_metric": "auc",
    "random_state": RANDOM_STATE,
    "n_jobs": 1,            # deterministic results (important for SHAP consistency checks)
    "tree_method": "hist",
}

DECISION_THRESHOLD = 0.5    # probability of default above which the application is flagged
TOP_K = 3                   # number of SHAP factors returned by the API

# Drift thresholds (industry convention for PSI)
PSI_WARNING = 0.1
PSI_ALERT = 0.25
KS_PVALUE = 0.05
MIN_IMPORTANCE_SHARE = 0.05  # a feature must carry >= 5% of total mean|SHAP| to raise a SHAP alert
