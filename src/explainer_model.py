"""The SHAP explainer packaged as an MLflow pyfunc model.

Why not `mlflow.shap.log_explainer`? With shap 0.54 the TreeExplainer serializer writes
no encoder for the underlying XGBoost model, so `mlflow.shap.load_explainer` fails with
"Unsupported encoder type found: None" (whether or not serialize_model_using_mlflow is used).

The pyfunc wrapper is more robust and more "MLOps":
  * the explainer becomes a registered model of its own (`credit-default-xgb-explainer`),
    with a signature, a version and the alias `champion`, like the predictive model;
  * it embeds the exact XGBoost file it explains, and its SHA-256 fingerprint is stored as a
    tag on both model versions -> CI checks that model and explainer are paired;
  * `predict()` returns SHAP values, so it can be served / batch-scored like any model.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import mlflow.pyfunc
import pandas as pd
from xgboost import XGBClassifier

from src.data import FEATURES
from src.explain import build_explainer, shap_values


def model_fingerprint(model) -> str:
    """SHA-256 of the booster's serialized trees: identifies the exact model explained.
    Accepts an XGBClassifier or a raw xgboost Booster (what shap keeps internally)."""
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    raw = booster.save_raw(raw_format="ubj")
    return hashlib.sha256(bytes(raw)).hexdigest()


class ShapExplainerModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.model = XGBClassifier()
        self.model.load_model(context.artifacts["xgb_model"])
        self.explainer = build_explainer(self.model)
        self.fingerprint = model_fingerprint(self.model)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return pd.DataFrame(shap_values(self.explainer, model_input[FEATURES]), columns=FEATURES)


def save_model_file(model: XGBClassifier, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.json"
    model.save_model(path)
    return path
