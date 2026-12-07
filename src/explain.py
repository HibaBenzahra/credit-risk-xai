"""SHAP helpers shared by training, the API, the tests and the monitoring.

SHAP values of an XGBoost binary classifier are expressed in log-odds of the positive
class (default = 1): a positive value pushes the applicant towards "default".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from src.data import CATEGORICAL_FEATURES, CODE_TO_LABEL


def build_explainer(model) -> shap.TreeExplainer:
    # tree_path_dependent: exact TreeSHAP, needs no background dataset (nothing personal stored)
    return shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")


def shap_values(explainer, X: pd.DataFrame) -> np.ndarray:
    values = explainer.shap_values(X)
    if isinstance(values, list):          # some shap versions return [class0, class1]
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:                  # (n, features, classes)
        values = values[:, :, 1]
    return values


def expected_value(explainer) -> float:
    ev = explainer.expected_value
    return float(np.ravel(ev)[-1])


def shap_frame(explainer, X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(shap_values(explainer, X), columns=X.columns, index=X.index)


def global_importance(shap_df: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per feature, sorted descending (global explanation)."""
    return shap_df.abs().mean().sort_values(ascending=False)


def readable_value(feature: str, value) -> str | float:
    if feature in CATEGORICAL_FEATURES:
        return CODE_TO_LABEL[feature][int(value)]
    return float(value)


def top_factors(row_shap: np.ndarray, row_x: pd.Series, k: int = 3) -> list[dict]:
    """Top-k features by |SHAP| for one prediction (local explanation)."""
    order = np.argsort(-np.abs(row_shap))[:k]
    factors = []
    for i in order:
        feature = row_x.index[i]
        val = float(row_shap[i])
        factors.append({
            "feature": feature,
            "value": readable_value(feature, row_x.iloc[i]),
            "shap_value": round(val, 4),
            "effect": "increases_risk" if val > 0 else "decreases_risk",
        })
    return factors
