"""Population Stability Index (PSI) and KS test, applied to SHAP values and raw features.

PSI = sum_i (cur_i - ref_i) * ln(cur_i / ref_i), bins taken from reference quantiles.
Usual reading: < 0.1 stable, 0.1-0.25 moderate shift (warning), > 0.25 significant shift (alert).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

EPS = 1e-4


def _edges(reference: np.ndarray, bins: int) -> np.ndarray:
    values = np.unique(reference)
    if len(values) <= bins:
        # discrete variable (encoded category, or SHAP of a category): one bin per value
        inner = (values[:-1] + values[1:]) / 2
    else:
        inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))[1:-1]
    return np.concatenate([[-np.inf], inner, [np.inf]])


def psi(reference, current, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = _edges(reference, bins)
    ref_pct = np.histogram(reference, edges)[0] / len(reference)
    cur_pct = np.histogram(current, edges)[0] / len(current)
    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks(reference, current) -> tuple[float, float]:
    res = ks_2samp(np.asarray(reference, float), np.asarray(current, float))
    return float(res.statistic), float(res.pvalue)


def status(value: float, warning: float, alert: float) -> str:
    if value >= alert:
        return "ALERT"
    if value >= warning:
        return "WARNING"
    return "OK"
