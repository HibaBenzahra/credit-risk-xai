"""Explanation consistency checks (run in CI).

1. Additivity       : base value + sum(SHAP) == model log-odds (local accuracy of SHAP).
2. Reproducibility  : the explainer loaded from MLflow reproduces the SHAP values logged at
                      training time (the explainer artifact is not corrupted / mismatched).
3. Model/explainer  : the explainer explains the registered model (same run).
4. Ranking control  : the global SHAP ranking stays close to the versioned baseline
                      (tests/shap_baseline.json). A change of the top features must be a
                      deliberate decision (python -m src.train --update-baseline + review).
"""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src import config
from src.data import FEATURES
from src.explain import expected_value, global_importance, shap_frame, top_factors
from src.explainer_model import model_fingerprint

SPEARMAN_MIN = 0.8
TOP5_OVERLAP_MIN = 4


@pytest.fixture(scope="module")
def reference():
    return pd.read_parquet(config.ARTIFACTS_DIR / "reference_shap.parquet")


def test_shap_additivity(bundle, reference):
    X = reference[FEATURES]
    sv = shap_frame(bundle.explainer, X)
    margin = bundle.model.predict(X, output_margin=True)
    recon = expected_value(bundle.explainer) + sv.sum(axis=1).to_numpy()
    np.testing.assert_allclose(recon, margin, atol=1e-4)


def test_loaded_explainer_reproduces_logged_shap(bundle, reference):
    X = reference[FEATURES]
    logged = reference[[f"shap__{f}" for f in FEATURES]].to_numpy()
    recomputed = shap_frame(bundle.explainer, X).to_numpy()
    np.testing.assert_allclose(recomputed, logged, atol=1e-5)


def test_bundle_loaded_from_mlflow_registry(bundle):
    assert bundle.source == "mlflow", "model + explainer must come from the MLflow registry"
    assert bundle.metadata["explainer_uri"].startswith(f"models:/{config.EXPLAINER_MODEL_NAME}/")


def test_explainer_matches_registered_model(bundle, reference):
    X = reference[FEATURES]
    proba = bundle.model.predict_proba(X)[:, 1]
    np.testing.assert_allclose(proba, reference["proba_default"].to_numpy(), atol=1e-6)
    # the explainer's own model is the served model (same trees)
    assert model_fingerprint(bundle.explainer.model.original_model) == \
        bundle.metadata["model_fingerprint_sha256"] == model_fingerprint(bundle.model)


def test_explainer_pyfunc_serves_shap_values(reference):
    import mlflow.pyfunc
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    pyfunc = mlflow.pyfunc.load_model(f"models:/{config.EXPLAINER_MODEL_NAME}@{config.MODEL_ALIAS}")
    out = pyfunc.predict(reference[FEATURES].head(5))
    logged = reference[[f"shap__{f}" for f in FEATURES]].head(5).to_numpy()
    np.testing.assert_allclose(out[FEATURES].to_numpy(), logged, atol=1e-5)


def test_global_ranking_matches_baseline(bundle, reference):
    baseline = json.loads(config.SHAP_BASELINE.read_text())
    imp = global_importance(shap_frame(bundle.explainer, reference[FEATURES]))
    base = pd.Series(baseline["mean_abs_shap"])
    rho = spearmanr(imp[FEATURES], base[FEATURES]).statistic
    overlap = len(set(imp.index[:5]) & set(baseline["ranking"][:5]))
    assert rho >= SPEARMAN_MIN, f"SHAP ranking changed: spearman={rho:.3f}"
    assert overlap >= TOP5_OVERLAP_MIN, (
        f"top-5 SHAP features changed: now {list(imp.index[:5])}, baseline {baseline['ranking'][:5]}"
    )


def test_top_factors_sorted_and_signed(bundle, reference):
    X = reference[FEATURES]
    sv = shap_frame(bundle.explainer, X).to_numpy()
    for i in range(10):
        factors = top_factors(sv[i], X.iloc[i], k=3)
        mags = [abs(f["shap_value"]) for f in factors]
        assert len(factors) == 3 and mags == sorted(mags, reverse=True)
        assert mags[0] == pytest.approx(np.abs(sv[i]).max(), abs=1e-4)
        for f in factors:
            assert (f["shap_value"] > 0) == (f["effect"] == "increases_risk")


def test_explanations_are_deterministic(bundle, reference):
    X = reference[FEATURES].head(20)
    a = shap_frame(bundle.explainer, X).to_numpy()
    b = shap_frame(bundle.explainer, X).to_numpy()
    np.testing.assert_array_equal(a, b)
