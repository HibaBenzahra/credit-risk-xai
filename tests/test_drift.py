import numpy as np

from monitoring.drift_report import Context, simulate_drift
from monitoring.psi import ks, psi, status
from src.data import load_raw


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=2000)
    assert psi(x, x) < 1e-6


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=2000), rng.normal(1.0, size=2000)) > 0.25


def test_psi_handles_discrete_values():
    ref = np.array([0.1] * 50 + [0.3] * 50)
    assert psi(ref, ref) < 1e-6
    assert psi(ref, np.array([0.3] * 100)) > 0.25


def test_psi_detects_shift_on_binary_variable():
    ref = np.array([0] * 80 + [1] * 20)
    assert psi(ref, np.array([0] * 10 + [1] * 90)) > 0.25


def test_ks_and_status():
    rng = np.random.default_rng(1)
    _, p = ks(rng.normal(size=500), rng.normal(size=500))
    assert p > 0.01
    assert status(0.05, 0.1, 0.25) == "OK"
    assert status(0.15, 0.1, 0.25) == "WARNING"
    assert status(0.30, 0.1, 0.25) == "ALERT"


def test_simulate_drift_makes_population_riskier():
    df = load_raw().head(200)
    d = simulate_drift(df, 1.0)
    assert d["credit_amount"].mean() > df["credit_amount"].mean()
    assert (d["checking_status"] == "<0").mean() > (df["checking_status"] == "<0").mean()


def test_explanation_drift_detected_end_to_end():
    ctx = Context()
    stable, _ = ctx.evaluate("stable")
    drift, _ = ctx.evaluate("drift", 1.0)
    assert stable["summary"]["overall_status"] != "ALERT"
    assert drift["summary"]["overall_status"] == "ALERT"
    assert drift["summary"]["max_shap_psi_important"] > stable["summary"]["max_shap_psi_important"]


def test_drift_on_unused_features_does_not_raise_alert():
    ctx = Context()
    res, _ = ctx.evaluate("irrelevant", 1.0)
    assert res["summary"]["max_feature_psi"] > 0.25        # the raw data did drift...
    assert res["summary"]["overall_status"] != "ALERT"     # ...but not the model's reasoning
