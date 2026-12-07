import pytest
from fastapi.testclient import TestClient

from src.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability_and_top3_shap(client, application):
    r = client.post("/predict", json=application)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["probability_default"] <= 1.0
    assert body["decision"] in {"high_risk", "low_risk"}
    assert len(body["top_factors"]) == 3
    assert body["explanation_text"]
    assert body["explanation_generator"] == "template"
    mags = [abs(f["shap_value"]) for f in body["top_factors"]]
    assert mags == sorted(mags, reverse=True)


def test_risky_profile_scores_higher_than_safe_profile(client, application):
    safe = dict(application, checking_status="no checking", duration=12, credit_amount=1500,
                savings_status=">=1000", credit_history="critical/other existing credit", age=45)
    risky = client.post("/predict", json=application).json()["probability_default"]
    low = client.post("/predict", json=safe).json()["probability_default"]
    assert risky > low


def test_invalid_category_rejected(client, application):
    r = client.post("/predict", json=dict(application, purpose="spaceship"))
    assert r.status_code == 422


def test_missing_field_rejected(client, application):
    bad = dict(application)
    bad.pop("age")
    assert client.post("/predict", json=bad).status_code == 422


def test_model_info_exposes_global_explanation(client):
    body = client.get("/model-info").json()
    assert len(body["global_explanation"]["ranking"]) == 18


def test_explain_global_batch(client, application):
    r = client.post("/explain/global", json=[application, application])
    assert r.status_code == 200 and r.json()["n"] == 2
