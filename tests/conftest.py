import os

import pytest

from src import config

os.environ.setdefault("DISABLE_PREDICTION_LOG", "1")   # tests must not pollute production logs


@pytest.fixture(scope="session", autouse=True)
def trained_artifacts():
    """Train once if no model has been exported yet (fresh clone / CI)."""
    if not (config.ARTIFACTS_DIR / "metadata.json").exists():
        from src.train import train
        train()
    yield


@pytest.fixture(scope="session")
def bundle():
    from src.registry import load_bundle
    return load_bundle()


@pytest.fixture
def application():
    return {
        "checking_status": "<0", "duration": 48, "credit_history": "existing paid",
        "purpose": "radio/tv", "credit_amount": 5951, "savings_status": "<100",
        "employment": "1<=X<4", "installment_rate": 2, "other_parties": "none",
        "residence_since": 2, "property_magnitude": "real estate", "age": 22,
        "other_payment_plans": "none", "housing": "own", "existing_credits": 1,
        "job": "skilled", "num_dependents": 1, "own_telephone": "none",
    }
