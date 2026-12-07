"""FastAPI service: /predict returns the default probability + the top-3 SHAP factors.

Every prediction is appended to logs/predictions.jsonl (features + SHAP values + model
version) so that monitoring/drift_report.py can watch the distribution of explanations
in production. No direct identifier is stored: only a random request id.

Run:  uvicorn src.app:app --reload
"""
from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src import config
from src.data import CATEGORIES, FEATURES, encode
from src.explain import expected_value, global_importance, shap_values, top_factors
from src.genai import explain_in_words
from src.registry import load_bundle


def _lit(col: str):
    return Literal[tuple(CATEGORIES[col].values())]  # type: ignore[valid-type]


class CreditApplication(BaseModel):
    checking_status: _lit("checking_status") = Field(..., description="Solde du compte courant (DM)")
    duration: int = Field(..., ge=1, le=120, description="Durée du crédit en mois")
    credit_history: _lit("credit_history")
    purpose: _lit("purpose")
    credit_amount: float = Field(..., gt=0, le=100_000, description="Montant demandé (DM)")
    savings_status: _lit("savings_status")
    employment: _lit("employment") = Field(..., description="Ancienneté dans l'emploi (années)")
    installment_rate: int = Field(..., ge=1, le=4, description="Mensualité en % du revenu (1-4)")
    other_parties: _lit("other_parties")
    residence_since: int = Field(..., ge=1, le=4)
    property_magnitude: _lit("property_magnitude")
    age: int = Field(..., ge=18, le=100)
    other_payment_plans: _lit("other_payment_plans")
    housing: _lit("housing")
    existing_credits: int = Field(..., ge=1, le=10)
    job: _lit("job")
    num_dependents: int = Field(..., ge=1, le=10)
    own_telephone: _lit("own_telephone")

    model_config = {"json_schema_extra": {"example": {
        "checking_status": "<0", "duration": 48, "credit_history": "existing paid",
        "purpose": "radio/tv", "credit_amount": 5951, "savings_status": "<100",
        "employment": "1<=X<4", "installment_rate": 2, "other_parties": "none",
        "residence_since": 2, "property_magnitude": "real estate", "age": 22,
        "other_payment_plans": "none", "housing": "own", "existing_credits": 1,
        "job": "skilled", "num_dependents": 1, "own_telephone": "none",
    }}}


class Factor(BaseModel):
    feature: str
    value: str | float
    shap_value: float
    effect: Literal["increases_risk", "decreases_risk"]


class Prediction(BaseModel):
    request_id: str
    probability_default: float
    decision: Literal["high_risk", "low_risk"]
    threshold: float
    top_factors: list[Factor]
    base_value_log_odds: float
    explanation_text: str
    explanation_generator: str
    model_version: str


STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["bundle"] = load_bundle()
    yield
    STATE.clear()


app = FastAPI(
    title="Credit Default Risk – Explainable API",
    description="Prédiction du risque de défaut + explication SHAP locale (top-3) + texte généré.",
    version="1.0.0",
    lifespan=lifespan,
)


def _log_prediction(record: dict) -> None:
    if os.getenv("DISABLE_PREDICTION_LOG") == "1":
        return
    config.LOGS_DIR.mkdir(exist_ok=True)
    with open(config.PREDICTION_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


@app.get("/health")
def health():
    b = STATE["bundle"]
    return {"status": "ok", "model_version": b.metadata.get("model_version", "unknown"),
            "source": b.source, "run_id": b.metadata.get("run_id")}


@app.get("/model-info")
def model_info():
    """Model card summary + global explanation (mean |SHAP| on the reference set)."""
    b = STATE["bundle"]
    path = config.ARTIFACTS_DIR / "global_explanation.json"
    global_expl = json.loads(path.read_text()) if path.exists() else None
    return {"metadata": b.metadata, "global_explanation": global_expl}


@app.post("/predict", response_model=Prediction)
def predict(application: CreditApplication,
            narrative: Literal["template", "llm"] = Query("template",
                                                          description="Générateur du texte explicatif")):
    b = STATE["bundle"]
    try:
        X = encode(pd.DataFrame([application.model_dump()]))[FEATURES]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    proba = float(b.model.predict_proba(X)[:, 1][0])
    sv = shap_values(b.explainer, X)[0]
    factors = top_factors(sv, X.iloc[0], k=config.TOP_K)
    decision = "high_risk" if proba >= config.DECISION_THRESHOLD else "low_risk"
    words = explain_in_words(proba, decision, factors, use_llm=(narrative == "llm"))
    request_id = uuid.uuid4().hex
    version = str(b.metadata.get("model_version", "unknown"))

    _log_prediction({
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": version,
        "proba_default": proba,
        "features": X.iloc[0].to_dict(),
        "shap": dict(zip(FEATURES, map(float, sv), strict=True)),
    })
    return Prediction(
        request_id=request_id, probability_default=round(proba, 4), decision=decision,
        threshold=config.DECISION_THRESHOLD, top_factors=factors,
        base_value_log_odds=round(expected_value(b.explainer), 4),
        explanation_text=words["text"], explanation_generator=words["generator"],
        model_version=version,
    )


@app.post("/explain/global")
def explain_global(applications: list[CreditApplication]):
    """Global explanation (mean |SHAP|) computed on a batch sent by the caller."""
    if not applications:
        raise HTTPException(status_code=422, detail="empty batch")
    b = STATE["bundle"]
    X = encode(pd.DataFrame([a.model_dump() for a in applications]))[FEATURES]
    imp = global_importance(pd.DataFrame(shap_values(b.explainer, X), columns=FEATURES))
    return {"n": len(X), "mean_abs_shap": {k: round(float(v), 4) for k, v in imp.items()}}
