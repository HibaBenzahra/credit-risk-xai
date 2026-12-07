"""XAI + GenAI: turn the top SHAP factors into a short explanation in plain French.

* Default: deterministic template (offline, reproducible, testable).
* Optional: if ANTHROPIC_API_KEY is set and the request asks for it, an LLM rewrites the
  explanation. The LLM only receives the prediction and the 3 SHAP factors — never an
  identifier — and is instructed not to invent factors (grounded generation).
"""
from __future__ import annotations

import os

import requests

FEATURE_LABELS_FR = {
    "checking_status": "le solde du compte courant",
    "duration": "la durée du crédit (mois)",
    "credit_history": "l'historique de crédit",
    "purpose": "l'objet du crédit",
    "credit_amount": "le montant demandé",
    "savings_status": "l'épargne disponible",
    "employment": "l'ancienneté dans l'emploi (années)",
    "installment_rate": "le taux d'effort (mensualité / revenu)",
    "other_parties": "la présence d'un co-emprunteur / garant",
    "residence_since": "l'ancienneté dans le logement",
    "property_magnitude": "le patrimoine",
    "age": "l'âge",
    "other_payment_plans": "d'autres crédits en cours",
    "housing": "le statut de logement",
    "existing_credits": "le nombre de crédits existants dans la banque",
    "job": "la catégorie d'emploi",
    "num_dependents": "le nombre de personnes à charge",
    "own_telephone": "la ligne téléphonique déclarée",
}


def template_explanation(proba: float, decision: str, factors: list[dict]) -> str:
    verdict = ("Risque de défaut ÉLEVÉ" if decision == "high_risk" else "Risque de défaut FAIBLE")
    parts = []
    for f in factors:
        label = FEATURE_LABELS_FR.get(f["feature"], f["feature"])
        sens = "augmente" if f["effect"] == "increases_risk" else "réduit"
        parts.append(f"{label} ({f['value']}) {sens} le risque")
    return f"{verdict} (probabilité {proba:.0%}). Principaux facteurs : " + " ; ".join(parts) + "."


def llm_explanation(proba: float, decision: str, factors: list[dict]) -> str | None:
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    prompt = (
        "Tu es un assistant pour conseillers bancaires. Explique en 2 phrases, en français simple, "
        "la décision d'un modèle de risque de crédit. N'utilise QUE les facteurs fournis, "
        "n'invente rien, ne donne pas de conseil juridique.\n"
        f"Probabilité de défaut : {proba:.2f} ; décision : {decision}.\n"
        f"Facteurs SHAP (valeur positive = augmente le risque) : {factors}"
    )
    try:
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": os.getenv("LLM_MODEL", "claude-haiku-5-5"), "max_tokens": 200,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=15,
        )
        r.raise_for_status()
        return r.json()["content"][0]["text"].strip()
    except Exception:
        return None  # never break a prediction because of the narrative layer


def explain_in_words(proba: float, decision: str, factors: list[dict], use_llm: bool = False) -> dict:
    if use_llm:
        text = llm_explanation(proba, decision, factors)
        if text:
            return {"text": text, "generator": "llm"}
    return {"text": template_explanation(proba, decision, factors), "generator": "template"}
