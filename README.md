# Credit Risk XAI – Prédiction explicable du risque de défaut de crédit

Mini-projet MLOps & Cloud Computing – ENSAM Rabat, filière INDIA, S5 (2026/2027).

Le système prédit la probabilité de défaut d'un demandeur de crédit (**German Credit**, UCI) avec XGBoost. **Chaque prédiction est accompagnée de son explication SHAP.** Cette explicabilité fait partie de la chaîne MLOps :

| Pilier XAI | Où ? |
|---|---|
| **Explicabilité globale** | `src/train.py` → importance moyenne \|SHAP\| + graphiques summary, enregistrés dans MLflow ; endpoint `/model-info` |
| **Explicabilité locale** | `src/app.py` → `/predict` renvoie la probabilité + les **3 principaux facteurs SHAP** + un texte en français |
| **Surveillance de la dérive des explications** | `monitoring/drift_report.py` → PSI + KS sur les valeurs SHAP, rapport Evidently, statut OK/WARNING/ALERT |
| **XAI + GenAI** | `src/genai.py` → texte explicatif (gabarit déterministe ou LLM optionnel avec `?narrative=llm`) |

---

## Démarrage en 3 commandes

```bash
pip install -r requirements.txt
python -m src.train --update-baseline
uvicorn src.app:app --reload
```

L'API est ensuite disponible sur <http://127.0.0.1:8000/docs> (Swagger).

Avec Docker :

```bash
docker build -t credit-risk-xai . && docker run -p 8000:8000 credit-risk-xai
```

---

## Architecture

```
Données (UCI German Credit)
   │
   ▼
src/train.py ── XGBoost + SHAP TreeExplainer ─────────────► Explication globale (summary, ranking)
   │
   ▼
MLflow Tracking + Model Registry (sqlite:///mlflow.db)
   │   run : params, métriques, mean|SHAP| par variable, graphiques SHAP,
   │         valeurs SHAP de référence, modèle (registry, alias @champion),
   │         explainer (modèle pyfunc enregistré, alias @champion) — même run,
   │         liés par une empreinte SHA-256 du modèle
   ▼
src/app.py (FastAPI) ── charge modèle + explainer du même run ──► Explication locale par prédiction
   │   logs/predictions.jsonl (features + SHAP + version du modèle)
   ▼
monitoring/drift_report.py ── PSI/KS sur la distribution SHAP + Evidently ──► alerte de dérive
```

### Structure du dépôt

```
├── data/german.data              # jeu de données UCI (versionné, empreinte SHA-256 enregistrée dans MLflow)
├── src/
│   ├── config.py                 # chemins, hyper-paramètres, seuils
│   ├── data.py                   # décodage des codes UCI, encodage, split stratifié
│   ├── explain.py                # helpers SHAP (valeurs, top-k, importance globale)
│   ├── explainer_model.py        # explainer SHAP packagé en modèle MLflow pyfunc + empreinte
│   ├── train.py                  # entraînement + SHAP + enregistrement MLflow
│   ├── registry.py               # chargement modèle + explainer (MLflow, sinon local)
│   ├── genai.py                  # explication en langage naturel (gabarit / LLM)
│   └── app.py                    # API FastAPI
├── monitoring/
│   ├── psi.py                    # PSI + KS
│   ├── drift_report.py           # rapport de dérive des explications (+ Evidently)
│   └── simulate_traffic.py       # envoi de requêtes à l'API (trafic normal ou dérivé)
├── tests/                        # pytest : données, API, cohérence SHAP, dérive
│   └── shap_baseline.json        # classement SHAP de référence (contrôlé en CI)
├── notebooks/01_exploration_xai.ipynb
├── reports/                      # figures SHAP, rapports de dérive
├── .github/workflows/ci.yml      # lint + tests + validation des explications + docker
├── Dockerfile
└── requirements.txt
```

---

## API

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | état, version du modèle, source (mlflow/local), run MLflow |
| GET | `/model-info` | métadonnées du modèle + explication globale |
| POST | `/predict?narrative=template\|llm` | probabilité de défaut, décision, **top-3 facteurs SHAP**, texte explicatif |
| POST | `/explain/global` | importance SHAP moyenne sur un lot de demandes |

Exemple :

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @tests/sample_request.json
```

```json
{
  "request_id": "d2f19ed0…",
  "probability_default": 0.7326,
  "decision": "high_risk",
  "threshold": 0.5,
  "top_factors": [
    {
      "feature": "duration",
      "value": 48.0,
      "shap_value": 0.8194,
      "effect": "increases_risk"
    },
    {
      "feature": "checking_status",
      "value": "<0",
      "shap_value": 0.7394,
      "effect": "increases_risk"
    },
    {
      "feature": "credit_amount",
      "value": 5951.0,
      "shap_value": -0.3832,
      "effect": "decreases_risk"
    }
  ],
  "base_value_log_odds": 0.1206,
  "explanation_text": "Risque de défaut ÉLEVÉ (probabilité 73%). Principaux facteurs : la durée du crédit (mois) (48.0) augmente le risque ; le solde du compte courant (<0) augmente le risque ; le montant demandé (5951.0) réduit le risque.",
  "explanation_generator": "template",
  "model_version": "1"
}
```

`shap_value` est exprimée en log-odds de la classe « défaut » : une valeur positive augmente le risque. On a toujours `base_value_log_odds + Σ SHAP = logit(probabilité)`.

Les valeurs catégorielles acceptées sont listées dans le schéma Swagger. Une valeur inconnue renvoie une erreur 422.

---

## Résultats

**Modèle** (jeu de test, 200 demandes, seuil 0,5) : ROC-AUC **0,799**, accuracy 0,765, rappel des défauts 0,717, précision 0,589, F1 0,647, Brier 0,172. L'erreur d'additivité SHAP maximale est de 2·10⁻⁶.

**Top-5 des variables (mean |SHAP|)** : `checking_status` (0,69), `duration` (0,47), `credit_amount` (0,39), `credit_history` (0,35), `savings_status` (0,32).

**Monitoring de la dérive des explications** (référence = 800 demandes d'entraînement) :

| Scénario | PSI SHAP max (variables importantes) | PSI variables brutes max | PSI prédictions | Statut |
|---|---|---|---|---|
| `stable` (test, même population) | 0,116 | 0,073 | 0,079 | WARNING (bruit d'échantillonnage) |
| `drift` (prêts plus gros et plus longs, soldes négatifs) | **3,355** | 3,141 | 0,791 | **ALERT** |
| `irrelevant` (dérive sur des variables peu utilisées) | 0,175 | 2,682 | 0,076 | WARNING (pas d'alerte) |
| `logs` (200 requêtes API, dérive 0,6) | 1,280 | 1,593 | 0,518 | **ALERT** |

Lors du balayage d'intensité, le PSI SHAP passe le seuil d'alerte (0,25) **dès l'intensité 0,3**. Le PSI des prédictions ne le passe qu'à **0,5** : la dérive des explications donne l'alerte plus tôt.

### Explication globale

![SHAP summary](reports/figures/shap_summary_beeswarm.png)

### Explication locale (demandeur au risque le plus élevé du jeu de test)

![SHAP waterfall](reports/figures/shap_local_waterfall_highest_risk.png)

### Dérive des explications

![Drift](reports/drift/drift_psi.png)
![Sweep](reports/drift/sweep.png)

---

## Pipeline MLOps

* **Traçabilité** : chaque run MLflow enregistre le commit git, l'empreinte SHA-256 du jeu de données, les versions de SHAP, les hyper-paramètres, les métriques et l'importance SHAP par variable (`shap_mean_abs__*`).
* **Explainer versionné avec le modèle** : le TreeExplainer est enregistré comme modèle MLflow *pyfunc* à part entière (`credit-default-xgb-explainer`, voir `src/explainer_model.py`), dans le même run que `credit-default-xgb`. Les deux versions portent la même empreinte SHA-256 du modèle. Au chargement, l'API vérifie cette empreinte et **refuse de démarrer** si l'explainer n'explique pas le modèle servi.
  `mlflow.shap.log_explainer` n'est pas utilisé : avec shap 0.54, un TreeExplainer sauvegardé ainsi ne peut pas être rechargé (`Unsupported encoder type found: None`).
* **Contrôles en CI** (`.github/workflows/ci.yml`) : ruff, puis entraînement, tests unitaires et API, puis **validation des explications** :
  * additivité SHAP,
  * explainer rechargé qui reproduit les SHAP enregistrés,
  * classement SHAP comparé à `tests/shap_baseline.json` (Spearman ≥ 0,8 et au moins 4/5 du top-5 en commun).

  Ensuite le rapport de dérive est généré, l'image Docker est construite et un test rapide est lancé sur `/predict`.
* **Monitoring** : chaque appel à `/predict` est journalisé (features encodées, SHAP, version, sans identifiant personnel). Pour l'analyser : `python -m monitoring.drift_report --scenario logs --fail-on-alert`, utilisable en tâche planifiée.

Démonstration du monitoring sur du trafic réel :

```bash
uvicorn src.app:app &                                   # terminal 1
python -m monitoring.simulate_traffic --n 200 --drift 1 # terminal 2
python -m monitoring.drift_report --scenario logs
```

## Conformité et éthique

* Les attributs sensibles `personal_status` (sexe et situation familiale) et `foreign_worker` (nationalité) sont **exclus** du modèle.
* Il n'y a aucun identifiant direct dans les logs, seulement un `request_id` aléatoire. L'explainer TreeSHAP `tree_path_dependent` ne stocke pas de données de fond.
* Le droit à l'explication est couvert : chaque décision est accompagnée de ses facteurs (RGPD art. 22, loi marocaine 09-08). Le scoring de crédit est classé « à haut risque » par l'AI Act européen.
* La couche LLM est optionnelle. Elle ne reçoit que les 3 facteurs SHAP et la probabilité, a pour consigne de ne rien inventer, et retombe sur le gabarit en cas d'erreur.

## Commandes utiles

```bash
pytest -q                                        # tous les tests
ruff check src monitoring tests                  # lint
python -m monitoring.drift_report --all --sweep  # rapports de dérive
mlflow ui --backend-store-uri sqlite:///mlflow.db  # interface MLflow (http://127.0.0.1:5000)
```
