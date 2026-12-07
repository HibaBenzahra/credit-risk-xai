"""Train the credit default model, explain it with SHAP and register everything in MLflow.

Each run logs, in the SAME MLflow run:
  * the XGBoost model (registered in the Model Registry, alias `champion`),
  * the SHAP TreeExplainer as an MLflow pyfunc model (see src/explainer_model.py), registered
    as `credit-default-xgb-explainer` and paired with the model by a SHA-256 fingerprint,
  * the global explanation (mean |SHAP| ranking + summary plots),
  * the reference SHAP values on the test set (baseline for drift monitoring and CI checks).

Usage:
    python -m src.train                    # train + log + export to artifacts/
    python -m src.train --update-baseline  # also rewrite tests/shap_baseline.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.pyfunc  # noqa: E402
import mlflow.xgboost  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier  # noqa: E402

from src import config  # noqa: E402
from src.data import FEATURES, SENSITIVE_FEATURES, load_splits  # noqa: E402
from src.explain import build_explainer, expected_value, global_importance, shap_frame  # noqa: E402
from src.explainer_model import ShapExplainerModel, model_fingerprint, save_model_file  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_plots(shap_df: pd.DataFrame, X_test: pd.DataFrame, explainer, proba: np.ndarray) -> list:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = []

    plt.figure()
    shap.summary_plot(shap_df.values, X_test, show=False, max_display=12)
    p = config.FIGURES_DIR / "shap_summary_beeswarm.png"
    plt.tight_layout(); plt.savefig(p, dpi=130); plt.close("all"); paths.append(p)

    plt.figure()
    shap.summary_plot(shap_df.values, X_test, plot_type="bar", show=False, max_display=12)
    p = config.FIGURES_DIR / "shap_global_importance_bar.png"
    plt.tight_layout(); plt.savefig(p, dpi=130); plt.close("all"); paths.append(p)

    # Local explanation example: the applicant with the highest predicted default risk
    i = int(np.argmax(proba))
    expl = shap.Explanation(
        values=shap_df.values[i], base_values=expected_value(explainer),
        data=X_test.iloc[i].values, feature_names=list(X_test.columns),
    )
    plt.figure()
    shap.plots.waterfall(expl, max_display=10, show=False)
    p = config.FIGURES_DIR / "shap_local_waterfall_highest_risk.png"
    plt.tight_layout(); plt.savefig(p, dpi=130); plt.close("all"); paths.append(p)
    return paths


def train(update_baseline: bool = False) -> dict:
    X_train, y_train, X_test, y_test, _, _ = load_splits()

    # class imbalance: 30% defaults -> reweight positives
    params = dict(config.XGB_PARAMS)
    params["scale_pos_weight"] = float((y_train == 0).sum() / (y_train == 1).sum())

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= config.DECISION_THRESHOLD).astype(int)
    metrics = {
        "roc_auc": roc_auc_score(y_test, proba),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "brier": brier_score_loss(y_test, proba),
    }

    # --- SHAP: global + reference local explanations
    explainer = build_explainer(model)
    shap_df = shap_frame(explainer, X_test)
    importance = global_importance(shap_df)
    base_value = expected_value(explainer)

    # additivity sanity check: base + sum(SHAP) == model log-odds
    margin = model.predict(X_test, output_margin=True)
    additivity_err = float(np.max(np.abs(base_value + shap_df.sum(axis=1).values - margin)))
    metrics["shap_additivity_max_error"] = additivity_err

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="xgb-shap") as run:
        mlflow.set_tags({
            "git_commit": _git_commit(),
            "dataset": "UCI Statlog German Credit",
            "dataset_sha256": _sha256(config.DATA_PATH),
            "excluded_sensitive_features": ",".join(SENSITIVE_FEATURES),
            "explainer": "shap.TreeExplainer(tree_path_dependent)",
            "shap_version": shap.__version__,
        })
        mlflow.log_params({**params, "decision_threshold": config.DECISION_THRESHOLD,
                           "n_features": len(FEATURES), "n_train": len(X_train), "n_test": len(X_test)})
        mlflow.log_metrics(metrics)
        mlflow.log_metrics({f"shap_mean_abs__{f}": float(v) for f, v in importance.items()})

        signature = infer_signature(X_test, proba)
        model_info = mlflow.xgboost.log_model(
            model, name="model", signature=signature,
            input_example=X_test.head(3), registered_model_name=config.REGISTERED_MODEL_NAME,
        )
        # Explainer versioned as its own registered model, in the same run, embedding the
        # exact model file it explains (fingerprint checked in CI).
        fingerprint = model_fingerprint(model)
        config.ARTIFACTS_DIR.mkdir(exist_ok=True)
        model_file = save_model_file(model, config.ARTIFACTS_DIR)
        explainer_info = mlflow.pyfunc.log_model(
            name="explainer", python_model=ShapExplainerModel(),
            artifacts={"xgb_model": str(model_file)},
            code_paths=[str(config.ROOT / "src")],
            signature=infer_signature(X_test, shap_df),
            input_example=X_test.head(3),
            registered_model_name=config.EXPLAINER_MODEL_NAME,
        )
        mlflow.set_tag("model_fingerprint_sha256", fingerprint)

        ref = X_test.reset_index(drop=True)
        ref_shap = shap_df.reset_index(drop=True).add_prefix("shap__")
        reference = pd.concat([ref, ref_shap], axis=1)
        reference["proba_default"] = proba
        reference["y_true"] = y_test

        reference.to_parquet(config.ARTIFACTS_DIR / "reference_shap.parquet", index=False)
        X_train.reset_index(drop=True).to_parquet(config.ARTIFACTS_DIR / "reference_X_train.parquet",
                                                   index=False)

        global_expl = {
            "expected_value_log_odds": base_value,
            "ranking": list(importance.index),
            "mean_abs_shap": {k: round(float(v), 6) for k, v in importance.items()},
        }
        (config.ARTIFACTS_DIR / "global_explanation.json").write_text(json.dumps(global_expl, indent=2))

        for p in _save_plots(shap_df, X_test, explainer, proba):
            mlflow.log_artifact(str(p), artifact_path="shap_plots")
        mlflow.log_artifact(str(config.ARTIFACTS_DIR / "reference_shap.parquet"), "shap_reference")
        mlflow.log_artifact(str(config.ARTIFACTS_DIR / "global_explanation.json"), "shap_reference")

        client = MlflowClient()
        version = model_info.registered_model_version
        exp_version = explainer_info.registered_model_version
        explainer_uri = f"models:/{config.EXPLAINER_MODEL_NAME}/{exp_version}"
        client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, config.MODEL_ALIAS, version)
        client.set_registered_model_alias(config.EXPLAINER_MODEL_NAME, config.MODEL_ALIAS, exp_version)
        for name, v in [(config.REGISTERED_MODEL_NAME, version), (config.EXPLAINER_MODEL_NAME, exp_version)]:
            client.set_model_version_tag(name, v, "model_fingerprint_sha256", fingerprint)
            client.set_model_version_tag(name, v, "shap_top3", ",".join(importance.index[:3]))
        client.set_model_version_tag(config.REGISTERED_MODEL_NAME, version, "explainer_uri", explainer_uri)
        client.set_model_version_tag(config.EXPLAINER_MODEL_NAME, exp_version, "explains_model",
                                     f"models:/{config.REGISTERED_MODEL_NAME}/{version}")

        metadata = {
            "run_id": run.info.run_id,
            "model_name": config.REGISTERED_MODEL_NAME,
            "model_version": str(version),
            "model_uri": f"models:/{config.REGISTERED_MODEL_NAME}@{config.MODEL_ALIAS}",
            "explainer_name": config.EXPLAINER_MODEL_NAME,
            "explainer_version": str(exp_version),
            "explainer_uri": explainer_uri,
            "model_fingerprint_sha256": fingerprint,
            "features": FEATURES,
            "decision_threshold": config.DECISION_THRESHOLD,
            "metrics": {k: round(float(v), 6) for k, v in metrics.items()},
            "dataset_sha256": _sha256(config.DATA_PATH),
        }
        (config.ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
        mlflow.log_artifact(str(config.ARTIFACTS_DIR / "metadata.json"))

    if update_baseline:
        baseline = {"ranking": list(importance.index),
                    "mean_abs_shap": global_expl["mean_abs_shap"],
                    "model_version": str(version)}
        config.SHAP_BASELINE.write_text(json.dumps(baseline, indent=2))

    print(json.dumps({"run_id": metadata["run_id"], "model_version": metadata["model_version"],
                      **metadata["metrics"], "top5_shap": list(importance.index[:5])}, indent=2))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--update-baseline", action="store_true",
                        help="rewrite tests/shap_baseline.json with the new global SHAP ranking")
    args = parser.parse_args()
    train(update_baseline=args.update_baseline)
