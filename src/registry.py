"""Load the serving bundle (model + SHAP explainer + metadata).

Source order (env MODEL_SOURCE = auto | mlflow | local):
  * mlflow: model from the Model Registry alias `champion`, explainer from the SAME run
            (URI stored as a tag on the model version) -> model and explainer always match.
  * local : artifacts/model.json + an explainer rebuilt from it (used in Docker / offline).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from xgboost import XGBClassifier

from src import config
from src.explain import build_explainer
from src.explainer_model import model_fingerprint


@dataclass
class Bundle:
    model: XGBClassifier
    explainer: object
    metadata: dict
    source: str


class ExplainerMismatchError(RuntimeError):
    """The explainer does not explain the model being served."""


def _load_from_mlflow() -> Bundle:
    import mlflow
    import mlflow.pyfunc
    import mlflow.xgboost
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(config.REGISTERED_MODEL_NAME, config.MODEL_ALIAS)
    model = mlflow.xgboost.load_model(f"models:/{config.REGISTERED_MODEL_NAME}@{config.MODEL_ALIAS}")
    explainer_uri = mv.tags["explainer_uri"]
    wrapper = mlflow.pyfunc.load_model(explainer_uri).unwrap_python_model()

    served = model_fingerprint(model)
    if wrapper.fingerprint != served or mv.tags.get("model_fingerprint_sha256") != served:
        raise ExplainerMismatchError(
            f"explainer {explainer_uri} explains {wrapper.fingerprint[:12]}, model is {served[:12]}")

    metadata = _local_metadata()
    metadata.update({"run_id": mv.run_id, "model_version": str(mv.version),
                     "explainer_uri": explainer_uri, "model_fingerprint_sha256": served})
    return Bundle(model, wrapper.explainer, metadata, "mlflow")


def _local_metadata() -> dict:
    path = config.ARTIFACTS_DIR / "metadata.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _load_from_local() -> Bundle:
    model = XGBClassifier()
    model.load_model(config.ARTIFACTS_DIR / "model.json")
    return Bundle(model, build_explainer(model), _local_metadata(), "local")


def load_bundle(source: str | None = None) -> Bundle:
    source = source or os.getenv("MODEL_SOURCE", "auto")
    if source == "mlflow":
        return _load_from_mlflow()
    if source == "local":
        return _load_from_local()
    try:
        return _load_from_mlflow()
    except ExplainerMismatchError:
        raise                       # never serve explanations of another model
    except Exception as exc:
        print(f"[registry] MLflow unavailable ({type(exc).__name__}: {exc}); using local artifacts")
        return _load_from_local()
