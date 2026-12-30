"""
FedShield - backend/model_service.py

Model service for the Random Forest baseline (Phase 3), the standalone MLP (Phase 4) and the federated
global MLP (Phase 5/6). Nothing is trained when this module is imported or when a dashboard loads.

MODEL IDS
  random_forest:<name>      models/baseline/<name>.joblib      conventional baseline (NOT federated, no FedAvg)
  mlp:<name>                models/baseline/<name>.pt          standalone MLP (name starts with "mlp")
  global_mlp                models/global/global_mlp.pt        newest promoted federated global MLP
  global_mlp:<experiment>   models/global/experiments/<experiment>/global_mlp.pt

Functions (raise ServiceError subclasses):
  get_available_models() -> list[dict]
  get_model_info(model_id) -> dict
  get_model_metrics(model_id) -> dict                     metrics STORED by earlier runs (never invented)
  evaluate_model(model_id, threshold=0.5) -> dict         recomputes metrics from real predictions
  load_model(model_id) -> LoadedModel                     cached; backend use (detection service)
  load_random_forest(name) / load_global_mlp(experiment_id=None)
  train_random_forest_baseline(dataset_id, model_name, hyperparameters, test_size, seed, overwrite) -> dict
  clear_model_cache()

Feature order: every loaded model carries its ordered feature_names; the MLP models also carry the
preprocessor that matches them (own preprocessor for mlp:<name>, the SHARED one for global models).
"""

import json
import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backend import experiment_store as es
from backend import dataset_service
from backend.preprocessing import get_feature_names, load_preprocessor
from backend.service_common import (InvalidInputError, NotFoundError, UnavailableError, guarded, relative_path,
                                    require_number, to_jsonable)
from config import constants as C
from config.settings import BASELINE_MODEL_DIR, GLOBAL_MLP_PATH, GLOBAL_MODEL_DIR, SCALER_PATH
from machine_learning.random_forest import DEFAULT_MODEL_NAME as DEFAULT_RF_NAME
from machine_learning.random_forest import get_model_path as _check_rf_name
from machine_learning.random_forest import load_random_forest_model

logger = logging.getLogger(__name__)

SHARED_SCALER_PATH = SCALER_PATH          # patchable in tests
KIND_RF, KIND_MLP, KIND_GLOBAL = "random_forest", "mlp", "global_mlp"
MAX_CACHED_MODELS = 4
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ROLES = {KIND_RF: "conventional_baseline", KIND_MLP: "standalone_mlp", KIND_GLOBAL: "federated_global_model"}
_MODEL_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


@dataclass
class LoadedModel:
    """A model ready for prediction (for backend use; the frontend uses get_model_info instead)."""
    model_id: str
    kind: str                       # random_forest | mlp | global_mlp
    model_type: str                 # random_forest | mlp   (value stored in detections)
    name: Optional[str]
    feature_names: list
    model: Any                      # RF bundle dict, or a torch MLPClassifier in eval mode
    preprocessor: Optional[dict]    # MLP only
    experiment_id: Optional[str]
    metadata: dict
    loaded_at: str


# ---------------------------------------------------------------------------
# Ids and paths
# ---------------------------------------------------------------------------
def parse_model_id(model_id) -> tuple:
    """Return (kind, name) or raise InvalidInputError."""
    text = model_id.strip() if isinstance(model_id, str) else ""
    if text == KIND_GLOBAL:
        return KIND_GLOBAL, None
    kind, sep, name = text.partition(":")
    if sep and kind in (KIND_RF, KIND_MLP, KIND_GLOBAL) and _NAME_RE.match(name):
        if kind == KIND_MLP and not name.startswith("mlp"):
            raise InvalidInputError("Standalone MLP model names must start with 'mlp' (for example 'mlp:mlp_baseline').")
        return kind, name
    raise InvalidInputError(f"Invalid model id {model_id!r}. Use random_forest:<name>, mlp:<name>, "
                            "global_mlp or global_mlp:<experiment_id>.")


def _model_path(kind: str, name: Optional[str]) -> Path:
    if kind == KIND_RF:
        return Path(BASELINE_MODEL_DIR) / f"{name}.joblib"
    if kind == KIND_MLP:
        return Path(BASELINE_MODEL_DIR) / f"{name}.pt"
    if name is None:
        return Path(GLOBAL_MLP_PATH)
    return Path(GLOBAL_MODEL_DIR) / "experiments" / name / C.GLOBAL_MLP_FILENAME


def _sibling(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}{suffix}")


def _read_json(path: Path) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _experiment_metrics(experiment_id: str) -> Optional[dict]:
    row = es.get_experiment_record(experiment_id)
    if not row or row["status"] != C.RUN_STATUS_COMPLETED:
        return None
    return {"accuracy": row["final_accuracy"], "precision": row["final_precision"], "recall": row["final_recall"],
            "f1": row["final_f1_score"], "roc_auc": row["final_roc_auc"]}


def _display_id(kind: str, name: Optional[str]) -> str:
    return KIND_GLOBAL if kind == KIND_GLOBAL and name is None else f"{kind}:{name}"


def _entry(kind: str, name: Optional[str]) -> dict:
    path = _model_path(kind, name)
    exists = path.is_file()
    meta = (_read_json(_sibling(path, "_metadata.json")) or {}) if exists else {}
    metrics_doc = (_read_json(_sibling(path, "_metrics.json")) or {}) if exists else {}
    if kind == KIND_RF:
        info = meta.get("training_info") or {}
        dataset, trained_at = (info.get("dataset") or {}).get("dataset_name"), info.get("trained_at")
        metrics = metrics_doc.get("summary")
    else:
        dataset, trained_at = (meta.get("dataset_info") or {}).get("dataset_name"), meta.get("saved_at")
        metrics = metrics_doc.get("summary")
        if kind == KIND_GLOBAL and name:
            metrics = _experiment_metrics(name)
        if kind == KIND_GLOBAL and name is None:
            dataset = dataset or (meta.get("dataset_info") or {}).get("source_name")
    return {
        "model_id": _display_id(kind, name), "model_type": KIND_RF if kind == KIND_RF else KIND_MLP,
        "role": _ROLES[kind], "name": name or "global_mlp", "is_federated": kind == KIND_GLOBAL,
        "experiment_id": name if kind == KIND_GLOBAL else None, "available": exists,
        "path": relative_path(path), "num_features": meta.get("num_features") or meta.get("input_dim"),
        "dataset_name": dataset, "trained_at": trained_at, "metrics_summary": metrics,
        "notes": ("Random Forest baseline; cannot be federated or averaged." if kind == KIND_RF else
                  "PyTorch MLP trained with Flower FedAvg." if kind == KIND_GLOBAL else
                  "PyTorch MLP trained on a single dataset (not federated)."),
    }


@guarded
def get_available_models() -> list:
    """List the trained models found on disk (newest federated experiments first)."""
    entries = []
    base = Path(BASELINE_MODEL_DIR)
    if base.is_dir():
        for file in sorted(base.glob("*.joblib")):
            meta = _read_json(_sibling(file, "_metadata.json"))
            if _NAME_RE.match(file.stem) and meta and meta.get("model_type") == C.MODEL_RANDOM_FOREST:
                entries.append(_entry(KIND_RF, file.stem))
        for file in sorted(base.glob("*.pt")):
            meta = _read_json(_sibling(file, "_metadata.json"))
            if _NAME_RE.match(file.stem) and file.stem.startswith("mlp") and meta and meta.get("model_type") == C.MODEL_MLP:
                entries.append(_entry(KIND_MLP, file.stem))
    if Path(GLOBAL_MLP_PATH).is_file():
        current = _entry(KIND_GLOBAL, None)
        current["is_latest_promoted"] = True
        entries.append(current)
    root = Path(GLOBAL_MODEL_DIR) / "experiments"
    if root.is_dir():
        for folder in sorted(root.iterdir(), reverse=True):
            if folder.is_dir() and _NAME_RE.match(folder.name) and (folder / C.GLOBAL_MLP_FILENAME).is_file():
                entries.append(_entry(KIND_GLOBAL, folder.name))
    return to_jsonable(entries)


@guarded
def get_model_info(model_id: str) -> dict:
    """Return details of one model (architecture or hyperparameters, feature names, dataset, stored metrics)."""
    kind, name = parse_model_id(model_id)
    entry = _entry(kind, name)
    if not entry["available"]:
        raise NotFoundError(f"Model '{entry['model_id']}' was not found.")
    meta = _read_json(_sibling(_model_path(kind, name), "_metadata.json")) or {}
    if kind == KIND_RF:
        info = dict(meta.get("training_info") or {})
        entry.update({"hyperparameters": meta.get("hyperparameters"), "dataset": info.pop("dataset", None),
                      "training_info": info})
    else:
        entry.update({"architecture": meta.get("architecture"), "num_parameters": meta.get("num_parameters"),
                      "training_config": meta.get("training_config"), "dataset": meta.get("dataset_info"),
                      "federated": (meta.get("extra") or {}).get("federated")})
    entry["feature_count"] = len(meta.get("feature_names") or [])
    entry["feature_names"] = list(meta.get("feature_names") or [])
    return to_jsonable(entry)


@guarded
def get_model_metrics(model_id: str) -> dict:
    """Return metrics STORED by an earlier training/evaluation run. Use evaluate_model() to recompute."""
    kind, name = parse_model_id(model_id)
    path = _model_path(kind, name)
    if not path.is_file():
        raise NotFoundError(f"Model '{_display_id(kind, name)}' was not found.")
    if kind == KIND_GLOBAL:
        metrics = _experiment_metrics(name) if name else None
        if metrics is None:
            return {"model_id": _display_id(kind, name), "available": False,
                    "reason": "No stored final evaluation. Call evaluate_model() to compute it."}
        return {"model_id": _display_id(kind, name), "available": True, "source": "experiment database",
                "summary": metrics}
    doc = _read_json(_sibling(path, "_metrics.json"))
    if not doc or not doc.get("summary"):
        return {"model_id": _display_id(kind, name), "available": False,
                "reason": "No stored metrics. Call evaluate_model() to compute them."}
    return to_jsonable({"model_id": _display_id(kind, name), "available": True, "source": "stored metrics file",
                        "summary": doc["summary"], "metrics": doc.get("metrics"), "evaluated_at": doc.get("evaluated_at"),
                        "dataset": doc.get("dataset")})


# ---------------------------------------------------------------------------
# Loading (cached)
# ---------------------------------------------------------------------------
def _load_uncached(model_id: str, kind: str, name: Optional[str], path: Path) -> LoadedModel:
    meta = _read_json(_sibling(path, "_metadata.json")) or {}
    try:
        if kind == KIND_RF:
            bundle = load_random_forest_model(path)
            return LoadedModel(model_id, kind, C.MODEL_RANDOM_FOREST, name, list(bundle["feature_names"]), bundle,
                               None, None, meta, _now())
        if kind == KIND_MLP:
            from machine_learning.mlp_utils import get_preprocessor_paths, load_mlp_model
            model, metadata = load_mlp_model(path)
            preprocessor = load_preprocessor(get_preprocessor_paths(path)[0])
            features = list(metadata["feature_names"])
            if list(preprocessor["feature_names"]) != features:
                raise ValueError("the model's own preprocessor does not match its feature list")
            return LoadedModel(model_id, kind, C.MODEL_MLP, name, features, model, preprocessor, None, metadata, _now())
        from federated_learning.model_utils import check_model_compatibility, load_global_model
        model, metadata = load_global_model(path)
        preprocessor = load_preprocessor(SHARED_SCALER_PATH)
        features = get_feature_names(preprocessor)
        check_model_compatibility(model, features, metadata)
        return LoadedModel(model_id, kind, C.MODEL_MLP, name, features, model, preprocessor, name, metadata, _now())
    except FileNotFoundError as exc:
        raise UnavailableError(f"Model '{model_id}' needs a file that is missing: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - corrupted file, wrong library version, feature mismatch, ...
        extra = (" The global model does not match the dataset currently prepared; rebuild that dataset or train again."
                 if kind == KIND_GLOBAL else "")
        raise UnavailableError(f"Model '{model_id}' could not be loaded: {exc}.{extra}") from exc


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@guarded
def load_model(model_id: str) -> LoadedModel:
    """Load a model once and reuse it while its file is unchanged."""
    kind, name = parse_model_id(model_id)
    canonical = _display_id(kind, name)
    path = _model_path(kind, name)
    if not path.is_file():
        hint = ("Train it with train_random_forest_baseline()." if kind == KIND_RF else
                "Run federated training first." if kind == KIND_GLOBAL else "Train it with machine_learning.train_mlp.")
        raise NotFoundError(f"Model '{canonical}' was not found. {hint}")
    stat = path.stat()
    signature = (str(path), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(canonical)
    if cached and cached[0] == signature:
        return cached[1]
    loaded = _load_uncached(canonical, kind, name, path)
    with _CACHE_LOCK:
        _MODEL_CACHE.pop(canonical, None)
        _MODEL_CACHE[canonical] = (signature, loaded)
        while len(_MODEL_CACHE) > MAX_CACHED_MODELS:
            _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))
    return loaded


@guarded
def load_random_forest(name: str = DEFAULT_RF_NAME) -> LoadedModel:
    """Load a trained Random Forest baseline by name."""
    return load_model(f"{KIND_RF}:{name}")


@guarded
def load_global_mlp(experiment_id: Optional[str] = None) -> LoadedModel:
    """Load the newest promoted global MLP, or the global MLP of one experiment."""
    return load_model(KIND_GLOBAL if experiment_id is None else f"{KIND_GLOBAL}:{experiment_id}")


def clear_model_cache() -> None:
    """Forget loaded models (called automatically after training)."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


# ---------------------------------------------------------------------------
# Training and evaluation (delegated to Phases 3-6)
# ---------------------------------------------------------------------------
def _rf_training_runner():
    from machine_learning.train_model import run_training
    return run_training


@guarded
def train_random_forest_baseline(dataset_id: str = "synthetic", model_name: str = DEFAULT_RF_NAME,
                                 hyperparameters: Optional[dict] = None, test_size: Optional[float] = None,
                                 seed: Optional[int] = None, overwrite: bool = False) -> dict:
    """Train the Random Forest baseline with the Phase 3 workflow (SYNCHRONOUS; may take a while).

    Refuses to replace an existing model unless overwrite=True. Nothing else triggers training.
    """
    _check_rf_name(model_name)                                   # validates the name (RandomForestError)
    target = _model_path(KIND_RF, model_name)
    if target.exists() and not overwrite:
        raise InvalidInputError(f"Model 'random_forest:{model_name}' already exists. "
                                "Choose another model_name or pass overwrite=True.")
    path = dataset_service.resolve_dataset_path(dataset_id)
    result = _rf_training_runner()(str(path), hyperparameters=hyperparameters, test_size=test_size,
                                   random_seed=seed, model_name=model_name, save_plots=True)
    clear_model_cache()
    return to_jsonable({
        "model_id": f"{KIND_RF}:{model_name}", "dataset_id": dataset_id, "model_path": result.get("model_path"),
        "metrics_path": result.get("metrics_path"), "plot_paths": result.get("plot_paths"),
        "dataset": result.get("dataset"), "hyperparameters": result.get("hyperparameters"),
        "training_seconds": result.get("training_seconds"), "metrics": result.get("metrics"),
        "top_features": result.get("top_features"), "warnings": result.get("warnings", []),
        "evaluated_on": "held-out test split of the training dataset (never used for training)",
    })


@guarded
def evaluate_model(model_id: str, threshold: float = 0.5) -> dict:
    """Recompute metrics from REAL predictions on the model's held-out test data.

    threshold applies to MLP models only (the Random Forest uses its own decision rule).
    Note: the Phase 3/4 evaluators also refresh the model's stored metrics file.
    """
    kind, name = parse_model_id(model_id)
    thr = require_number(threshold, "threshold", low=0.0, high=1.0, low_open=True, high_open=True)
    path = _model_path(kind, name)
    if not path.is_file():
        raise NotFoundError(f"Model '{_display_id(kind, name)}' was not found.")
    if kind == KIND_RF:
        from machine_learning.train_model import run_evaluation
        result = run_evaluation(name, None, save_plots=False)
        metrics, dataset = result["metrics"], result["dataset"]
        evaluated_on = "held-out test split of the model's training dataset"
    elif kind == KIND_MLP:
        from machine_learning.evaluate_mlp import evaluate_saved_mlp
        result = evaluate_saved_mlp(name, thr, save_plots=False)
        metrics, dataset = result["metrics"], result["dataset"]
        evaluated_on = "held-out test split of the model's training dataset"
    else:
        from federated_learning.evaluation import evaluate_final_global_model
        result = evaluate_final_global_model(model_path=path, threshold=thr, save_outputs=False)
        metrics, dataset = result["metrics"], result["dataset"]
        evaluated_on = "held-out global test set (never used for local training)"
    return to_jsonable({"model_id": _display_id(kind, name), "threshold": thr if kind != KIND_RF else None,
                        "summary": {k: metrics.get(k) for k in C.METRIC_KEYS}, "metrics": metrics,
                        "dataset": dataset, "evaluated_on": evaluated_on})