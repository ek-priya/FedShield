"""
FedShield - machine_learning/random_forest.py

Random Forest classifier (conventional ML baseline, NOT federated).

Class convention (same as Phase 2):  0 = BENIGN,  1 = ATTACK.

Design
------
* Uses scikit-learn's RandomForestClassifier. Trees do not need feature
  scaling, so the model receives the cleaned, UNSCALED feature columns.
* A "model bundle" (a plain dictionary) keeps the fitted model TOGETHER with
  the ordered feature names, so prediction can always use the same columns in
  the same order. The bundle is saved with Joblib; a human-readable
  <name>_metadata.json is written next to it.
* Test data is never touched in this module. The caller passes the
  training data to train_random_forest().
* This module imports only `config` (see PROJECT_SPEC.md section 5).

Bundle layout
-------------
{
  "format_version": 1,
  "model_type": "random_forest",
  "model": RandomForestClassifier (fitted),
  "feature_names": [...],        # exact training order
  "class_names": ["BENIGN", "ATTACK"],
  "label_column": "Label",
  "hyperparameters": {...},
  "training_info": {...},
}

Security note: Joblib files can run code when loaded. Only load model files
created by this project.
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from config import constants as C
from config.settings import BASELINE_MODEL_DIR, RANDOM_FOREST_PATH, get_random_forest_config

logger = logging.getLogger(__name__)

MODEL_FORMAT_VERSION = 1

# ["BENIGN", "ATTACK"] - derived from constants.py so names stay consistent.
CLASS_NAMES = [name.upper() for name in C.BINARY_LABELS]

# "random_forest" (the stem of constants.RANDOM_FOREST_FILENAME)
DEFAULT_MODEL_NAME = Path(C.RANDOM_FOREST_FILENAME).stem
_MODEL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# settings.get_random_forest_config() does not define these three, so the
# module supplies defaults. "balanced" re-weights classes inversely to their
# frequency during TRAINING; it does not change the test data or the metrics.
_EXTRA_DEFAULTS = {
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "class_weight": "balanced",
}
_ALLOWED_HYPERPARAMETERS = (
    "n_estimators", "max_depth", "min_samples_split", "min_samples_leaf",
    "random_state", "class_weight", "n_jobs",
)
_VALID_CLASS_WEIGHTS = (None, "balanced", "balanced_subsample")

_REQUIRED_BUNDLE_KEYS = (
    "format_version", "model_type", "model", "feature_names",
    "class_names", "label_column", "hyperparameters", "training_info",
)


class RandomForestError(ValueError):
    """Raised for invalid input, invalid hyperparameters or unusable model files."""


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def get_model_path(model_name: str = DEFAULT_MODEL_NAME) -> Path:
    """Return models/baseline/<model_name>.joblib (the name may use letters, digits, _ and -)."""
    if not isinstance(model_name, str) or not _MODEL_NAME_PATTERN.match(model_name):
        raise RandomForestError(
            f"Invalid model name {model_name!r}. Use 1-64 letters, digits, '_' or '-'."
        )
    return BASELINE_MODEL_DIR / f"{model_name}.joblib"


def get_model_metadata_path(model_path: Path = RANDOM_FOREST_PATH) -> Path:
    """Return the JSON metadata path that belongs to a model file."""
    model_path = Path(model_path)
    return model_path.with_name(f"{model_path.stem}_metadata.json")


def get_model_metrics_path(model_path: Path = RANDOM_FOREST_PATH) -> Path:
    """Return the JSON metrics path that belongs to a model file."""
    model_path = Path(model_path)
    return model_path.with_name(f"{model_path.stem}_metrics.json")


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
def get_default_hyperparameters() -> dict:
    """Return the default hyperparameters (project settings + module defaults)."""
    params = dict(_EXTRA_DEFAULTS)
    params.update(get_random_forest_config())
    return params


def _check_int(name: str, value, minimum: int) -> int:
    """Return value as int, or raise an error if it is not an integer >= minimum."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise RandomForestError(f"'{name}' must be an integer >= {minimum} (got {value!r}).")
    return int(value)


def validate_hyperparameters(params: dict) -> dict:
    """Check every hyperparameter and return a clean dictionary of plain Python values."""
    unknown = sorted(set(params) - set(_ALLOWED_HYPERPARAMETERS))
    if unknown:
        raise RandomForestError(
            f"Unknown hyperparameter(s): {unknown}. Allowed: {list(_ALLOWED_HYPERPARAMETERS)}"
        )

    clean = {
        "n_estimators": _check_int("n_estimators", params["n_estimators"], 1),
        "min_samples_split": _check_int("min_samples_split", params["min_samples_split"], 2),
        "min_samples_leaf": _check_int("min_samples_leaf", params["min_samples_leaf"], 1),
        "random_state": _check_int("random_state", params["random_state"], 0),
    }

    max_depth = params["max_depth"]
    clean["max_depth"] = None if max_depth is None else _check_int("max_depth", max_depth, 1)

    class_weight = params["class_weight"]
    if class_weight not in _VALID_CLASS_WEIGHTS:
        raise RandomForestError(
            f"'class_weight' must be one of {list(_VALID_CLASS_WEIGHTS)} (got {class_weight!r})."
        )
    clean["class_weight"] = class_weight

    n_jobs = params["n_jobs"]
    if n_jobs is None:
        clean["n_jobs"] = None
    elif n_jobs == -1:
        clean["n_jobs"] = -1
    else:
        clean["n_jobs"] = _check_int("n_jobs", n_jobs, 1)
    return clean


def resolve_hyperparameters(params: dict = None) -> dict:
    """Merge user parameters over the defaults, validate and return the result."""
    resolved = get_default_hyperparameters()
    if params:
        unknown = sorted(set(params) - set(_ALLOWED_HYPERPARAMETERS))
        if unknown:
            raise RandomForestError(
                f"Unknown hyperparameter(s): {unknown}. Allowed: {list(_ALLOWED_HYPERPARAMETERS)}"
            )
        resolved.update(params)
    return validate_hyperparameters(resolved)


def create_random_forest_model(params: dict = None) -> RandomForestClassifier:
    """Create an UNTRAINED RandomForestClassifier from validated hyperparameters."""
    return RandomForestClassifier(**resolve_hyperparameters(params))


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def _validate_feature_frame(X, name: str = "X") -> pd.DataFrame:
    """Check that X is a non-empty DataFrame of finite numbers with unique text column names."""
    if not isinstance(X, pd.DataFrame):
        raise RandomForestError(f"{name} must be a pandas DataFrame (got {type(X).__name__}).")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise RandomForestError(f"{name} is empty (shape {X.shape}).")
    if not all(isinstance(c, str) for c in X.columns):
        raise RandomForestError(f"All column names of {name} must be text.")
    if not X.columns.is_unique:
        duplicates = X.columns[X.columns.duplicated()].tolist()
        raise RandomForestError(f"{name} has duplicate column names: {duplicates[:5]}")

    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise RandomForestError(
            f"{name} contains non-numeric column(s): {non_numeric[:8]}. The Random Forest "
            "needs numeric features. Convert or remove these columns first."
        )

    # Column by column keeps memory use low for large datasets.
    bad_columns = []
    for column in X.columns:
        values = X[column].to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(values).all():
            bad_columns.append(column)
    if bad_columns:
        raise RandomForestError(
            f"{name} contains NaN or infinite values in column(s): {bad_columns[:8]}. "
            "Clean the data first (backend.preprocessing.clean_dataset)."
        )
    return X


def _validate_labels(y, n_rows: int, name: str = "y") -> np.ndarray:
    """Return y as an int64 array of 0/1 values with the expected length."""
    array = np.asarray(y)
    if array.ndim != 1:
        raise RandomForestError(f"{name} must be one-dimensional (got shape {array.shape}).")
    if len(array) != n_rows:
        raise RandomForestError(f"{name} has {len(array)} values but X has {n_rows} rows.")
    if array.dtype.kind not in "iufb":
        raise RandomForestError(
            f"{name} must contain 0/1 numbers (0 = BENIGN, 1 = ATTACK); got dtype {array.dtype}."
        )
    if not np.isin(array, [0, 1]).all():
        raise RandomForestError(f"{name} may only contain the values 0 and 1.")
    return array.astype(np.int64)


def _check_bundle(bundle) -> None:
    """Raise a clear error if `bundle` is not a valid Random Forest bundle."""
    if not isinstance(bundle, dict):
        raise RandomForestError("The model bundle must be the dictionary returned by train_random_forest().")
    missing = [k for k in _REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise RandomForestError(f"The model bundle is missing keys: {missing}")
    if bundle["model_type"] != C.MODEL_RANDOM_FOREST:
        raise RandomForestError(
            f"Incompatible model type '{bundle['model_type']}' (expected '{C.MODEL_RANDOM_FOREST}')."
        )
    model = bundle["model"]
    if not isinstance(model, RandomForestClassifier):
        raise RandomForestError("The bundle does not contain a scikit-learn RandomForestClassifier.")
    if not hasattr(model, "classes_"):
        raise RandomForestError("The model in the bundle has not been trained.")
    names = bundle["feature_names"]
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise RandomForestError("The bundle's feature_names must be a non-empty list of unique names.")
    if len(names) != model.n_features_in_:
        raise RandomForestError(
            f"The bundle lists {len(names)} features but the model was trained on {model.n_features_in_}."
        )
    if list(model.classes_) != [0, 1]:
        raise RandomForestError(
            f"The model must be trained on classes [0, 1] but has {list(model.classes_)}."
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_random_forest(X_train: pd.DataFrame, y_train, params: dict = None) -> dict:
    """Train a Random Forest on TRAINING data only and return the model bundle.

    X_train : DataFrame of numeric features (no label, no identifier columns)
    y_train : array-like of 0/1 labels (0 = BENIGN, 1 = ATTACK)
    params  : optional hyperparameter overrides (see resolve_hyperparameters)
    """
    X = _validate_feature_frame(X_train, "X_train")
    y = _validate_labels(y_train, len(X), "y_train")

    counts = np.bincount(y, minlength=2)
    if counts[0] == 0 or counts[1] == 0:
        raise RandomForestError(
            "The training data must contain BENIGN and ATTACK records "
            f"(found {int(counts[0])} benign, {int(counts[1])} attack)."
        )

    hyperparameters = resolve_hyperparameters(params)
    model = RandomForestClassifier(**hyperparameters)

    started = time.perf_counter()
    try:
        model.fit(X, y)
    except MemoryError as exc:
        raise RandomForestError(
            "Not enough memory to train the Random Forest. Use fewer trees (--n-estimators), "
            "limit the depth (--max-depth) or use a smaller dataset."
        ) from exc
    except ValueError as exc:
        raise RandomForestError(f"Training failed: {exc}") from exc
    seconds = time.perf_counter() - started

    return {
        "format_version": MODEL_FORMAT_VERSION,
        "model_type": C.MODEL_RANDOM_FOREST,
        "model": model,
        "feature_names": [str(c) for c in X.columns],   # exact training order
        "class_names": list(CLASS_NAMES),
        "label_column": C.LABEL_COLUMN,
        "hyperparameters": hyperparameters,
        "training_info": {
            "num_train_samples": int(len(X)),
            "num_features": int(X.shape[1]),
            "class_counts": {CLASS_NAMES[0]: int(counts[0]), CLASS_NAMES[1]: int(counts[1])},
            "training_seconds": round(seconds, 3),
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "sklearn_version": sklearn.__version__,
        },
    }


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict_random_forest(bundle: dict, X: pd.DataFrame) -> tuple:
    """Predict with a trained bundle. Returns (y_pred, attack_probability).

    y_pred             : int64 array, 0 = BENIGN, 1 = ATTACK
    attack_probability : float64 array in [0, 1] (share of tree votes for ATTACK;
                         NOT a calibrated probability)

    X must contain exactly the training features. Missing or unexpected columns
    raise an error. If only the ORDER differs, the columns are put in the
    training order (checked, not guessed).
    """
    _check_bundle(bundle)
    X = _validate_feature_frame(X, "X")

    expected = bundle["feature_names"]
    columns = list(X.columns)
    missing = [c for c in expected if c not in columns]
    unexpected = [c for c in columns if c not in expected]
    if missing or unexpected:
        parts = []
        if missing:
            parts.append(f"missing {len(missing)} feature(s): {missing[:8]}")
        if unexpected:
            parts.append(f"unexpected {len(unexpected)} column(s): {unexpected[:8]}")
        raise RandomForestError(
            "The input features do not match the model's training features - " + "; ".join(parts)
        )
    if columns != expected:
        X = X[expected]   # same set of columns, only the order differed

    model = bundle["model"]
    probabilities = model.predict_proba(X)
    classes = np.asarray(model.classes_)
    y_pred = classes[np.argmax(probabilities, axis=1)].astype(np.int64)
    attack_probability = probabilities[:, int(np.flatnonzero(classes == 1)[0])].astype(np.float64)
    return y_pred, attack_probability


def get_feature_importance(bundle: dict, top_n: int = None) -> pd.DataFrame:
    """Return a DataFrame [rank, feature, importance], most important first.

    Importance = mean decrease in impurity measured on the TRAINING data. It
    shows what the forest used, not a causal explanation, and it can favour
    features with many distinct values.
    """
    _check_bundle(bundle)
    table = pd.DataFrame({
        "feature": bundle["feature_names"],
        "importance": bundle["model"].feature_importances_.astype(float),
    })
    table = table.sort_values("importance", ascending=False, kind="mergesort").reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    if top_n is not None:
        top_n = _check_int("top_n", top_n, 1)
        table = table.head(top_n)
    return table


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------
def save_random_forest_model(bundle: dict, model_path: Path = RANDOM_FOREST_PATH) -> Path:
    """Save the bundle with Joblib plus a readable <name>_metadata.json. Returns the model path."""
    _check_bundle(bundle)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file first so a failure cannot leave a half-written model.
    temp_path = model_path.with_name(model_path.name + ".tmp")
    try:
        joblib.dump(bundle, temp_path, compress=3)
        temp_path.replace(model_path)
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        raise RandomForestError(f"Could not save the model to {model_path}: {exc}") from exc

    metadata = {
        "format_version": bundle["format_version"],
        "model_type": bundle["model_type"],
        "model_file": model_path.name,
        "class_names": bundle["class_names"],
        "label_column": bundle["label_column"],
        "num_features": len(bundle["feature_names"]),
        "feature_names": bundle["feature_names"],
        "hyperparameters": bundle["hyperparameters"],
        "training_info": bundle["training_info"],
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(get_model_metadata_path(model_path), "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, default=str)
    return model_path


def load_random_forest_model(model_path: Path = RANDOM_FOREST_PATH) -> dict:
    """Load and validate a bundle saved by save_random_forest_model()."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Train it first: "
            "python -m machine_learning.train_model --dataset <csv>"
        )
    try:
        bundle = joblib.load(model_path)
    except Exception as exc:  # corrupted file, different library version, ...
        raise RandomForestError(
            f"Could not load '{model_path.name}': {exc}. The file may be corrupted or created "
            "with a different scikit-learn version; train the model again."
        ) from exc

    _check_bundle(bundle)
    saved_version = bundle["training_info"].get("sklearn_version")
    if saved_version and saved_version != sklearn.__version__:
        logger.warning(
            "Model was trained with scikit-learn %s but %s is installed.",
            saved_version, sklearn.__version__,
        )
    return bundle