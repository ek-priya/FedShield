"""
FedShield - federated_learning/model_utils.py

Shared helpers used by the Flower SERVER, the three CLIENTS and the training manager.

Connection to Phase 4
---------------------
Nothing is re-implemented here. The weight transfer is the Phase 4 contract from
machine_learning/mlp_utils.py:
  * get_parameters(model)  -> list of float32 NumPy arrays (Flower "NDArrays"),
                              order = model.named_parameters() = state_dict order
  * set_parameters(model, arrays) -> validates count, shape, dtype and finiteness
                              BEFORE loading, so a bad list leaves the model unchanged.
The MLP has no BatchNorm, so there are no buffers: every entry is a trainable parameter.
Models are saved as state_dict tensors only (no pickled Python objects).

What else is here
-----------------
* create_global_model(): the server's initial model (input size from the SHARED preprocessor).
* compute_model_signature(): short hash of architecture + ordered feature names. The server
  sends it with every instruction; each client compares it with its own, so a client with a
  different architecture or feature order refuses to train (clear error).
* save_global_model() / load_global_model().
* evaluate_model_on_arrays(): one evaluation routine for server, clients and verification.
* The RUN CONFIGURATION (a JSON file written by the training manager and read by the server
  and every client, so all of them build identical models).
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.preprocessing import get_input_dim, load_preprocessor
from config import constants as C
from config.settings import (
    GLOBAL_MLP_PATH,
    GLOBAL_MODEL_DIR,
    LOG_DIR,
    get_federated_config,
    get_training_config,
)
from machine_learning.evaluate_model import evaluate_binary_classifier
from machine_learning.mlp_model import (
    MLPClassifier,
    build_mlp,
    get_default_architecture,
    predict_probabilities,
)
from machine_learning.mlp_utils import (
    MLPUtilsError,
    get_model_parameters,
    load_mlp_model,
    save_mlp_model,
    set_model_parameters,
    validate_parameters,
)

logger = logging.getLogger(__name__)

FEDERATED_HISTORY_PATH = GLOBAL_MODEL_DIR / "federated_history.json"
FEDERATED_RUN_DIR = LOG_DIR / "federated"
HISTORY_FILENAME = "history.json"
RUN_CONFIG_FILENAME = "run_config.json"

COMPACT_METRIC_KEYS = (
    "accuracy", "precision", "recall", "f1", "loss", "roc_auc", "balanced_accuracy",
    "false_positive_rate", "false_negative_rate",
    "true_negatives", "false_positives", "false_negatives", "true_positives", "num_samples",
)

RUN_CONFIG_KEYS = (
    "run_id", "strategy", "client_ids", "num_rounds", "local_epochs", "batch_size",
    "learning_rate", "weight_decay", "use_pos_weight", "hidden_dims", "dropout",
    "random_seed", "validation_fraction", "threshold", "server_address",
    "min_successful_clients", "round_timeout_seconds", "connect_timeout_seconds",
    "model_path", "history_path", "run_dir",
)


class FederatedModelError(ValueError):
    """Raised for incompatible models/parameters or an invalid run configuration."""


# ---------------------------------------------------------------------------
# Model creation
# ---------------------------------------------------------------------------
def get_architecture_settings(hidden_dims=None, dropout=None) -> dict:
    """Return {'hidden_dims': [..], 'dropout': float}; defaults come from settings via Phase 4."""
    defaults = get_default_architecture()
    dims = defaults["hidden_dims"] if hidden_dims is None else hidden_dims
    rate = defaults["dropout"] if dropout is None else dropout
    return {"hidden_dims": [int(d) for d in dims], "dropout": float(rate)}


def create_global_model(preprocessor: dict = None, hidden_dims=None, dropout=None, seed: int = None) -> MLPClassifier:
    """Create the global MLP. input_dim = number of features of the SHARED preprocessor.

    The server and the three clients call this with the same arguments, so their
    architectures are identical. `seed` makes the initial weights reproducible.
    """
    pre = preprocessor if preprocessor is not None else load_preprocessor()
    arch = get_architecture_settings(hidden_dims, dropout)
    try:
        return build_mlp(get_input_dim(pre), arch["hidden_dims"], arch["dropout"], seed)
    except (ValueError, TypeError) as exc:
        raise FederatedModelError(f"Could not create the model: {exc}") from exc


def compute_model_signature(model: MLPClassifier, feature_names: list) -> str:
    """Return a 16-character hash of the architecture and the ordered feature names."""
    payload = json.dumps({"architecture": model.get_config(), "features": list(feature_names)}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Parameter transfer (thin wrappers over Phase 4 mlp_utils)
# ---------------------------------------------------------------------------
def get_parameters(model: MLPClassifier) -> list:
    """Export the parameters as float32 NumPy arrays in deterministic order."""
    try:
        return get_model_parameters(model)
    except MLPUtilsError as exc:
        raise FederatedModelError(str(exc)) from exc


def check_parameters(model: MLPClassifier, parameters) -> list:
    """Validate count, shapes, dtype and finiteness. Returns clean float32 copies."""
    try:
        return validate_parameters(model, parameters)
    except MLPUtilsError as exc:
        raise FederatedModelError(f"Incompatible parameters: {exc}") from exc


def set_parameters(model: MLPClassifier, parameters) -> None:
    """Load received NumPy arrays into the model (validated first)."""
    try:
        set_model_parameters(model, parameters)
    except MLPUtilsError as exc:
        raise FederatedModelError(f"Incompatible parameters: {exc}") from exc


def parameters_difference_norm(first: list, second: list) -> float:
    """Return the L2 distance between two parameter lists (0.0 means identical)."""
    if len(first) != len(second):
        raise FederatedModelError(f"Parameter lists differ in length ({len(first)} vs {len(second)}).")
    total = 0.0
    for a, b in zip(first, second):
        if a.shape != b.shape:
            raise FederatedModelError(f"Parameter shapes differ: {a.shape} vs {b.shape}.")
        diff = a.astype(np.float64) - b.astype(np.float64)
        total += float(np.sum(diff * diff))
    return float(np.sqrt(total))


# ---------------------------------------------------------------------------
# Saving / loading the global model
# ---------------------------------------------------------------------------
def save_global_model(
    model: MLPClassifier,
    feature_names: list,
    training_config: dict = None,
    dataset_info: dict = None,
    federated_info: dict = None,
    model_path=None,
) -> Path:
    """Save the global model's state_dict + metadata JSON (Phase 4 format). Returns the path."""
    path = Path(model_path) if model_path else GLOBAL_MLP_PATH
    extra = {
        "role": "global_model_fedavg",
        "federated": federated_info or {},
        "model_signature": compute_model_signature(model, feature_names),
    }
    try:
        return save_mlp_model(model, path, feature_names, training_config, dataset_info, extra)
    except MLPUtilsError as exc:
        raise FederatedModelError(str(exc)) from exc


def load_global_model(model_path=None, device="cpu") -> tuple:
    """Load the saved global model. Returns (model, metadata); the model is in eval mode."""
    path = Path(model_path) if model_path else GLOBAL_MLP_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Global model not found: {path}. Train it first: python -m federated_learning.training_manager"
        )
    try:
        return load_mlp_model(path, device)
    except MLPUtilsError as exc:
        raise FederatedModelError(str(exc)) from exc


def check_model_compatibility(model: MLPClassifier, feature_names: list, metadata: dict = None) -> None:
    """Raise a clear error unless the model matches the feature list (and the metadata, if given)."""
    if model.input_dim != len(feature_names):
        raise FederatedModelError(
            f"The model expects {model.input_dim} features but {len(feature_names)} feature names were given."
        )
    if metadata is not None and list(metadata.get("feature_names", [])) != list(feature_names):
        raise FederatedModelError("The model's feature names or their order differ from the preprocessor's.")


# ---------------------------------------------------------------------------
# Evaluation helpers (one implementation for server, clients and verification)
# ---------------------------------------------------------------------------
def evaluate_model_on_arrays(model: MLPClassifier, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    """Return the Phase 3 metric dictionary computed from the model's real predictions."""
    probability = predict_probabilities(model, X)
    predicted = (probability >= float(threshold)).astype(np.int64)
    return evaluate_binary_classifier(y, predicted, probability)


def compact_metrics(metrics: dict) -> dict:
    """Keep only the small, dashboard-friendly part of an evaluation dictionary."""
    return {key: metrics.get(key) for key in COMPACT_METRIC_KEYS}


# ---------------------------------------------------------------------------
# Run configuration (shared by server and clients through a JSON file)
# ---------------------------------------------------------------------------
def _int_at_least(name: str, value, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise FederatedModelError(f"'{name}' must be an integer >= {minimum} (got {value!r}).")
    return int(value)


def _number(name: str, value, low: float, high: float = None, low_open: bool = False, high_open: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise FederatedModelError(f"'{name}' must be a number (got {value!r}).")
    number = float(value)
    too_low = number <= low if low_open else number < low
    too_high = high is not None and (number >= high if high_open else number > high)
    if not np.isfinite(number) or too_low or too_high:
        raise FederatedModelError(f"'{name}' is out of range (got {value!r}).")
    return number


def validate_run_config(config: dict) -> dict:
    """Validate a run configuration and return a clean copy (raises FederatedModelError)."""
    if not isinstance(config, dict):
        raise FederatedModelError("The run configuration must be a dictionary.")
    missing = [k for k in RUN_CONFIG_KEYS if k not in config]
    if missing:
        raise FederatedModelError(f"The run configuration is missing keys: {missing}")

    clean = dict(config)
    ids = list(config["client_ids"])
    unknown = [c for c in ids if c not in C.CLIENT_IDS]
    if unknown or len(set(ids)) != len(ids) or len(ids) < 2:
        raise FederatedModelError(f"client_ids must be 2 or more different IDs from {C.CLIENT_IDS} (got {ids}).")
    clean["client_ids"] = ids
    clean["num_rounds"] = _int_at_least("num_rounds", config["num_rounds"], 1)
    clean["local_epochs"] = _int_at_least("local_epochs", config["local_epochs"], 1)
    clean["batch_size"] = _int_at_least("batch_size", config["batch_size"], 1)
    clean["random_seed"] = _int_at_least("random_seed", config["random_seed"], 0)
    clean["min_successful_clients"] = _int_at_least("min_successful_clients", config["min_successful_clients"], 1)
    if clean["min_successful_clients"] > len(ids):
        raise FederatedModelError("min_successful_clients cannot exceed the number of clients.")
    clean["learning_rate"] = _number("learning_rate", config["learning_rate"], 0.0, low_open=True, high=None)
    clean["weight_decay"] = _number("weight_decay", config["weight_decay"], 0.0)
    clean["validation_fraction"] = _number("validation_fraction", config["validation_fraction"], 0.0, 0.5, low_open=True)
    clean["threshold"] = _number("threshold", config["threshold"], 0.0, 1.0, low_open=True)
    clean["dropout"] = _number("dropout", config["dropout"], 0.0, 1.0)
    clean["round_timeout_seconds"] = _number("round_timeout_seconds", config["round_timeout_seconds"], 0.0, low_open=True)
    clean["connect_timeout_seconds"] = _number("connect_timeout_seconds", config["connect_timeout_seconds"], 0.0, low_open=True)
    clean["use_pos_weight"] = bool(config["use_pos_weight"])

    dims = config["hidden_dims"]
    if not isinstance(dims, (list, tuple)) or not dims:
        raise FederatedModelError("hidden_dims must be a non-empty list of integers.")
    clean["hidden_dims"] = [_int_at_least("hidden_dims entry", d, 1) for d in dims]

    address = str(config["server_address"])
    host, _, port = address.rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise FederatedModelError(f"server_address must look like 127.0.0.1:8080 (got {address!r}).")
    clean["server_address"] = address
    return clean


def build_run_config(overrides: dict = None) -> dict:
    """Build a run configuration from the project settings plus optional overrides."""
    federated = get_federated_config()
    training = get_training_config()
    arch = get_architecture_settings()
    run_id = datetime.now().strftime("fed_%Y%m%d_%H%M%S")

    config = {
        "run_id": run_id,
        "strategy": C.STRATEGY_FEDAVG,
        "client_ids": list(federated["client_ids"]),
        "num_rounds": federated["num_rounds"],
        "local_epochs": training["local_epochs"],
        "batch_size": training["batch_size"],
        "learning_rate": training["learning_rate"],
        "weight_decay": 0.0,
        "use_pos_weight": True,
        "hidden_dims": arch["hidden_dims"],
        "dropout": arch["dropout"],
        "random_seed": training["random_seed"],
        "validation_fraction": 0.1,
        "threshold": 0.5,
        "server_address": federated["server_address"],
        "min_successful_clients": None,
        "round_timeout_seconds": 1800,
        "connect_timeout_seconds": 180,
        "model_path": str(GLOBAL_MLP_PATH),
        "history_path": str(FEDERATED_HISTORY_PATH),
        "run_dir": None,
    }
    if overrides:
        unknown = sorted(set(overrides) - set(config))
        if unknown:
            raise FederatedModelError(f"Unknown run option(s): {unknown}")
        config.update({k: v for k, v in overrides.items() if v is not None})
    if config["min_successful_clients"] is None:
        config["min_successful_clients"] = len(config["client_ids"])
    if config["run_dir"] is None:
        config["run_dir"] = str(FEDERATED_RUN_DIR / config["run_id"])
    return validate_run_config(config)


def save_run_config(config: dict, path) -> Path:
    """Write the (validated) run configuration as JSON and return the path."""
    clean = validate_run_config(config)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(clean, file, indent=2)
    return path


def load_run_config(path) -> dict:
    """Read and validate a run configuration JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Run configuration not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as file:
            return validate_run_config(json.load(file))
    except json.JSONDecodeError as exc:
        raise FederatedModelError(f"{path.name} is not valid JSON: {exc}") from exc