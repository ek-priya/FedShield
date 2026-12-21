"""
FedShield - machine_learning/train_mlp.py

Local MLP training. ONE training routine serves two situations:

1. STANDALONE (this file's command line):
   dataset -> clean -> stratified train/test split -> (validation part of TRAIN)
   -> fit preprocessor on the training rows only -> train -> evaluate -> save.

2. FEDERATED (Phase 5, Flower client) - the same train_mlp() function:
       model = create_mlp_from_preprocessor(shared_preprocessor)
       set_model_parameters(model, global_parameters)        # from the server
       X, y = get_client_arrays(client_id, shared_preprocessor, "train")
       result = train_mlp(model, X, y, {"epochs": local_epochs, "random_seed": seed + round})
       return get_model_parameters(model), result["num_samples"], {...}
   Raw client rows never leave the client; only parameters and counts are returned.
   A fresh Adam optimizer is created in every call (normal for federated clients).

NO DATA LEAKAGE
---------------
* The test split is made BEFORE anything is fitted and is not touched until
  training has finished.
* The preprocessor (feature order + scaler) is fitted on the rows the model
  trains on and then only applied to validation and test rows.
* The optional validation rows are carved out of the TRAINING part. They are
  only monitored (no early stopping, no model selection).
* Federated clients use ONE shared preprocessor; never fit a scaler per client.

CLASS IMBALANCE
---------------
By default BCEWithLogitsLoss gets pos_weight = n_benign / n_attack of the
training data (clipped to 0.1 ... 10). This weights the training loss only; the
test data and metrics are untouched. It shifts probabilities, so check the
metrics at the 0.5 threshold and at others (evaluate_mlp --threshold).

Run from the FedShield folder:
  python -m machine_learning.train_mlp --dataset data/processed/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_prepared.csv
  python -m machine_learning.train_mlp --dataset data/sample/synthetic_traffic.csv --model-name mlp_synthetic
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend.preprocessing import fit_preprocessor, get_input_dim, save_preprocessor, transform_dataset
from config import constants as C
from config.settings import LOG_LEVEL, PROJECT_ROOT, RANDOM_SEED, ensure_directories, get_training_config
from machine_learning.evaluate_mlp import (
    DEFAULT_THRESHOLD,
    evaluate_mlp,
    format_mlp_evaluation,
    save_mlp_evaluation,
)
from machine_learning.mlp_model import MLPClassifier, build_mlp
from machine_learning.mlp_utils import (
    DEFAULT_MLP_MODEL_NAME,
    get_device,
    get_history_path,
    get_mlp_model_path,
    get_preprocessor_paths,
    load_model_metadata,
    get_model_metadata_path,
    save_mlp_model,
    set_global_seed,
)
from machine_learning.train_model import load_and_split_dataset, resolve_dataset_path

logger = logging.getLogger(__name__)

DEFAULT_EPOCHS = 20
DEFAULT_VALIDATION_FRACTION = 0.1
MIN_POS_WEIGHT = 0.1
MAX_POS_WEIGHT = 10.0
EVAL_BATCH_SIZE = 4096

_ALLOWED_CONFIG_KEYS = ("epochs", "batch_size", "learning_rate", "weight_decay", "use_pos_weight", "random_seed")


class MLPTrainingError(ValueError):
    """Raised when training data or settings are invalid, or training fails."""


# ---------------------------------------------------------------------------
# Configuration and validation
# ---------------------------------------------------------------------------
def get_mlp_training_config(overrides: dict = None) -> dict:
    """Return the training configuration: project defaults + overrides (None values are ignored).

    Keys: epochs, batch_size, learning_rate, weight_decay, use_pos_weight, random_seed.
    Defaults for batch_size, learning_rate and random_seed come from settings.get_training_config().
    """
    base = get_training_config()
    config = {
        "epochs": DEFAULT_EPOCHS,
        "batch_size": base["batch_size"],
        "learning_rate": base["learning_rate"],
        "weight_decay": 0.0,
        "use_pos_weight": True,
        "random_seed": base["random_seed"],
    }
    if overrides:
        unknown = sorted(set(overrides) - set(_ALLOWED_CONFIG_KEYS))
        if unknown:
            raise MLPTrainingError(f"Unknown training option(s): {unknown}. Allowed: {list(_ALLOWED_CONFIG_KEYS)}")
        config.update({k: v for k, v in overrides.items() if v is not None})

    for key in ("epochs", "batch_size"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise MLPTrainingError(f"'{key}' must be an integer >= 1 (got {value!r}).")
        config[key] = int(value)
    if isinstance(config["random_seed"], bool) or not isinstance(config["random_seed"], (int, np.integer)) \
            or config["random_seed"] < 0:
        raise MLPTrainingError(f"'random_seed' must be an integer >= 0 (got {config['random_seed']!r}).")
    config["random_seed"] = int(config["random_seed"])
    if not isinstance(config["learning_rate"], (int, float)) or not config["learning_rate"] > 0:
        raise MLPTrainingError(f"'learning_rate' must be a number > 0 (got {config['learning_rate']!r}).")
    config["learning_rate"] = float(config["learning_rate"])
    if not isinstance(config["weight_decay"], (int, float)) or config["weight_decay"] < 0:
        raise MLPTrainingError(f"'weight_decay' must be a number >= 0 (got {config['weight_decay']!r}).")
    config["weight_decay"] = float(config["weight_decay"])
    config["use_pos_weight"] = bool(config["use_pos_weight"])
    return config


def validate_training_arrays(model: MLPClassifier, X, y, name: str = "training") -> tuple:
    """Check feature matrix and labels. Returns (X float32 C-contiguous, y int64)."""
    if not isinstance(model, MLPClassifier):
        raise MLPTrainingError(f"model must be an MLPClassifier (got {type(model).__name__}).")
    X_array = np.asarray(X)
    if X_array.ndim != 2:
        raise MLPTrainingError(f"{name} features must be a 2-D array (got shape {X_array.shape}).")
    if X_array.shape[0] == 0:
        raise MLPTrainingError(f"The {name} data is empty.")
    if X_array.dtype.kind not in "iuf":
        raise MLPTrainingError(f"{name} features must be numeric (got dtype {X_array.dtype}).")
    if X_array.shape[1] != model.input_dim:
        raise MLPTrainingError(
            f"The {name} data has {X_array.shape[1]} features but the model expects {model.input_dim}. "
            "All clients and the global model must use the same preprocessor."
        )
    X_array = np.ascontiguousarray(X_array, dtype=np.float32)
    if not np.isfinite(X_array).all():
        raise MLPTrainingError(f"The {name} features contain NaN or infinite values.")

    y_array = np.asarray(y)
    if y_array.ndim != 1 or len(y_array) != len(X_array):
        raise MLPTrainingError(f"The {name} labels must be 1-D with {len(X_array)} values (got {y_array.shape}).")
    if y_array.dtype.kind not in "iufb" or not np.isin(y_array, [0, 1]).all():
        raise MLPTrainingError(f"The {name} labels may only be 0 (BENIGN) or 1 (ATTACK).")
    return X_array, y_array.astype(np.int64)


def compute_pos_weight(y: np.ndarray) -> float:
    """Return n_benign / n_attack clipped to [0.1, 10]; 1.0 when a class is missing."""
    y_array = np.asarray(y)
    positives = int((y_array == 1).sum())
    negatives = int((y_array == 0).sum())
    if positives == 0 or negatives == 0:
        logger.warning("Only one class in the training data; pos_weight is set to 1.0.")
        return 1.0
    return float(np.clip(negatives / positives, MIN_POS_WEIGHT, MAX_POS_WEIGHT))


# ---------------------------------------------------------------------------
# Data loading and the training loop
# ---------------------------------------------------------------------------
def create_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = True,
    seed: int = None,
    drop_last: bool = False,
) -> DataLoader:
    """Create a DataLoader of (features float32, label float32) batches.

    The shuffling order is reproducible (own seeded generator). num_workers=0
    avoids multiprocessing problems on Windows.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise MLPTrainingError(f"batch_size must be an integer >= 1 (got {batch_size!r}).")
    X_array = np.array(X, dtype=np.float32, order="C")
    y_array = np.array(y, dtype=np.float32)
    if X_array.ndim != 2 or y_array.ndim != 1 or len(X_array) != len(y_array) or len(X_array) == 0:
        raise MLPTrainingError(
            f"X must be 2-D and y 1-D with the same non-zero length (got {X_array.shape} and {y_array.shape})."
        )
    dataset = TensorDataset(torch.from_numpy(X_array), torch.from_numpy(y_array))
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(RANDOM_SEED if seed is None else int(seed))
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=shuffle, drop_last=drop_last,
                      generator=generator, num_workers=0)


def train_one_epoch(model: MLPClassifier, loader: DataLoader, criterion, optimizer, device) -> float:
    """Train for one pass over the loader. Returns the mean loss per record."""
    model.train()
    total_loss, total_records = 0.0, 0
    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(features), labels)
        if not torch.isfinite(loss):
            raise MLPTrainingError(
                "The training loss became NaN or infinite. Try a smaller --learning-rate."
            )
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(labels)
        total_records += len(labels)
    if total_records == 0:
        raise MLPTrainingError("The data loader produced no batches.")
    return total_loss / total_records


def compute_loss(model: MLPClassifier, X: np.ndarray, y: np.ndarray, criterion, device,
                 batch_size: int = EVAL_BATCH_SIZE) -> float:
    """Mean loss on a dataset in evaluation mode (no gradients, no weight updates)."""
    loader = create_dataloader(X, y, batch_size, shuffle=False)
    model.eval()
    total_loss, total_records = 0.0, 0
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            total_loss += float(criterion(model(features), labels).item()) * len(labels)
            total_records += len(labels)
    return total_loss / total_records


def train_mlp(
    model: MLPClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: dict = None,
    device=None,
    X_val: np.ndarray = None,
    y_val: np.ndarray = None,
    verbose: bool = False,
) -> dict:
    """Train `model` IN PLACE on (X_train, y_train) and return a result dictionary.

    The model may be new (standalone) or may already hold global parameters
    (federated). X must be PREPROCESSED with the shared/fitted preprocessor.
    Global PyTorch/NumPy random seeds are reset from config["random_seed"].
    After training the model is moved back to the CPU and set to eval mode.

    Returns: {"history": {"epoch", "train_loss", "val_loss"}, "num_samples",
              "final_train_loss", "config", "pos_weight", "device", "training_seconds"}
    """
    cfg = get_mlp_training_config(config)
    device = torch.device("cpu") if device is None else torch.device(device)
    X, y = validate_training_arrays(model, X_train, y_train, "training")

    use_validation = X_val is not None and y_val is not None and len(X_val) > 0
    if use_validation:
        X_val, y_val = validate_training_arrays(model, X_val, y_val, "validation")

    set_global_seed(cfg["random_seed"])
    pos_weight = compute_pos_weight(y) if cfg["use_pos_weight"] else None
    pos_tensor = None if pos_weight is None else torch.tensor([pos_weight], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_tensor)

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    started = time.perf_counter()
    try:
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        loader = create_dataloader(X, y, cfg["batch_size"], shuffle=True, seed=cfg["random_seed"])
        for epoch in range(1, cfg["epochs"] + 1):
            train_loss = train_one_epoch(model, loader, criterion, optimizer, device)
            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            line = f"  epoch {epoch:>3}/{cfg['epochs']}  train loss {train_loss:.5f}"
            if use_validation:
                val_loss = compute_loss(model, X_val, y_val, criterion, device)
                history["val_loss"].append(val_loss)
                line += f"  validation loss {val_loss:.5f}"
            if verbose:
                print(line, flush=True)
    except RuntimeError as exc:   # for example out of memory on the GPU
        raise MLPTrainingError(f"Training failed: {exc}") from exc
    finally:
        model.to("cpu")
        model.eval()

    return {
        "history": history,
        "num_samples": int(len(X)),
        "final_train_loss": history["train_loss"][-1],
        "config": cfg,
        "pos_weight": pos_weight,
        "device": str(device),
        "training_seconds": round(time.perf_counter() - started, 3),
    }


def save_training_history(history: dict, path: Path, extra: dict = None) -> Path:
    """Save the per-epoch losses (and optional extra information) as JSON; returns the path."""
    if not history or not history.get("train_loss"):
        raise MLPTrainingError("There is no training history to save.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"saved_at": datetime.now(timezone.utc).isoformat(), "history": history}
    if extra:
        payload.update(extra)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=str)
    return path


def create_mlp_from_preprocessor(preprocessor: dict, hidden_dims=None, dropout: float = None,
                                 seed: int = None) -> MLPClassifier:
    """Build an MLP whose input size equals the preprocessor's feature count.

    Phase 5: the server and the three clients call this with the SAME shared
    preprocessor and the same arguments, so their architectures are identical.
    """
    return build_mlp(get_input_dim(preprocessor), hidden_dims, dropout, seed)


# ---------------------------------------------------------------------------
# Standalone workflow
# ---------------------------------------------------------------------------
def _relative_to_project(path: Path) -> str:
    """Return a path relative to the project root (forward slashes) when possible."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _split_validation(X_df: pd.DataFrame, y: np.ndarray, fraction: float, seed: int) -> tuple:
    """Split TRAINING rows into (fit, validation). Returns (X_fit, y_fit, X_val, y_val)."""
    if fraction is None or fraction <= 0:
        return X_df.reset_index(drop=True), y, None, None
    if not 0.0 < fraction < 0.5:
        raise MLPTrainingError("--validation-fraction must be 0 (off) or between 0 and 0.5.")
    try:
        fit_idx, val_idx = train_test_split(
            np.arange(len(y)), test_size=fraction, random_state=seed, stratify=y
        )
    except ValueError as exc:
        raise MLPTrainingError(f"Could not create a stratified validation split: {exc}") from exc
    fit_idx, val_idx = np.sort(fit_idx), np.sort(val_idx)
    return (X_df.iloc[fit_idx].reset_index(drop=True), y[fit_idx],
            X_df.iloc[val_idx].reset_index(drop=True), y[val_idx])


def _class_counts(y: np.ndarray) -> dict:
    """Return {'BENIGN': n, 'ATTACK': n}."""
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=2)
    return {"BENIGN": int(counts[0]), "ATTACK": int(counts[1])}


def _read_previous_dataset_name(model_path: Path):
    """Return the dataset name of an existing model with this name (or None)."""
    if not model_path.exists():
        return None
    try:
        return load_model_metadata(get_model_metadata_path(model_path))["dataset_info"]["dataset_name"]
    except (OSError, KeyError, TypeError, ValueError):
        return "unknown dataset"


def run_mlp_training(
    dataset,
    model_name: str = DEFAULT_MLP_MODEL_NAME,
    training_overrides: dict = None,
    hidden_dims=None,
    dropout: float = None,
    test_size: float = None,
    random_seed: int = None,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    prefer_cuda: bool = True,
    evaluate: bool = True,
    threshold: float = DEFAULT_THRESHOLD,
    save_plots: bool = True,
    verbose: bool = True,
) -> dict:
    """Run the standalone workflow and return a result dictionary."""
    ensure_directories()
    model_path = get_mlp_model_path(model_name)
    dataset_path = resolve_dataset_path(dataset)           # 'synthetic', 'cicids2017' or a file path
    seed = RANDOM_SEED if random_seed is None else int(random_seed)
    overrides = dict(training_overrides or {})
    overrides["random_seed"] = seed
    config = get_mlp_training_config(overrides)
    device = get_device(prefer_cuda)
    warnings = []

    # 1. load, validate, clean, split train/test (Phase 3 workflow = Phase 2 functions)
    split = load_and_split_dataset(dataset_path, test_size, seed)
    label_column = split["label_column"]

    # 2. validation part comes out of the TRAINING rows only
    X_fit_df, y_fit, X_val_df, y_val = _split_validation(
        split["X_train"], split["y_train"], validation_fraction, seed
    )

    # 3. fit the preprocessor on the training (fit) rows ONLY
    fit_frame = X_fit_df.copy()
    fit_frame[label_column] = y_fit
    preprocessor = fit_preprocessor(fit_frame, label_column)
    if list(preprocessor["feature_names"]) != list(split["feature_names"]):
        raise MLPTrainingError("The preprocessor features differ from the dataset features.")
    feature_names = list(preprocessor["feature_names"])

    X_fit, _ = transform_dataset(X_fit_df, preprocessor)
    X_val = None if X_val_df is None else transform_dataset(X_val_df, preprocessor)[0]

    # 4. build and train (the test set is not touched here)
    model = build_mlp(get_input_dim(preprocessor), hidden_dims, dropout, seed=seed)
    if verbose:
        print(f"Training on {len(y_fit):,} records, {len(feature_names)} features, device: {device}")
    training = train_mlp(model, X_fit, y_fit, config, device, X_val, y_val, verbose=verbose)

    # 5. only now is the test set transformed (with the already-fitted preprocessor)
    X_test, _ = transform_dataset(split["X_test"], preprocessor)
    y_test = split["y_test"]

    path = Path(split["dataset_path"])
    dataset_info = {
        "dataset_name": path.name,
        "dataset_path": _relative_to_project(path),
        "source": C.DATASET_SOURCE_SYNTHETIC if path.name.lower().startswith("synthetic") else "user-provided",
        "label_column": label_column,
        "test_size": split["test_size"],
        "random_seed": seed,
        "validation_fraction": validation_fraction,
        "rows_before_cleaning": split["cleaning_report"]["rows_before"],
        "rows_after_cleaning": split["cleaning_report"]["rows_after"],
        "num_features": len(feature_names),
        "fit_rows": int(len(y_fit)),
        "validation_rows": 0 if y_val is None else int(len(y_val)),
        "test_rows": int(len(y_test)),
        "fit_class_counts": _class_counts(y_fit),
        "test_class_counts": _class_counts(y_test),
        "test_fingerprint": split["test_fingerprint"],
    }

    # 6. save preprocessor, model + metadata, history
    replaced = _read_previous_dataset_name(model_path)
    scaler_path, names_path = get_preprocessor_paths(model_path)
    save_preprocessor(preprocessor, scaler_path, names_path)
    save_mlp_model(
        model, model_path, feature_names,
        training_config={**training["config"], "pos_weight": training["pos_weight"],
                         "device": training["device"], "training_seconds": training["training_seconds"],
                         "final_train_loss": training["final_train_loss"]},
        dataset_info=dataset_info,
        extra={"preprocessor_file": scaler_path.name, "threshold_default": DEFAULT_THRESHOLD},
    )
    history_path = save_training_history(training["history"], get_history_path(model_path),
                                         {"model_name": model_name, "config": training["config"]})

    # 7. evaluate on the held-out test set
    metrics, evaluation_paths = None, {"metrics_path": None, "plot_paths": {}, "warnings": []}
    if evaluate:
        try:
            metrics = evaluate_mlp(model, X_test, y_test, threshold, device, EVAL_BATCH_SIZE)
            evaluation_paths = save_mlp_evaluation(
                metrics, model_name, dataset_info, training["history"], training["config"], save_plots
            )
            warnings.extend(evaluation_paths["warnings"])
        except (ValueError, OSError, RuntimeError) as exc:
            warnings.append(f"Evaluation failed (the model was still saved): {exc}")

    return {
        "model_name": model_name,
        "model_path": model_path,
        "metadata_path": get_model_metadata_path(model_path),
        "history_path": history_path,
        "preprocessor_path": scaler_path,
        "dataset": dataset_info,
        "training": training,
        "metrics": metrics,
        "metrics_path": evaluation_paths["metrics_path"],
        "plot_paths": evaluation_paths["plot_paths"],
        "replaced_model_dataset": replaced,
        "warnings": warnings,
        "num_parameters": model.count_parameters(),
        "architecture": model.get_config(),
    }


def format_training_summary(result: dict) -> str:
    """Return a readable summary of run_mlp_training()."""
    info, training = result["dataset"], result["training"]
    fit, test = info["fit_class_counts"], info["test_class_counts"]
    lines = ["=" * 70, "MLP TRAINING SUMMARY", "=" * 70]
    if info["source"] == C.DATASET_SOURCE_SYNTHETIC:
        lines += ["NOTE: SYNTHETIC data. These numbers only prove the software works; they say",
                  "nothing about real cyberattack detection.", ""]
    arch = result["architecture"]
    history = training["history"]
    lines += [
        f"Dataset              : {info['dataset_name']}",
        f"Rows (before/after cleaning): {info['rows_before_cleaning']:,} / {info['rows_after_cleaning']:,}",
        f"Features             : {info['num_features']}",
        f"Training rows        : {info['fit_rows']:,} (BENIGN {fit['BENIGN']:,}, ATTACK {fit['ATTACK']:,})",
        f"Validation rows      : {info['validation_rows']:,} (taken from the training part)",
        f"Test rows            : {info['test_rows']:,} (BENIGN {test['BENIGN']:,}, ATTACK {test['ATTACK']:,})",
        f"Architecture         : {arch['input_dim']} -> {' -> '.join(str(w) for w in arch['hidden_dims'])} -> 1 "
        f"(dropout {arch['dropout']}, {result['num_parameters']:,} parameters)",
        f"Training settings    : {training['config']}",
        f"pos_weight           : {training['pos_weight']}",
        f"Device / time        : {training['device']} / {training['training_seconds']} s",
        "", "Training loss per epoch (BCEWithLogitsLoss)", "-" * 70,
    ]
    for i, epoch in enumerate(history["epoch"]):
        validation = f"   validation {history['val_loss'][i]:.5f}" if history["val_loss"] else ""
        lines.append(f"  epoch {epoch:>3}: train {history['train_loss'][i]:.5f}{validation}")

    if result["metrics"] is not None:
        lines += ["", "TEST-SET RESULTS (real predictions on unseen test data)", "-" * 70,
                  format_mlp_evaluation(result["metrics"])]
    lines += ["", "Saved files", "-" * 70,
              f"  Model (state_dict) : {result['model_path']}",
              f"  Metadata           : {result['metadata_path']}",
              f"  Preprocessor       : {result['preprocessor_path']}",
              f"  Training history   : {result['history_path']}"]
    if result["metrics_path"]:
        lines.append(f"  Metrics            : {result['metrics_path']}")
    for name, path in result["plot_paths"].items():
        lines.append(f"  Plot ({name}): {path}")
    if result["replaced_model_dataset"]:
        lines.append(f"  NOTE: replaced an existing '{result['model_name']}' model trained on "
                     f"'{result['replaced_model_dataset']}'. Use --model-name to keep both.")
    lines.extend(f"  WARNING: {warning}" for warning in result["warnings"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def _parse_hidden_dims(text: str) -> tuple:
    """Parse '128,64,32' into (128, 64, 32) for argparse."""
    try:
        dims = tuple(int(part) for part in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("hidden dims must look like 128,64,32") from exc
    if not dims or any(d < 1 for d in dims):
        raise argparse.ArgumentTypeError("every hidden dimension must be >= 1")
    return dims


def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success, 1 on error."""
    logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
                        format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        prog="python -m machine_learning.train_mlp",
        description="Train and evaluate the FedShield PyTorch MLP (standalone).",
    )
    parser.add_argument("--dataset", required=True,
                        help="'synthetic', 'cicids2017' or the path of a prepared CSV file")
    parser.add_argument("--model-name", default=DEFAULT_MLP_MODEL_NAME,
                        help=f"must start with 'mlp' (default {DEFAULT_MLP_MODEL_NAME})")
    parser.add_argument("--epochs", type=int, default=None, help=f"epochs (default {DEFAULT_EPOCHS})")
    parser.add_argument("--batch-size", type=int, default=None, help="batch size (default from settings)")
    parser.add_argument("--learning-rate", type=float, default=None, help="Adam learning rate (default from settings)")
    parser.add_argument("--weight-decay", type=float, default=None, help="Adam weight decay (default 0)")
    parser.add_argument("--hidden-dims", type=_parse_hidden_dims, default=None,
                        help="hidden layer widths, e.g. 128,64,32 (default from settings)")
    parser.add_argument("--dropout", type=float, default=None, help="dropout in [0, 1) (default from settings)")
    parser.add_argument("--seed", type=int, default=None, help=f"random seed (default {RANDOM_SEED})")
    parser.add_argument("--test-size", type=float, default=None, help="test fraction (default from settings)")
    parser.add_argument("--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION,
                        help="share of TRAINING rows used for monitoring (0 = off, default 0.1)")
    parser.add_argument("--no-pos-weight", action="store_true", help="do not weight classes in the loss")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="evaluation threshold (default 0.5)")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    parser.add_argument("--no-evaluate", action="store_true", help="skip the test-set evaluation")
    parser.add_argument("--no-plots", action="store_true", help="do not save PNG plots")
    args = parser.parse_args(argv)

    overrides = {
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "use_pos_weight": False if args.no_pos_weight else None,
    }
    try:
        result = run_mlp_training(
            args.dataset, args.model_name, overrides, args.hidden_dims, args.dropout,
            args.test_size, args.seed, args.validation_fraction,
            prefer_cuda=not args.cpu, evaluate=not args.no_evaluate,
            threshold=args.threshold, save_plots=not args.no_plots,
        )
    except (FileNotFoundError, ValueError, OSError, MemoryError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print()
    print(format_training_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())