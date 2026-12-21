"""
FedShield - machine_learning/evaluate_mlp.py

Evaluation of a trained MLP (binary: 0 = BENIGN, 1 = ATTACK).

* P(ATTACK) = sigmoid(logit); label = 1 when P(ATTACK) >= threshold (default 0.5).
* All metrics come from scikit-learn through evaluate_model.evaluate_binary_classifier()
  (the same function used for the Random Forest, so results are comparable).
  Nothing is hard-coded.
* Inference time is measured on this computer: mean milliseconds per record for
  one large batch, and for single-record calls. It includes the NumPy -> tensor
  conversion and the sigmoid.
* A metric that cannot be computed (for example ROC-AUC with one class) is None,
  with an explanation in metrics["notes"].
* "loss" is the unweighted log loss of P(ATTACK). It is not the weighted
  training loss when pos_weight was used.

Run from the FedShield folder:
    python -m machine_learning.evaluate_mlp --model-name mlp_synthetic
    python -m machine_learning.evaluate_mlp --model-name mlp_baseline --threshold 0.6

The test split is rebuilt from the dataset, seed and test size stored with the
model, and its fingerprint is checked, so only the held-out test rows are used.
Running with another --threshold overwrites <name>_metrics.json (the threshold is stored inside).
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from matplotlib.figure import Figure

from backend.preprocessing import load_preprocessor, transform_dataset
from config import constants as C
from config.settings import LOG_LEVEL, RANDOM_SEED, REPORT_DIR, ensure_directories
from machine_learning.evaluate_model import (
    create_confusion_matrix_figure,
    evaluate_binary_classifier,
    format_metrics_report,
    get_metric_summary,
    save_figure,
    save_metrics_json,
)
from machine_learning.mlp_model import MLPClassifier, predict_probabilities
from machine_learning.mlp_utils import (
    DEFAULT_MLP_MODEL_NAME,
    MLPUtilsError,
    get_device,
    get_history_path,
    get_metrics_path,
    get_mlp_model_path,
    get_preprocessor_paths,
    load_mlp_model,
)
from machine_learning.train_model import load_and_split_dataset, resolve_dataset_path

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.5
DEFAULT_BATCH_SIZE = 4096
SINGLE_RECORD_SAMPLES = 200
WARMUP_RECORDS = 256


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
def _check_threshold(threshold) -> float:
    """Return the threshold as a float, or raise an error if it is not strictly between 0 and 1."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)):
        raise ValueError(f"threshold must be a number between 0 and 1 (got {threshold!r}).")
    if not 0.0 < float(threshold) < 1.0:
        raise ValueError(f"threshold must be strictly between 0 and 1 (got {threshold}).")
    return float(threshold)


def _time_single_records(model: MLPClassifier, X: np.ndarray, samples: int, seed: int) -> dict:
    """Time `samples` predictions of ONE record each. Returns mean milliseconds per record."""
    count = min(int(samples), len(X))
    chosen = np.random.default_rng(seed).choice(len(X), size=count, replace=False)
    start = perf_counter()
    for index in chosen:
        predict_probabilities(model, X[index:index + 1])
    seconds = perf_counter() - start
    return {"single_record_samples": int(count), "single_ms_per_record": 1000.0 * seconds / count}


def evaluate_mlp(
    model: MLPClassifier,
    X: np.ndarray,
    y,
    threshold: float = DEFAULT_THRESHOLD,
    device=None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    single_record_samples: int = SINGLE_RECORD_SAMPLES,
) -> dict:
    """Evaluate an MLP on PREPROCESSED data (X) with true labels y (0/1).

    Returns the dictionary of evaluate_binary_classifier() plus:
      "threshold"  : the threshold used
      "inference"  : {"device", "batch_records", "batch_ms_per_record",
                      "single_record_samples", "single_ms_per_record"}
    """
    if not isinstance(model, MLPClassifier):
        raise ValueError(f"model must be an MLPClassifier (got {type(model).__name__}).")
    threshold = _check_threshold(threshold)

    X_array = np.asarray(X)
    if X_array.ndim != 2 or len(X_array) == 0:
        raise ValueError(f"X must be a non-empty 2-D array (got shape {X_array.shape}).")
    y_array = np.asarray(y)
    if y_array.ndim != 1 or len(y_array) != len(X_array):
        raise ValueError(f"y must be 1-D with {len(X_array)} values (got shape {y_array.shape}).")
    X_array = np.ascontiguousarray(X_array, dtype=np.float32)

    target = torch.device("cpu") if device is None else torch.device(device)
    original_device = next(model.parameters()).device
    model.to(target)
    model.eval()
    try:
        predict_probabilities(model, X_array[:WARMUP_RECORDS], batch_size=batch_size)   # warm-up, not timed
        start = perf_counter()
        probability = predict_probabilities(model, X_array, batch_size=batch_size)
        batch_seconds = perf_counter() - start
        single = _time_single_records(model, X_array, single_record_samples, RANDOM_SEED)
    finally:
        model.to(original_device)

    y_pred = (probability >= threshold).astype(np.int64)
    metrics = evaluate_binary_classifier(y_array, y_pred, probability)
    metrics["threshold"] = threshold
    metrics["inference"] = {
        "device": str(target),
        "batch_records": int(len(X_array)),
        "batch_ms_per_record": 1000.0 * batch_seconds / len(X_array),
        **single,
    }
    return metrics


def format_mlp_evaluation(metrics: dict) -> str:
    """Return the evaluation as readable console text."""
    inference = metrics["inference"]
    lines = [
        f"Decision threshold    : {metrics['threshold']}  (ATTACK when P(ATTACK) >= threshold)",
        format_metrics_report(metrics),
        "",
        f"Inference time ({inference['device']}), measured here",
        f"  batch of {inference['batch_records']:,} records : {inference['batch_ms_per_record']:.5f} ms per record",
        f"  single-record calls ({inference['single_record_samples']}) : "
        f"{inference['single_ms_per_record']:.4f} ms per record",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures and saving
# ---------------------------------------------------------------------------
def create_training_curve_figure(history: dict, title: str = "MLP training loss") -> Figure:
    """Return a loss-per-epoch figure from a history dict with 'epoch', 'train_loss', optional 'val_loss'."""
    if not history or not history.get("train_loss"):
        raise ValueError("The history does not contain any training loss values.")
    figure = Figure(figsize=(7.0, 4.2))
    axis = figure.subplots()
    axis.plot(history["epoch"], history["train_loss"], marker="o", label="training loss")
    if history.get("val_loss"):
        axis.plot(history["epoch"], history["val_loss"], marker="s", label="validation loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("BCEWithLogits loss")
    axis.set_title(title)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def save_mlp_evaluation(
    metrics: dict,
    model_name: str,
    dataset_info: dict,
    history: dict = None,
    training_config: dict = None,
    save_plots: bool = True,
    output_dir=REPORT_DIR,
) -> dict:
    """Save <name>_metrics.json (next to the model) and the plots in output_dir.

    Returns {"metrics_path": Path, "plot_paths": {...}, "warnings": [...]}.
    """
    model_path = get_mlp_model_path(model_name)
    payload = {
        "model_name": model_name,
        "model_type": C.MODEL_MLP,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "threshold": metrics["threshold"],
        "dataset": dataset_info,
        "training_config": training_config or {},
        "summary": get_metric_summary(metrics),
        "metrics": metrics,
    }
    metrics_path = save_metrics_json(payload, get_metrics_path(model_path))

    plot_paths, warnings = {}, []
    if save_plots:
        output_dir = Path(output_dir)
        try:
            figure = create_confusion_matrix_figure(
                metrics["confusion_matrix"], metrics.get("class_names"), f"Confusion matrix - {model_name}"
            )
            plot_paths["confusion_matrix"] = save_figure(figure, output_dir / f"{model_name}_confusion_matrix.png")
            if history and history.get("train_loss"):
                curve = create_training_curve_figure(history, f"Training loss - {model_name}")
                plot_paths["training_loss"] = save_figure(curve, output_dir / f"{model_name}_training_loss.png")
        except (OSError, ValueError) as exc:
            warnings.append(f"Plots could not be saved: {exc}")
    return {"metrics_path": metrics_path, "plot_paths": plot_paths, "warnings": warnings}


# ---------------------------------------------------------------------------
# Evaluate a saved model
# ---------------------------------------------------------------------------
def _load_history(model_path: Path):
    """Return the saved training history dict, or None if there is none."""
    path = get_history_path(model_path)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file).get("history")
    except (OSError, json.JSONDecodeError):
        return None


def evaluate_saved_mlp(
    model_name: str = DEFAULT_MLP_MODEL_NAME,
    threshold: float = DEFAULT_THRESHOLD,
    dataset=None,
    prefer_cuda: bool = True,
    save_plots: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    """Evaluate a saved MLP on its own held-out test split. Nothing is trained."""
    ensure_directories()
    model_path = get_mlp_model_path(model_name)
    model, metadata = load_mlp_model(model_path, device="cpu")
    device = get_device(prefer_cuda)

    info = metadata.get("dataset_info") or {}
    missing = [k for k in ("dataset_name", "dataset_path", "test_size", "random_seed", "test_fingerprint")
               if k not in info]
    if missing:
        raise MLPUtilsError(
            f"The model metadata has no dataset information ({missing}). Train it again with train_mlp.py."
        )
    path = resolve_dataset_path(dataset if dataset else info["dataset_path"])
    if dataset and path.name != info["dataset_name"]:
        raise MLPUtilsError(
            f"This model was trained on '{info['dataset_name']}', not '{path.name}'. "
            "Another file would not reproduce its held-out test set."
        )

    split = load_and_split_dataset(path, info["test_size"], info["random_seed"],
                                   feature_names=metadata["feature_names"])
    if split["test_fingerprint"] != info["test_fingerprint"]:
        raise MLPUtilsError(
            f"'{path.name}' no longer produces the same test set as at training time "
            "(the file was probably changed). Train the model again."
        )

    scaler_path, _ = get_preprocessor_paths(model_path)
    preprocessor = load_preprocessor(scaler_path)
    if list(preprocessor["feature_names"]) != list(metadata["feature_names"]):
        raise MLPUtilsError("The saved preprocessor and the model use different feature names or order.")

    X_test, _ = transform_dataset(split["X_test"], preprocessor)       # fitted on training rows only
    metrics = evaluate_mlp(model, X_test, split["y_test"], threshold, device, batch_size)

    saved = save_mlp_evaluation(
        metrics, model_name, info, _load_history(model_path),
        metadata.get("training_config"), save_plots,
    )
    return {"model_name": model_name, "metrics": metrics, "dataset": info, **saved}


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success, 1 on error."""
    logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
                        format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        prog="python -m machine_learning.evaluate_mlp",
        description="Evaluate a saved FedShield MLP on its held-out test split.",
    )
    parser.add_argument("--model-name", default=DEFAULT_MLP_MODEL_NAME, help="MLP name (starts with 'mlp')")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="decision threshold (default 0.5)")
    parser.add_argument("--dataset", default=None, help="optional: must be the dataset the model was trained on")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="inference batch size")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    parser.add_argument("--no-plots", action="store_true", help="do not save PNG plots")
    args = parser.parse_args(argv)

    try:
        result = evaluate_saved_mlp(args.model_name, args.threshold, args.dataset,
                                    prefer_cuda=not args.cpu, save_plots=not args.no_plots,
                                    batch_size=args.batch_size)
    except (FileNotFoundError, ValueError, OSError, MemoryError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    info = result["dataset"]
    print("=" * 70)
    print(f"MLP EVALUATION - model '{result['model_name']}'")
    print("=" * 70)
    if str(info.get("source")) == C.DATASET_SOURCE_SYNTHETIC:
        print("NOTE: SYNTHETIC data. These numbers only prove the software works.\n")
    print(f"Dataset: {info['dataset_name']} | held-out test rows: {info.get('test_rows', 'n/a')}")
    print(f"Test-set results (computed from real predictions on unseen test data)\n{'-' * 70}")
    print(format_mlp_evaluation(result["metrics"]))
    print(f"\nSaved: {result['metrics_path']}")
    for name, path in result["plot_paths"].items():
        print(f"Saved plot ({name}): {path}")
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())