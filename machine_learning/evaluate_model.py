"""
FedShield - machine_learning/evaluate_model.py

Model evaluation for BINARY classification (0 = BENIGN, 1 = ATTACK).

This module works with ANY model: it only needs true labels, predicted
labels and (optionally) the predicted ATTACK probability. The future MLP and
federated global model will use the same function, so results are comparable.

Every number is computed by scikit-learn from the arrays you pass in. A metric
that cannot be computed (for example precision when the model never predicts
ATTACK) is returned as None with an explanation in the "notes" list.

Plots use matplotlib's Figure class directly (no pyplot), so they are safe to
create inside Streamlit or a background thread.

This module imports only `config`.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import constants as C
from config.settings import REPORT_DIR

CLASS_NAMES = [name.upper() for name in C.BINARY_LABELS]   # ["BENIGN", "ATTACK"]

# Probabilities are clipped to this range before computing log loss, so that
# a single 0.0 / 1.0 vote share does not produce an infinite value.
PROBABILITY_CLIP = 1e-7


class EvaluationError(ValueError):
    """Raised when evaluation inputs are invalid."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_builtin(value):
    """Convert numpy values to plain Python types (NaN/inf become None) for JSON/Streamlit."""
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return _to_builtin(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _as_label_array(values, name: str) -> np.ndarray:
    """Return values as an int64 array containing only 0 and 1."""
    array = np.asarray(values)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array.ravel()
    if array.ndim != 1:
        raise EvaluationError(f"{name} must be one-dimensional (got shape {array.shape}).")
    if array.dtype.kind not in "iufb":
        raise EvaluationError(f"{name} must contain 0/1 numbers (got dtype {array.dtype}).")
    if not np.isin(array, [0, 1]).all():
        raise EvaluationError(f"{name} may only contain the values 0 (BENIGN) and 1 (ATTACK).")
    return array.astype(np.int64)


def _as_attack_probability(values, expected_length: int):
    """Return the 1-D ATTACK probability array in [0, 1] (or None if values is None)."""
    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 2 and array.shape[1] == 2:
        array = array[:, 1]                      # column 1 = ATTACK
    elif array.ndim == 2 and array.shape[1] == 1:
        array = array.ravel()
    if array.ndim != 1:
        raise EvaluationError(f"y_proba must be 1-D (ATTACK probability) or (n, 2); got {array.shape}.")
    if len(array) != expected_length:
        raise EvaluationError(f"y_proba has {len(array)} values but y_true has {expected_length}.")
    if not np.isfinite(array).all():
        raise EvaluationError("y_proba contains NaN or infinite values.")
    if array.min() < -1e-6 or array.max() > 1 + 1e-6:
        raise EvaluationError("y_proba values must lie between 0 and 1.")
    return np.clip(array, 0.0, 1.0)


def _safe_divide(numerator: float, denominator: float):
    """Return numerator / denominator, or None when the denominator is zero."""
    return None if denominator == 0 else float(numerator) / float(denominator)


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------
def evaluate_binary_classifier(y_true, y_pred, y_proba=None, class_names: list = None) -> dict:
    """Compute all evaluation metrics from real predictions. Returns a JSON-friendly dict.

    y_true  : true labels (0 / 1)
    y_pred  : predicted labels (0 / 1)
    y_proba : optional predicted ATTACK probability (1-D) or (n, 2) probabilities

    Keys of the result (values may be None when not computable, see "notes"):
      accuracy, precision, recall, f1, loss      <- keys required by PROJECT_SPEC.md
      balanced_accuracy, roc_auc, false_positive_rate, false_negative_rate,
      confusion_matrix [[TN, FP], [FN, TP]], true_negatives, false_positives,
      false_negatives, true_positives, classification_report (dict),
      classification_report_text, class_counts, class_names, num_samples, notes.
    Precision, recall and F1 refer to the ATTACK class (label 1).
    "loss" is the log loss (cross-entropy) of the ATTACK probability.
    """
    names = list(class_names) if class_names else list(CLASS_NAMES)
    if len(names) != 2:
        raise EvaluationError("class_names must contain exactly two names.")

    y_true = _as_label_array(y_true, "y_true")
    y_pred = _as_label_array(y_pred, "y_pred")
    if len(y_true) == 0:
        raise EvaluationError("Cannot evaluate an empty dataset.")
    if len(y_true) != len(y_pred):
        raise EvaluationError(f"y_true has {len(y_true)} values but y_pred has {len(y_pred)}.")
    probability = _as_attack_probability(y_proba, len(y_true))

    notes = []
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])   # always 2 x 2
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())
    both_true_classes = (tn + fp) > 0 and (fn + tp) > 0

    accuracy = float(accuracy_score(y_true, y_pred))

    if tp + fp > 0:
        precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    else:
        precision = None
        notes.append("Precision is undefined: the model predicted no ATTACK records.")

    if tp + fn > 0:
        recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    else:
        recall = None
        notes.append("Recall is undefined: the data contains no ATTACK records.")

    if 2 * tp + fp + fn > 0:
        f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    else:
        f1 = None
        notes.append("F1-score is undefined: there are no ATTACK records and none were predicted.")

    false_positive_rate = _safe_divide(fp, fp + tn)
    false_negative_rate = _safe_divide(fn, fn + tp)
    if false_positive_rate is None:
        notes.append("False positive rate is undefined: the data contains no BENIGN records.")
    if false_negative_rate is None:
        notes.append("False negative rate is undefined: the data contains no ATTACK records.")

    balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred)) if both_true_classes else None
    if balanced_accuracy is None:
        notes.append("Balanced accuracy needs both classes in the true labels.")

    roc_auc = None
    loss = None
    if probability is None:
        notes.append("ROC-AUC and log loss were skipped: no predicted probabilities were provided.")
    else:
        if both_true_classes:
            roc_auc = float(roc_auc_score(y_true, probability))
        else:
            notes.append("ROC-AUC needs both classes in the true labels.")
        clipped = np.clip(probability, PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)
        loss = float(log_loss(y_true, clipped, labels=[0, 1]))

    report_kwargs = dict(labels=[0, 1], target_names=names, zero_division=0)
    report_dict = classification_report(y_true, y_pred, output_dict=True, **report_kwargs)
    report_text = classification_report(y_true, y_pred, output_dict=False, digits=4, **report_kwargs)

    result = {
        "task": C.TASK_BINARY,
        "num_samples": int(len(y_true)),
        "class_names": names,
        "class_counts": {names[0]: tn + fp, names[1]: fn + tp},
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "loss": loss,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_auc,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "confusion_matrix": matrix.tolist(),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "notes": notes,
    }
    return _to_builtin(result)


def evaluate_random_forest_model(bundle: dict, X_test: pd.DataFrame, y_test) -> dict:
    """Predict with a Random Forest bundle on (X_test, y_test) and evaluate the predictions."""
    # Imported here so this module stays usable for any model without the RF code.
    from machine_learning.random_forest import predict_random_forest

    y_pred, attack_probability = predict_random_forest(bundle, X_test)
    return evaluate_binary_classifier(y_test, y_pred, attack_probability)


def get_metric_summary(metrics: dict) -> dict:
    """Return only the standard keys (accuracy, precision, recall, f1, loss) for model comparison."""
    return {key: metrics.get(key) for key in C.METRIC_KEYS}


# ---------------------------------------------------------------------------
# Text report and JSON
# ---------------------------------------------------------------------------
def _format_value(value, as_percent: bool = False) -> str:
    """Format a metric value for the console ('n/a' for None)."""
    if value is None:
        return "n/a"
    return f"{100.0 * value:.2f}%" if as_percent else f"{value:.4f}"


def format_metrics_report(metrics: dict) -> str:
    """Return the metrics as readable text for the console."""
    names = metrics["class_names"]
    lines = [
        f"Test records          : {metrics['num_samples']:,} "
        f"({names[0]}: {metrics['class_counts'][names[0]]:,}, {names[1]}: {metrics['class_counts'][names[1]]:,})",
        f"Accuracy              : {_format_value(metrics['accuracy'], True)}",
        f"Balanced accuracy     : {_format_value(metrics['balanced_accuracy'], True)}",
        f"Precision ({names[1]})    : {_format_value(metrics['precision'], True)}",
        f"Recall ({names[1]})       : {_format_value(metrics['recall'], True)}",
        f"F1-score ({names[1]})     : {_format_value(metrics['f1'], True)}",
        f"ROC-AUC               : {_format_value(metrics['roc_auc'])}",
        f"Log loss              : {_format_value(metrics['loss'])}",
        f"False positive rate   : {_format_value(metrics['false_positive_rate'], True)}",
        f"False negative rate   : {_format_value(metrics['false_negative_rate'], True)}",
        "",
        "Confusion matrix (rows = true label, columns = predicted label)",
        f"{'':<14}{'pred ' + names[0]:>16}{'pred ' + names[1]:>16}",
        f"{'true ' + names[0]:<14}{metrics['true_negatives']:>16,}{metrics['false_positives']:>16,}",
        f"{'true ' + names[1]:<14}{metrics['false_negatives']:>16,}{metrics['true_positives']:>16,}",
        "",
        "Classification report",
        metrics["classification_report_text"].rstrip(),
    ]
    if metrics["notes"]:
        lines.append("")
        lines.append("Notes")
        lines.extend(f"  - {note}" for note in metrics["notes"])
    return "\n".join(lines)


def save_metrics_json(payload: dict, path) -> Path:
    """Write a dictionary of results as JSON (numpy values are converted) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(_to_builtin(payload), file, indent=2, default=str)
    return path


def load_metrics_json(path) -> dict:
    """Read a metrics JSON file written by save_metrics_json()."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def create_confusion_matrix_figure(
    confusion: list, class_names: list = None, title: str = "Confusion matrix"
) -> Figure:
    """Return a matplotlib Figure of a 2 x 2 confusion matrix (counts and row percentages)."""
    names = list(class_names) if class_names else list(CLASS_NAMES)
    matrix = np.asarray(confusion, dtype=np.int64)
    if matrix.shape != (2, 2):
        raise EvaluationError(f"The confusion matrix must be 2 x 2 (got {matrix.shape}).")

    figure = Figure(figsize=(5.8, 5.0))
    axis = figure.subplots()
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    axis.set_xticks([0, 1])
    axis.set_xticklabels(names)
    axis.set_yticks([0, 1])
    axis.set_yticklabels(names)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(title)

    row_totals = matrix.sum(axis=1)
    threshold = matrix.max() / 2.0 if matrix.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            percent = 100.0 * matrix[i, j] / row_totals[i] if row_totals[i] > 0 else 0.0
            axis.text(
                j, i, f"{int(matrix[i, j]):,}\n({percent:.1f}% of row)",
                ha="center", va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )
    figure.tight_layout()
    return figure


def create_feature_importance_figure(
    importance: pd.DataFrame, top_n: int = 20, title: str = "Random Forest feature importance"
) -> Figure:
    """Return a horizontal bar chart of the `top_n` most important features."""
    if not isinstance(importance, pd.DataFrame) or not {"feature", "importance"} <= set(importance.columns):
        raise EvaluationError("importance must be a DataFrame with 'feature' and 'importance' columns.")
    if importance.empty:
        raise EvaluationError("The feature importance table is empty.")

    table = importance.sort_values("importance", ascending=False).head(top_n).iloc[::-1]
    figure = Figure(figsize=(8.0, max(3.5, 0.32 * len(table) + 1.5)))
    axis = figure.subplots()
    axis.barh(table["feature"], table["importance"], color="#2b6cb0")
    axis.set_xlabel("Importance (mean decrease in impurity, training data)")
    axis.set_title(title)
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    return figure


def save_figure(figure: Figure, path, dpi: int = 150) -> Path:
    """Save a figure as an image file (creating the folder) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def save_evaluation_plots(
    metrics: dict,
    importance: pd.DataFrame = None,
    output_dir=REPORT_DIR,
    prefix: str = "random_forest",
    top_n: int = 20,
) -> dict:
    """Save the confusion matrix (and feature importance) plots into output_dir.

    Returns {"confusion_matrix": Path, "feature_importance": Path}.
    The feature importance plot is skipped when `importance` is None.
    """
    output_dir = Path(output_dir)
    paths = {}

    matrix_figure = create_confusion_matrix_figure(
        metrics["confusion_matrix"], metrics.get("class_names"), f"Confusion matrix - {prefix}"
    )
    paths["confusion_matrix"] = save_figure(matrix_figure, output_dir / f"{prefix}_confusion_matrix.png")

    if importance is not None:
        importance_figure = create_feature_importance_figure(
            importance, top_n, f"Feature importance - {prefix}"
        )
        paths["feature_importance"] = save_figure(
            importance_figure, output_dir / f"{prefix}_feature_importance.png"
        )
    return paths