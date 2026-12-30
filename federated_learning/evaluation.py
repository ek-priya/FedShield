"""
FedShield - federated_learning/evaluation.py

Final evaluation of the saved FEDERATED GLOBAL MLP.

Why this module exists
----------------------
During training the server already evaluates the in-memory global model after every round
(Phase 5, strategy.py). This module evaluates the model that was SAVED TO DISK, exactly as a
dashboard or a detection service will load it later. That proves the saved file works.

Nothing is re-implemented:
  * load_global_model()          -> Phase 5 model_utils (state_dict + metadata, no pickled objects)
  * evaluate_mlp()               -> Phase 4 evaluate_mlp (sigmoid on logits, threshold, sklearn metrics,
                                    inference timing)
  * confusion-matrix figure/JSON -> Phase 3 evaluate_model

WHICH DATA IS USED FOR EVALUATION
---------------------------------
data/processed/global_test.csv: a stratified HELD-OUT test split, created in Phase 2 BEFORE any data was
distributed to the organizations. Client training rows come from the other (training) split, so
this file is separate from all local training data. The shared preprocessor was fitted on the
training split only. The file is central by design (the server needs evaluation data); it is used for
evaluation only and never for training. In this simulation it comes from the same source dataset as
the clients' data, so results describe performance on that dataset, not on other networks.

Optional (include_client_tests=True): the global model is also evaluated on each client's own
test.csv (another held-out partition of the same test split). In a real deployment each organization
would run this locally and report only metrics; here the coordinator process does it as a simulation.

Command line:
    python -m federated_learning.evaluation
    python -m federated_learning.evaluation --model-path models\\global\\global_mlp.pt --threshold 0.5
"""

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from backend.dataset_manager import get_client_arrays, get_dataset_info, get_global_test_dataset
from backend.preprocessing import DatasetValidationError, get_feature_names, load_preprocessor, transform_dataset
from config import constants as C
from config.settings import GLOBAL_MLP_PATH, GLOBAL_TEST_PATH, LOG_LEVEL, PROJECT_ROOT, REPORT_DIR
from federated_learning.model_utils import (
    FederatedModelError,
    check_model_compatibility,
    compact_metrics,
    compute_model_signature,
    evaluate_model_on_arrays,
    load_global_model,
)
from machine_learning.evaluate_mlp import DEFAULT_THRESHOLD, evaluate_mlp, format_mlp_evaluation
from machine_learning.evaluate_model import (
    create_confusion_matrix_figure,
    get_metric_summary,
    save_figure,
    save_metrics_json,
)

logger = logging.getLogger(__name__)

DEFAULT_EVALUATION_DIR = REPORT_DIR / "federated"
DEFAULT_PREFIX = "global_mlp"
HISTORY_TOLERANCE = 1e-6
VERIFY_TOLERANCE = 1e-6


class GlobalEvaluationError(ValueError):
    """Raised when the final evaluation cannot be performed safely."""


def _relative(path) -> str:
    """Return a path relative to the project root (forward slashes) when possible."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return str(path)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _server_points(history: dict) -> list:
    """Return [(round, server_evaluation_dict)] including round 0 (the untrained model)."""
    points = []
    initial = history.get("initial_server_evaluation")
    if initial:
        points.append((0, initial))
    for entry in history.get("rounds", []):
        if entry.get("server_evaluation"):
            points.append((int(entry["round"]), entry["server_evaluation"]))
    return points


def create_round_metrics_figure(history: dict, title: str = "Global model per federated round") -> Figure:
    """Line chart of accuracy / precision / recall / F1 of the global model after every round."""
    points = _server_points(history or {})
    if not points:
        raise GlobalEvaluationError("The history contains no server-side evaluation results.")
    rounds = [r for r, _ in points]
    figure = Figure(figsize=(7.5, 4.5))
    axis = figure.subplots()
    for key, label in (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")):
        values = [np.nan if m.get(key) is None else float(m[key]) for _, m in points]
        axis.plot(rounds, values, marker="o", label=label)
    axis.set_xlabel("Federated round (0 = untrained initial model)")
    axis.set_ylabel("Score on the held-out global test set")
    axis.set_ylim(0.0, 1.05)
    axis.set_xticks(rounds)
    axis.set_title(title)
    axis.grid(alpha=0.3)
    axis.legend(loc="lower right")
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _compare_with_history(metrics: dict, history, threshold: float):
    """Compare this evaluation with the server's evaluation of the LAST round (same model, same data)."""
    if not history:
        return None
    evaluated = [r for r in history.get("rounds", []) if r.get("server_evaluation")]
    if not evaluated:
        return None
    run_threshold = float((history.get("run_config") or {}).get("threshold", 0.5))
    if abs(run_threshold - float(threshold)) > 1e-12:
        return {"compared": False,
                "reason": f"training used threshold {run_threshold}, this evaluation uses {threshold}"}
    recorded = evaluated[-1]["server_evaluation"]
    differences = {}
    for key in ("accuracy", "precision", "recall", "f1"):
        if metrics.get(key) is not None and recorded.get(key) is not None:
            differences[key] = abs(float(metrics[key]) - float(recorded[key]))
    same_matrix = all(metrics.get(k) == recorded.get(k) for k in
                      ("true_negatives", "false_positives", "false_negatives", "true_positives"))
    largest = max(differences.values()) if differences else None
    return {"compared": True, "round": int(evaluated[-1]["round"]), "max_abs_difference": largest,
            "confusion_matrix_equal": bool(same_matrix),
            "matches": bool(same_matrix and (largest is None or largest <= HISTORY_TOLERANCE))}


def _evaluate_client_test_sets(model, preprocessor, threshold: float) -> dict:
    """Metrics of the global model on each client's own test.csv (simulation convenience, see docstring)."""
    rows = {}
    for client_id in C.CLIENT_IDS:
        X, y = get_client_arrays(client_id, preprocessor, "test")
        rows[client_id] = {"display_name": C.CLIENT_DISPLAY_NAMES[client_id],
                           **compact_metrics(evaluate_model_on_arrays(model, X, y, threshold))}
    return rows


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------
def evaluate_final_global_model(
    model_path=None,
    threshold: float = DEFAULT_THRESHOLD,
    output_dir=None,
    prefix: str = DEFAULT_PREFIX,
    history: dict = None,
    include_client_tests: bool = False,
    save_outputs: bool = True,
    save_plots: bool = True,
) -> dict:
    """Load the saved global MLP and evaluate it on the held-out global test set.

    model_path : .pt file (default models/global/global_mlp.pt)
    history    : optional Phase 5 history document; adds a consistency check and the per-round plot
    save_outputs=False : compute only (used by verification)

    Returns a JSON-serializable dictionary:
      status, evaluated_at, model_path, model_signature, threshold, metrics (full Phase 3/4 metric dict,
      incl. confusion matrix, classification report, ROC-AUC, FPR, FNR, inference time), summary
      (accuracy/precision/recall/f1/loss), dataset (description of the evaluation set),
      consistency_with_training_history, client_test_metrics, files, warnings.
    """
    path = Path(model_path) if model_path else GLOBAL_MLP_PATH
    model, metadata = load_global_model(path)                 # raises FileNotFoundError / FederatedModelError
    preprocessor = load_preprocessor()
    features = get_feature_names(preprocessor)
    check_model_compatibility(model, features, metadata)      # input size, feature names AND order

    signature = compute_model_signature(model, features)
    saved_signature = (metadata.get("extra") or {}).get("model_signature")
    if saved_signature and saved_signature != signature:
        raise GlobalEvaluationError(
            "The saved model signature does not match its architecture/feature list. "
            "The model file and its metadata are inconsistent."
        )

    frame = get_global_test_dataset()
    label_column = preprocessor["label_column"]
    columns = [c for c in frame.columns if c != label_column]
    if columns != features:
        raise GlobalEvaluationError(
            "The global test set's feature columns differ (names or order) from the model's features. "
            "The model was probably trained on a different dataset than the one currently prepared. "
            "Rebuild the datasets for the model's dataset or train again."
        )
    X, y = transform_dataset(frame, preprocessor)             # fitted preprocessor, nothing is re-fitted
    if y is None or X.shape[1] != model.input_dim:
        raise GlobalEvaluationError("The evaluation data does not match the model input dimension or has no labels.")
    del frame

    metrics = evaluate_mlp(model, X, y, threshold)            # sigmoid + threshold + sklearn metrics
    counts = np.bincount(y, minlength=2)
    info = get_dataset_info()
    description = {
        "evaluation_set": _relative(GLOBAL_TEST_PATH),
        "kind": ("held-out global test split created in Phase 2 before data was distributed; never used for "
                 "local training or for fitting the preprocessor"),
        "rows": int(len(y)),
        "class_counts": {"BENIGN": int(counts[0]), "ATTACK": int(counts[1])},
        "num_features": len(features),
        "source_name": info.get("source_name") if info.get("prepared") else None,
        "partition_strategy": info.get("strategy") if info.get("prepared") else None,
        "client_training_data_used": False,
    }

    warnings = []
    consistency = _compare_with_history(metrics, history, threshold)
    if consistency and consistency.get("compared") and not consistency["matches"]:
        warnings.append("The final evaluation differs from the server's last recorded evaluation "
                        f"(max difference {consistency['max_abs_difference']}). Investigate before trusting the results.")

    client_rows = None
    if include_client_tests:
        client_rows = _evaluate_client_test_sets(model, preprocessor, float(threshold))

    result = {
        "status": "completed",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_path": _relative(path),
        "model_signature": signature,
        "threshold": float(threshold),
        "metrics": metrics,
        "summary": get_metric_summary(metrics),
        "dataset": description,
        "consistency_with_training_history": consistency,
        "client_test_metrics": client_rows,
        "files": {},
        "warnings": warnings,
    }

    if save_outputs:
        out = Path(output_dir) if output_dir else DEFAULT_EVALUATION_DIR
        files = {}
        if save_plots:
            try:
                figure = create_confusion_matrix_figure(metrics["confusion_matrix"], metrics.get("class_names"),
                                                        "Confusion matrix - federated global model")
                files["confusion_matrix"] = _relative(save_figure(figure, out / f"{prefix}_confusion_matrix.png"))
                if history and _server_points(history):
                    rounds_figure = create_round_metrics_figure(history)
                    files["training_rounds"] = _relative(save_figure(rounds_figure, out / f"{prefix}_training_rounds.png"))
            except (OSError, ValueError) as exc:
                warnings.append(f"Plots could not be saved: {exc}")
        json_path = out / f"{prefix}_evaluation.json"
        files["json"] = _relative(json_path)
        result["files"] = files
        save_metrics_json(result, json_path)
    return result


def verify_saved_evaluation(model_path, recorded_metrics: dict, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Re-evaluate the saved model and compare with previously RECORDED metrics. Returns {'ok', 'checks'}."""
    fresh = evaluate_final_global_model(model_path, threshold, save_outputs=False)["metrics"]
    checks = []

    def add(name, passed, detail=""):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    add("confusion matrix identical", fresh["confusion_matrix"] == recorded_metrics.get("confusion_matrix"),
        f"now {fresh['confusion_matrix']} / recorded {recorded_metrics.get('confusion_matrix')}")
    add("number of evaluated records identical", fresh["num_samples"] == recorded_metrics.get("num_samples"))
    for key in ("accuracy", "precision", "recall", "f1", "false_positive_rate", "false_negative_rate", "roc_auc"):
        now, before = fresh.get(key), recorded_metrics.get(key)
        same = (now is None and before is None) or (
            now is not None and before is not None and abs(float(now) - float(before)) <= VERIFY_TOLERANCE)
        add(f"{key} reproduced", same, f"now {now} / recorded {before}")
    return {"ok": all(c["passed"] for c in checks), "checks": checks}


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success, 1 on error."""
    logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO), format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m federated_learning.evaluation",
                                     description="Evaluate the saved federated global MLP on the held-out test set.")
    parser.add_argument("--model-path", default=None, help="model file (default models/global/global_mlp.pt)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="decision threshold (default 0.5)")
    parser.add_argument("--output-dir", default=None, help="default reports/federated (files are overwritten)")
    parser.add_argument("--client-tests", action="store_true", help="also evaluate on each client's own test.csv")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = evaluate_final_global_model(args.model_path, args.threshold, args.output_dir,
                                             include_client_tests=args.client_tests, save_plots=not args.no_plots)
    except (FileNotFoundError, ValueError, OSError, MemoryError) as exc:
        print(f"ERROR: {exc}")
        return 1

    info = result["dataset"]
    print("=" * 70)
    print(f"FEDERATED GLOBAL MODEL EVALUATION - {result['model_path']}")
    print("=" * 70)
    print(f"Evaluation set: {info['evaluation_set']} ({info['rows']:,} rows, source '{info['source_name']}')")
    print(f"Nature: {info['kind']}\n")
    print(format_mlp_evaluation(result["metrics"]))
    if result["client_test_metrics"]:
        print("\nPer-client test partitions (simulation: evaluated by the coordinator)")
        for row in result["client_test_metrics"].values():
            print(f"  {row['display_name']:<16} n={row['num_samples']:>7,}  accuracy {row['accuracy']:.4f}  "
                  f"F1 {'n/a' if row['f1'] is None else format(row['f1'], '.4f')}")
    print("\nSaved files:", result["files"])
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())