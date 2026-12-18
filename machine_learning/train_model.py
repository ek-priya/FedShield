"""
FedShield - machine_learning/train_model.py

Training workflow for the Random Forest baseline:

  load dataset -> validate -> clean -> stratified train/test split
  -> train on TRAIN only -> evaluate on TEST -> save model, metrics, plots

Run from the FedShield folder:
  python -m machine_learning.train_model --dataset synthetic --model-name rf_synthetic
  python -m machine_learning.train_model --dataset data/processed/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_prepared.csv
  python -m machine_learning.train_model --evaluate-only --model-name rf_synthetic

DATA-LEAKAGE RULES
------------------
* Cleaning (names, identifier columns, NaN/inf rows, duplicates) is done
  row by row BEFORE splitting. It learns nothing from the data, and removing
  duplicates first prevents identical rows from landing in both train and test.
* The split uses backend.dataset_manager.split_dataset(), the same function
  (and the same seed, test size and stratification) used by `dataset_manager build`.
* Only the TRAIN part is passed to train_random_forest(). The TEST part is used
  once, for evaluation.
* No hyperparameter search happens here. If you try several settings and keep
  the one with the best TEST score, the test set is no longer unseen; tune
  with a separate validation split instead.
* The test split is fingerprinted (hash of its rows). --evaluate-only
  rebuilds the split and refuses to run if the fingerprint changed (for
  example because the dataset file was edited).

Models are saved under models/baseline/<model-name>.joblib. Use different
--model-name values to keep several models; the default name is "random_forest".
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backend.dataset_manager import load_dataset, split_dataset
from backend.preprocessing import (
    clean_dataset_with_report,
    split_features_and_labels,
    validate_dataset,
)
from config import constants as C
from config.settings import (
    LOG_LEVEL,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORT_DIR,
    SYNTHETIC_DATASET_PATH,
    ensure_directories,
    get_preprocessing_config,
)
from machine_learning.evaluate_model import (
    evaluate_binary_classifier,
    format_metrics_report,
    get_metric_summary,
    save_evaluation_plots,
    save_metrics_json,
)
from machine_learning.random_forest import (
    CLASS_NAMES,
    DEFAULT_MODEL_NAME,
    RandomForestError,
    get_feature_importance,
    get_model_metadata_path,
    get_model_metrics_path,
    get_model_path,
    load_random_forest_model,
    predict_random_forest,
    save_random_forest_model,
    train_random_forest,
)

logger = logging.getLogger(__name__)

# Prepared CICIDS2017 file (Friday afternoon, DDoS). The folder comes from settings.py.
PREPARED_CICIDS2017_FILENAME = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_prepared.csv"
PREPARED_CICIDS2017_PATH = PROCESSED_DATA_DIR / PREPARED_CICIDS2017_FILENAME

# Short names accepted by --dataset
DATASET_SHORTCUTS = {
    "synthetic": SYNTHETIC_DATASET_PATH,
    "cicids2017": PREPARED_CICIDS2017_PATH,
}

TOP_FEATURES_IN_JSON = 20
TOP_FEATURES_IN_SUMMARY = 10


# ---------------------------------------------------------------------------
# Dataset path handling
# ---------------------------------------------------------------------------
def _relative_to_project(path: Path) -> str:
    """Return the path relative to the project root (forward slashes) when possible."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def resolve_dataset_path(dataset) -> Path:
    """Turn a --dataset value ('synthetic', 'cicids2017' or a file path) into an existing file path."""
    text = str(dataset).strip()
    if text.lower() in DATASET_SHORTCUTS:
        path = DATASET_SHORTCUTS[text.lower()]
    else:
        path = Path(text).expanduser()
        if not path.is_absolute() and not path.exists():
            alternative = PROJECT_ROOT / path          # allows running from another folder
            if alternative.exists():
                path = alternative

    if not path.exists():
        hint = ""
        if path.name == "cicids2017_prepared.csv":
            hint = (" The name 'cicids2017_prepared.csv' is no longer used; the prepared file is "
                    f"'{PREPARED_CICIDS2017_FILENAME}'.")
        raise FileNotFoundError(
            f"Dataset not found: {path}.{hint}\n"
            "  Synthetic data : python scripts\\generate_sample_data.py\n"
            "  CICIDS2017     : python scripts\\prepare_dataset.py --input "
            "data\\raw\\cicids2017\\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
        )
    return path


# ---------------------------------------------------------------------------
# Loading and splitting
# ---------------------------------------------------------------------------
def _class_counts(y: np.ndarray) -> dict:
    """Return {'BENIGN': n, 'ATTACK': n} for an array of 0/1 labels."""
    counts = np.bincount(y, minlength=2)
    return {CLASS_NAMES[0]: int(counts[0]), CLASS_NAMES[1]: int(counts[1])}


def _fingerprint(frame: pd.DataFrame) -> str:
    """Return a text fingerprint of a DataFrame's rows (detects changed or different test sets)."""
    return str(int(pd.util.hash_pandas_object(frame, index=False).sum()))


def load_and_split_dataset(
    dataset_path,
    test_size: float = None,
    random_seed: int = None,
    feature_names: list = None,
) -> dict:
    """Load, validate, clean and split a dataset. Returns a dictionary with everything needed.

    feature_names=None  -> features are every column except the label and identifier columns
    feature_names=[...] -> use exactly these features in this order (needed to evaluate a saved model)

    Result keys: dataset_path, label_column, test_size, random_seed, cleaning_report,
    feature_names, X_train, y_train, X_test, y_test, train_class_counts,
    test_class_counts, test_fingerprint.
    """
    config = get_preprocessing_config()
    label_column = config["label_column"]
    test_size = config["test_size"] if test_size is None else float(test_size)
    seed = RANDOM_SEED if random_seed is None else int(random_seed)
    dataset_path = Path(dataset_path)

    raw = load_dataset(dataset_path, label_column)                       # Phase 2
    validate_dataset(raw, label_column, require_both_classes=True)        # Phase 2
    cleaned, cleaning_report = clean_dataset_with_report(raw, label_column)
    del raw

    train_df, test_df = split_dataset(cleaned, test_size, seed, label_column)

    X_train, y_train = split_features_and_labels(train_df, label_column, feature_names=feature_names)
    features = list(X_train.columns)
    X_test, y_test = split_features_and_labels(test_df, label_column, feature_names=features)

    y_train = y_train.to_numpy(dtype=np.int64)
    y_test = y_test.to_numpy(dtype=np.int64)
    return {
        "dataset_path": dataset_path,
        "label_column": label_column,
        "test_size": test_size,
        "random_seed": seed,
        "cleaning_report": cleaning_report,
        "feature_names": features,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "train_class_counts": _class_counts(y_train),
        "test_class_counts": _class_counts(y_test),
        "test_fingerprint": _fingerprint(test_df),
    }


def _build_dataset_info(split: dict) -> dict:
    """Describe the dataset and split (stored inside the model and the metrics JSON)."""
    path = Path(split["dataset_path"])
    report = split["cleaning_report"]
    return {
        "dataset_name": path.name,
        "dataset_path": _relative_to_project(path),
        "source": C.DATASET_SOURCE_SYNTHETIC if path.name.lower().startswith("synthetic") else "user-provided",
        "label_column": split["label_column"],
        "test_size": split["test_size"],
        "random_seed": split["random_seed"],
        "rows_before_cleaning": report["rows_before"],
        "rows_after_cleaning": report["rows_after"],
        "num_features": len(split["feature_names"]),
        "train_rows": int(len(split["y_train"])),
        "test_rows": int(len(split["y_test"])),
        "train_class_counts": split["train_class_counts"],
        "test_class_counts": split["test_class_counts"],
        "test_fingerprint": split["test_fingerprint"],
        "cleaning_report": report,
    }


def load_heldout_test_data(bundle: dict, dataset=None) -> dict:
    """Rebuild the exact held-out test split of a saved model (for evaluation or demos).

    Uses the dataset, seed and test size recorded inside the model, and checks the
    test-set fingerprint so a changed dataset file cannot silently leak into the test.
    """
    info = bundle.get("training_info", {}).get("dataset")
    if not info:
        raise RandomForestError(
            "This model has no recorded dataset information. Train it again with train_model.py."
        )
    path = resolve_dataset_path(dataset if dataset else info["dataset_path"])
    if dataset and path.name != info["dataset_name"]:
        raise RandomForestError(
            f"This model was trained on '{info['dataset_name']}', not '{path.name}'. "
            "Evaluating on a different file would not reproduce its held-out test set."
        )
    split = load_and_split_dataset(
        path, info["test_size"], info["random_seed"], feature_names=bundle["feature_names"]
    )
    if split["test_fingerprint"] != info["test_fingerprint"]:
        raise RandomForestError(
            f"The dataset '{path.name}' no longer produces the same test set as at training time "
            "(the file was probably changed). Train the model again."
        )
    return split


# ---------------------------------------------------------------------------
# Training and evaluation workflows
# ---------------------------------------------------------------------------
def _read_previous_dataset_name(model_path: Path):
    """Return the dataset name recorded for an existing model (from its small JSON file) or None."""
    metadata_path = get_model_metadata_path(model_path)
    if not model_path.exists() or not metadata_path.exists():
        return None
    try:
        with open(metadata_path, "r", encoding="utf-8") as file:
            return json.load(file)["training_info"]["dataset"]["dataset_name"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return "unknown dataset"


def _save_metrics_and_plots(bundle, model_name, model_path, dataset_info, metrics, importance, save_plots):
    """Save <name>_metrics.json and (optionally) the plots. Returns (metrics_path, plot_paths, warnings)."""
    payload = {
        "model_name": model_name,
        "model_type": C.MODEL_RANDOM_FOREST,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_info,
        "hyperparameters": bundle["hyperparameters"],
        "summary": get_metric_summary(metrics),
        "metrics": metrics,
        "top_features": importance.head(TOP_FEATURES_IN_JSON).to_dict(orient="records"),
    }
    metrics_path = save_metrics_json(payload, get_model_metrics_path(model_path))

    plot_paths, warnings = {}, []
    if save_plots:
        try:
            plot_paths = save_evaluation_plots(metrics, importance, REPORT_DIR, prefix=model_name)
        except (OSError, ValueError) as exc:
            warnings.append(f"Plots could not be saved: {exc}")
    return metrics_path, plot_paths, warnings


def run_training(
    dataset,
    hyperparameters: dict = None,
    test_size: float = None,
    random_seed: int = None,
    model_name: str = DEFAULT_MODEL_NAME,
    save_plots: bool = True,
) -> dict:
    """Train, evaluate and save a Random Forest. Returns a result dictionary (nothing is printed)."""
    ensure_directories()
    model_path = get_model_path(model_name)
    dataset_path = resolve_dataset_path(dataset)
    seed = RANDOM_SEED if random_seed is None else int(random_seed)

    params = dict(hyperparameters or {})
    params.setdefault("random_state", seed)          # the same seed drives split and forest

    split = load_and_split_dataset(dataset_path, test_size, seed)

    # TRAIN data only goes into the model.
    bundle = train_random_forest(split["X_train"], split["y_train"], params)

    # TEST data is used only now, for evaluation.
    y_pred, attack_probability = predict_random_forest(bundle, split["X_test"])
    metrics = evaluate_binary_classifier(split["y_test"], y_pred, attack_probability)
    importance = get_feature_importance(bundle)

    dataset_info = _build_dataset_info(split)
    bundle["training_info"]["dataset"] = dataset_info

    # Everything is computed; now save model, metrics and plots together.
    replaced = _read_previous_dataset_name(model_path)
    save_random_forest_model(bundle, model_path)
    metrics_path, plot_paths, warnings = _save_metrics_and_plots(
        bundle, model_name, model_path, dataset_info, metrics, importance, save_plots
    )

    return {
        "mode": "train",
        "model_name": model_name,
        "model_path": model_path,
        "metadata_path": get_model_metadata_path(model_path),
        "metrics_path": metrics_path,
        "plot_paths": plot_paths,
        "dataset": dataset_info,
        "hyperparameters": bundle["hyperparameters"],
        "training_seconds": bundle["training_info"]["training_seconds"],
        "metrics": metrics,
        "top_features": importance.head(TOP_FEATURES_IN_SUMMARY).to_dict(orient="records"),
        "replaced_model_dataset": replaced,
        "warnings": warnings,
    }


def run_evaluation(model_name: str = DEFAULT_MODEL_NAME, dataset=None, save_plots: bool = True) -> dict:
    """Evaluate a SAVED model on its own held-out test split (no training happens)."""
    ensure_directories()
    model_path = get_model_path(model_name)
    bundle = load_random_forest_model(model_path)

    split = load_heldout_test_data(bundle, dataset)
    metrics = evaluate_binary_classifier(
        split["y_test"], *predict_random_forest(bundle, split["X_test"])
    )
    importance = get_feature_importance(bundle)
    dataset_info = bundle["training_info"]["dataset"]

    metrics_path, plot_paths, warnings = _save_metrics_and_plots(
        bundle, model_name, model_path, dataset_info, metrics, importance, save_plots
    )
    return {
        "mode": "evaluate",
        "model_name": model_name,
        "model_path": model_path,
        "metadata_path": get_model_metadata_path(model_path),
        "metrics_path": metrics_path,
        "plot_paths": plot_paths,
        "dataset": dataset_info,
        "hyperparameters": bundle["hyperparameters"],
        "training_seconds": bundle["training_info"]["training_seconds"],
        "metrics": metrics,
        "top_features": importance.head(TOP_FEATURES_IN_SUMMARY).to_dict(orient="records"),
        "replaced_model_dataset": None,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
def format_run_summary(result: dict) -> str:
    """Return a readable summary of a run_training() / run_evaluation() result."""
    info = result["dataset"]
    params = result["hyperparameters"]
    title = "RANDOM FOREST TRAINING SUMMARY" if result["mode"] == "train" else "RANDOM FOREST EVALUATION (saved model)"
    train_counts, test_counts = info["train_class_counts"], info["test_class_counts"]

    lines = ["=" * 70, title, "=" * 70]
    if info["source"] == C.DATASET_SOURCE_SYNTHETIC:
        lines += ["NOTE: SYNTHETIC data. These numbers only prove the software works; they say",
                  "nothing about real cyberattack detection.", ""]
    lines += [
        f"Dataset              : {info['dataset_name']}",
        f"Rows (before/after cleaning): {info['rows_before_cleaning']:,} / {info['rows_after_cleaning']:,}",
        f"Features             : {info['num_features']}",
        f"Train rows           : {info['train_rows']:,} (BENIGN {train_counts['BENIGN']:,}, ATTACK {train_counts['ATTACK']:,})",
        f"Test rows            : {info['test_rows']:,} (BENIGN {test_counts['BENIGN']:,}, ATTACK {test_counts['ATTACK']:,})",
        f"Split                : test_size={info['test_size']}, stratified, seed={info['random_seed']}",
        f"Hyperparameters      : {params}",
    ]
    if result["mode"] == "train":
        lines.append(f"Training time        : {result['training_seconds']} s")
    lines += ["", "TEST-SET RESULTS (computed from real predictions on unseen test data)", "-" * 70,
              format_metrics_report(result["metrics"]), "",
              f"Top {len(result['top_features'])} features (importance)", "-" * 70]
    for row in result["top_features"]:
        lines.append(f"  {row['rank']:>2}. {row['feature']:<36}{row['importance']:.4f}")

    lines += ["", "Saved files", "-" * 70]
    if result["mode"] == "train":
        lines.append(f"  Model    : {result['model_path']}")
        lines.append(f"  Metadata : {result['metadata_path']}")
    lines.append(f"  Metrics  : {result['metrics_path']}")
    for name, path in result["plot_paths"].items():
        lines.append(f"  Plot ({name}): {path}")
    if result["replaced_model_dataset"]:
        lines.append(f"  NOTE: replaced an existing '{result['model_name']}' model trained on "
                     f"'{result['replaced_model_dataset']}'. Use --model-name to keep both.")
    for warning in result["warnings"]:
        lines.append(f"  WARNING: {warning}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m machine_learning.train_model",
        description="Train and evaluate the FedShield Random Forest baseline.",
    )
    parser.add_argument("--dataset", help="'synthetic', 'cicids2017' or the path of a prepared CSV file")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="evaluate a saved model on its held-out test split (no training)")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME,
                        help=f"name of the model files in models/baseline (default: {DEFAULT_MODEL_NAME})")
    parser.add_argument("--seed", type=int, default=None, help=f"random seed (default {RANDOM_SEED})")
    parser.add_argument("--test-size", type=float, default=None, help="test fraction (default from settings)")
    parser.add_argument("--n-estimators", type=int, default=None, help="number of trees")
    parser.add_argument("--max-depth", type=int, default=None, help="maximum tree depth (default: unlimited)")
    parser.add_argument("--min-samples-split", type=int, default=None, help="minimum samples to split a node")
    parser.add_argument("--min-samples-leaf", type=int, default=None, help="minimum samples in a leaf")
    parser.add_argument("--class-weight", choices=["balanced", "balanced_subsample", "none"], default=None,
                        help="class weighting during training (default: balanced)")
    parser.add_argument("--no-plots", action="store_true", help="do not save the PNG plots")
    return parser


def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success, 1 on error."""
    logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
                        format="%(levelname)s: %(message)s")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.evaluate_only:
            ignored = [flag for flag, value in (("--seed", args.seed), ("--test-size", args.test_size),
                                                 ("--n-estimators", args.n_estimators)) if value is not None]
            if ignored:
                print(f"NOTE: {', '.join(ignored)} ignored; --evaluate-only uses the settings saved with the model.")
            result = run_evaluation(args.model_name, args.dataset, save_plots=not args.no_plots)
        else:
            if not args.dataset:
                parser.error("--dataset is required (use 'synthetic', 'cicids2017' or a CSV path).")
            overrides = {
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
                "min_samples_split": args.min_samples_split,
                "min_samples_leaf": args.min_samples_leaf,
            }
            hyperparameters = {key: value for key, value in overrides.items() if value is not None}
            if args.class_weight is not None:
                hyperparameters["class_weight"] = None if args.class_weight == "none" else args.class_weight
            result = run_training(
                args.dataset, hyperparameters, args.test_size, args.seed,
                args.model_name, save_plots=not args.no_plots,
            )
        print(format_run_summary(result))
        return 0
    except (FileNotFoundError, ValueError, OSError, MemoryError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())