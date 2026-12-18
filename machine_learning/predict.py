"""
FedShield - machine_learning/predict.py

Detect threats in NEW network traffic with a saved Random Forest.

Prediction labels: 0 -> BENIGN, 1 -> ATTACK.

Input may be a pandas DataFrame, one dict (one record) or a list of dicts.
The input must contain every feature the model was trained on (names are
case-sensitive; spaces around names are cleaned). What happens to the rest:
  * extra columns (Label, IP addresses, ...) are ignored AND reported
  * missing features -> clear error (nothing is guessed or filled in)
  * non-numeric, missing or infinite values -> clear error, or with
    skip_invalid=True those rows are marked "INVALID INPUT" and not classified

"confidence" is the model's own probability for the PREDICTED class (the
average vote of the trees). It is not a calibrated probability.

Command line (from the FedShield folder):
  python -m machine_learning.predict --demo 10 --model-name rf_synthetic
  python -m machine_learning.predict --input data\\sample\\new_traffic_synthetic.csv --model-name rf_synthetic
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backend.dataset_manager import read_csv_file
from backend.preprocessing import clean_column_names
from config.settings import LOG_LEVEL, PROJECT_ROOT, RANDOM_FOREST_PATH
from machine_learning.random_forest import (
    CLASS_NAMES,
    DEFAULT_MODEL_NAME,
    RandomForestError,
    get_model_path,
    load_random_forest_model,
    predict_random_forest,
)

logger = logging.getLogger(__name__)

LABEL_INVALID = "INVALID INPUT"
STATUS_BENIGN = "Normal traffic - no threat detected"
STATUS_ATTACK = "Malicious traffic detected"
STATUS_INVALID = "Invalid input - record not classified"
MAX_REPORTED_INVALID_ROWS = 20


class PredictionInputError(ValueError):
    """Raised when new traffic data cannot be used for prediction (the message explains why)."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_prediction_model(model_path: Path = RANDOM_FOREST_PATH) -> dict:
    """Load a trained Random Forest bundle (model + ordered feature names)."""
    return load_random_forest_model(model_path)


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------
def _to_dataframe(data) -> pd.DataFrame:
    """Convert a DataFrame, Series, dict or list of dicts into a DataFrame (a copy)."""
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    elif isinstance(data, pd.Series):
        frame = data.to_frame().T
    elif isinstance(data, dict):
        frame = pd.DataFrame([data])
    elif isinstance(data, (list, tuple)) and len(data) > 0 and all(isinstance(r, dict) for r in data):
        frame = pd.DataFrame(list(data))
    else:
        raise PredictionInputError(
            "Traffic data must be a DataFrame, a dict (one record) or a non-empty list of dicts "
            f"(got {type(data).__name__})."
        )
    if frame.empty:
        raise PredictionInputError("The traffic data is empty.")
    return clean_column_names(frame)


def prepare_prediction_input(data, feature_names: list, skip_invalid: bool = False) -> dict:
    """Validate new traffic and arrange the features in the exact training order.

    Returns a dictionary:
      X               : DataFrame (float64) of the VALID rows, columns in training order
      valid_positions : positions (0-based) of the valid rows in the original input
      invalid_rows    : [{"row": 1-based row number, "columns": [bad columns]}] (first 20)
      num_invalid, num_rows, ignored_columns, feature_names
    """
    required = list(feature_names)
    frame = _to_dataframe(data)

    required_set = set(required)
    missing = [c for c in required if c not in frame.columns]
    if missing:
        lowercase_extras = {c.lower(): c for c in frame.columns if c not in required_set}
        hints = [f"'{m}' (the input has '{lowercase_extras[m.lower()]}'; names are case-sensitive)"
                 for m in missing if m.lower() in lowercase_extras]
        message = (f"{len(missing)} of the {len(required)} required feature(s) are missing: "
                   f"{missing[:10]}{' ...' if len(missing) > 10 else ''}.")
        if hints:
            message += " Possible name mismatch: " + "; ".join(hints[:3])
        raise PredictionInputError(message)

    ignored = [c for c in frame.columns if c not in required_set]
    if ignored:
        logger.info("Ignoring %d column(s) that are not model features: %s", len(ignored), ignored[:10])

    # Convert every required column to numbers; text that is not a number becomes NaN.
    numeric = frame[required].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
    bad_cells = ~np.isfinite(values)
    bad_rows = bad_cells.any(axis=1)

    invalid_rows = []
    for position in np.flatnonzero(bad_rows)[:MAX_REPORTED_INVALID_ROWS]:
        columns = [required[j] for j in np.flatnonzero(bad_cells[position])][:5]
        invalid_rows.append({"row": int(position) + 1, "columns": columns})

    if bad_rows.any() and not skip_invalid:
        examples = "; ".join(f"row {r['row']}: {r['columns']}" for r in invalid_rows[:5])
        raise PredictionInputError(
            f"{int(bad_rows.sum())} row(s) contain missing, non-numeric or infinite values "
            f"({examples}). Fix the data or use skip_invalid=True to leave those rows unclassified."
        )

    valid_mask = ~bad_rows
    return {
        "X": pd.DataFrame(values[valid_mask], columns=required),   # training column order
        "valid_positions": np.flatnonzero(valid_mask),
        "invalid_rows": invalid_rows,
        "num_invalid": int(bad_rows.sum()),
        "num_rows": int(len(frame)),
        "ignored_columns": ignored,
        "feature_names": required,
    }


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict_traffic_batch(
    data,
    model: dict = None,
    model_path: Path = None,
    skip_invalid: bool = False,
) -> pd.DataFrame:
    """Classify many records. Returns a DataFrame with one row per input record.

    Columns: row (1-based), prediction ('BENIGN' / 'ATTACK' / 'INVALID INPUT'),
    prediction_code (0 / 1 / <NA>), attack_probability (0-1), confidence_percent
    (confidence in the PREDICTED class), status.
    result.attrs holds "ignored_columns" and "num_invalid".
    """
    bundle = model if model is not None else load_prediction_model(model_path or RANDOM_FOREST_PATH)
    prepared = prepare_prediction_input(data, bundle["feature_names"], skip_invalid=skip_invalid)

    n_rows = prepared["num_rows"]
    positions = prepared["valid_positions"]
    codes = np.zeros(n_rows, dtype=np.int64)
    attack_probability = np.full(n_rows, np.nan)
    is_valid = np.zeros(n_rows, dtype=bool)

    if len(positions) > 0:
        y_pred, probability = predict_random_forest(bundle, prepared["X"])
        codes[positions] = y_pred
        attack_probability[positions] = probability
        is_valid[positions] = True

    # Confidence of the predicted class: P(ATTACK) for ATTACK, 1 - P(ATTACK) for BENIGN.
    confidence = np.where(codes == 1, attack_probability, 1.0 - attack_probability) * 100.0

    result = pd.DataFrame({
        "row": np.arange(1, n_rows + 1),
        "prediction": [CLASS_NAMES[c] if ok else LABEL_INVALID for c, ok in zip(codes, is_valid)],
        "prediction_code": pd.array([int(c) if ok else None for c, ok in zip(codes, is_valid)], dtype="Int64"),
        "attack_probability": np.round(attack_probability, 4),
        "confidence_percent": np.round(confidence, 2),
        "status": [(STATUS_ATTACK if c == 1 else STATUS_BENIGN) if ok else STATUS_INVALID
                   for c, ok in zip(codes, is_valid)],
    })
    result.attrs["ignored_columns"] = prepared["ignored_columns"]
    result.attrs["num_invalid"] = prepared["num_invalid"]
    return result


def predict_traffic(record, model: dict = None, model_path: Path = None) -> dict:
    """Classify ONE traffic record (a dict, a one-row DataFrame or a Series).

    Returns, for example:
      {"prediction": "ATTACK", "prediction_code": 1, "confidence_percent": 94.5,
       "confidence_text": "94.5%", "attack_probability": 0.945, "benign_probability": 0.055,
       "status": "Malicious traffic detected", "ignored_columns": [...], "model_type": "random_forest"}
    (the numbers above only illustrate the format; real values come from the model).
    """
    frame = _to_dataframe(record)
    if len(frame) != 1:
        raise PredictionInputError(
            f"predict_traffic() classifies exactly one record (got {len(frame)}). "
            "Use predict_traffic_batch() for several records."
        )
    bundle = model if model is not None else load_prediction_model(model_path or RANDOM_FOREST_PATH)
    result = predict_traffic_batch(frame, model=bundle, skip_invalid=False)

    attack_probability = float(result.at[0, "attack_probability"])
    confidence = float(result.at[0, "confidence_percent"])
    return {
        "prediction": str(result.at[0, "prediction"]),
        "prediction_code": int(result.at[0, "prediction_code"]),
        "confidence_percent": confidence,
        "confidence_text": f"{confidence:.1f}%",
        "attack_probability": attack_probability,
        "benign_probability": round(1.0 - attack_probability, 4),
        "status": str(result.at[0, "status"]),
        "ignored_columns": list(result.attrs.get("ignored_columns", [])),
        "model_type": bundle["model_type"],
    }


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def _load_demo_records(bundle: dict, count: int) -> tuple:
    """Pick records from the model's HELD-OUT test split (never used for training).

    The sample is half ATTACK / half BENIGN (when available), so it is NOT
    representative; use train_model --evaluate-only for real performance numbers.
    """
    from machine_learning.train_model import load_heldout_test_data   # lazy: avoids loading the workflow module

    split = load_heldout_test_data(bundle)
    X_test, y_test = split["X_test"], split["y_test"]
    rng = np.random.default_rng(split["random_seed"])

    attack_positions = np.flatnonzero(y_test == 1)
    benign_positions = np.flatnonzero(y_test == 0)
    n_attack = min(len(attack_positions), count // 2)
    n_benign = min(len(benign_positions), count - n_attack)
    chosen = np.sort(np.concatenate([
        rng.choice(attack_positions, size=n_attack, replace=False),
        rng.choice(benign_positions, size=n_benign, replace=False),
    ]))
    return X_test.iloc[chosen].reset_index(drop=True), y_test[chosen]


def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success, 1 on error."""
    logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
                        format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        prog="python -m machine_learning.predict",
        description="Classify network traffic with a saved FedShield Random Forest.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="CSV file with traffic records (must contain the model's features)")
    source.add_argument("--demo", type=int, metavar="N",
                        help="classify N records taken from the model's held-out test split")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="model name in models/baseline")
    parser.add_argument("--skip-invalid", action="store_true",
                        help="mark rows with missing/infinite values as INVALID INPUT instead of stopping")
    parser.add_argument("--output", help="optional CSV file for the full results")
    parser.add_argument("--show", type=int, default=20, help="number of result rows to print (default 20)")
    args = parser.parse_args(argv)

    try:
        bundle = load_prediction_model(get_model_path(args.model_name))

        actual = None
        if args.demo is not None:
            if args.demo < 1:
                raise PredictionInputError("--demo must be at least 1.")
            records, actual = _load_demo_records(bundle, args.demo)
        else:
            input_path = Path(args.input)
            if not input_path.exists() and (PROJECT_ROOT / input_path).exists():
                input_path = PROJECT_ROOT / input_path
            records = read_csv_file(input_path)

        result = predict_traffic_batch(records, model=bundle, skip_invalid=args.skip_invalid)

        columns = ["row", "prediction", "confidence_percent", "status"]
        if actual is not None:
            result["actual"] = [CLASS_NAMES[v] for v in actual]
            result["match"] = np.where(result["prediction"] == result["actual"], "yes", "NO")
            columns = ["row", "actual", "prediction", "match", "confidence_percent", "status"]

        print(f"Model: {args.model_name} | features required: {len(bundle['feature_names'])}")
        ignored = result.attrs.get("ignored_columns", [])
        if ignored:
            print(f"Ignored non-feature columns ({len(ignored)}): {ignored[:8]}{' ...' if len(ignored) > 8 else ''}")
        print()
        print(result[columns].head(args.show).to_string(index=False))
        if len(result) > args.show:
            print(f"... ({len(result) - args.show:,} more rows not shown; use --output to save all)")

        counts = result["prediction"].value_counts()
        print("\nPrediction counts: " + ", ".join(f"{name}: {int(counts.get(name, 0)):,}"
                                                   for name in (*CLASS_NAMES, LABEL_INVALID)))
        if actual is not None:
            matches = int((result["match"] == "yes").sum())
            print(f"Demo sample: {matches} of {len(result)} predictions match the true label. "
                  "(The sample is balanced on purpose, so this is not a performance metric; "
                  "use train_model --evaluate-only.)")

        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(output_path, index=False)
            print(f"Full results saved to: {output_path}")
        return 0
    except (FileNotFoundError, ValueError, OSError, MemoryError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())