"""
FedShield - backend/preprocessing.py

Reusable preprocessing for network-traffic datasets (CICIDS2017 format or the
synthetic sample data).

PREPROCESSING STRATEGY (follows PROJECT_SPEC.md section 10)
-----------------------------------------------------------
1. clean_dataset()      : tidy column names, drop identifier columns, remove
                          rows with missing labels / NaN / +-inf, remove exact
                          duplicates, convert labels to 0 (Benign) / 1 (Attack).
2. The caller splits the CLEANED data into train and test
   (dataset_manager.split_dataset).
3. fit_preprocessor()   : learns everything from the TRAINING data ONLY:
                          feature order, categorical codes, median fill values
                          and ONE StandardScaler.
4. transform_dataset()  : applies those learned objects to any data (client
                          data, test data, new traffic). Nothing is re-fitted.

ONE SHARED PREPROCESSOR FOR ALL CLIENTS
---------------------------------------
All three organizations use the SAME fitted preprocessor. This guarantees the
same feature columns, the same order and the same scaling, so every client
feeds the PyTorch MLP an identical input dimension.
Simplification (documented in the spec): in this simulation the scaler is
fitted on the pooled TRAINING data. A real deployment would have to compute
these statistics in a privacy-preserving way.

Nothing here imports Streamlit, PyTorch or Flower.
"""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import constants as C
from config.settings import FEATURE_NAMES_PATH, SCALER_PATH

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level settings
# ---------------------------------------------------------------------------
PREPROCESSOR_VERSION = 1
MIN_ROWS_DEFAULT = 10

# An object column is treated as "numbers stored as text" when at least this
# fraction of its non-empty values can be parsed as numbers.
NUMERIC_LIKE_THRESHOLD = 0.9

# Code given to a category that was never seen while fitting.
UNSEEN_CATEGORY_CODE = -1.0

# Columns that identify a flow instead of describing its behaviour. They are
# excluded from the features (names compared in lower case). They are not
# useful for generalisation and IP addresses are sensitive information.
# "Destination Port" is NOT in this list: it is a genuine behavioural feature.
IDENTIFIER_COLUMNS = (
    "flow id",
    "source ip",
    "src ip",
    "destination ip",
    "dst ip",
    "source port",
    "src port",
    "timestamp",
    "unnamed: 0",
    "simillarhttp",
)

# Text labels (lower case) that mean "normal traffic". Anything else is an attack.
BENIGN_LABEL_NAMES = ("benign", "normal", "0", "0.0")

REQUIRED_PREPROCESSOR_KEYS = (
    "version",
    "label_column",
    "feature_names",
    "numeric_features",
    "categorical_features",
    "categorical_maps",
    "fill_values",
    "scaler",
)


class DatasetValidationError(ValueError):
    """Raised when a dataset or a preprocessor file is invalid (message explains why)."""


# ---------------------------------------------------------------------------
# Column and label helpers
# ---------------------------------------------------------------------------
def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame whose column names have no BOM, odd spaces or duplicates.

    The original DataFrame is not changed. CICIDS2017 headers often start with
    a space (for example ' Label'), which this function fixes.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError(
            f"Expected a pandas DataFrame but received {type(df).__name__}."
        )

    seen_counts = {}
    new_names = []
    for original in df.columns:
        text = str(original).replace("\ufeff", "").replace("\xa0", " ")
        name = re.sub(r"\s+", " ", text).strip()
        if name == "":
            name = "unnamed_column"
        if name in seen_counts:
            seen_counts[name] += 1
            unique_name = f"{name}.{seen_counts[name]}"
            logger.warning(
                "Duplicate column name '%s' after cleaning; renamed to '%s'.",
                name, unique_name,
            )
            new_names.append(unique_name)
        else:
            seen_counts[name] = 0
            new_names.append(name)

    cleaned = df.copy(deep=False)  # shares the data, so no big memory copy
    cleaned.columns = new_names
    return cleaned


def find_identifier_columns(df: pd.DataFrame) -> list:
    """Return the identifier columns (IP addresses, timestamps, ...) found in df."""
    return [c for c in df.columns if str(c).strip().lower() in IDENTIFIER_COLUMNS]


def find_label_column(df: pd.DataFrame, label_column: str = C.LABEL_COLUMN) -> str:
    """Return the real name of the label column (case-insensitive) or raise an error."""
    if label_column in df.columns:
        return label_column
    matches = [c for c in df.columns if str(c).strip().lower() == label_column.lower()]
    if len(matches) == 1:
        return matches[0]
    preview = ", ".join(str(c) for c in list(df.columns)[:10])
    raise DatasetValidationError(
        f"Label column '{label_column}' was not found. "
        f"First columns of this dataset: {preview} ..."
    )


def encode_labels(labels: pd.Series, task: str = C.DEFAULT_CLASSIFICATION_TASK) -> pd.Series:
    """Convert labels to int64 values: 0 = Benign, 1 = Attack.

    Accepts text ('BENIGN', 'ATTACK', 'DoS Hulk', ...) or numbers (0 / 1).
    Phase 2 supports the binary task only.
    """
    if task != C.TASK_BINARY:
        raise ValueError(
            f"Only the '{C.TASK_BINARY}' task is supported in this phase (got '{task}')."
        )
    if labels.isna().any():
        raise DatasetValidationError(
            f"{int(labels.isna().sum())} label value(s) are missing. "
            "Run clean_dataset() first to remove them."
        )

    if pd.api.types.is_bool_dtype(labels):
        return labels.astype("int64")

    if pd.api.types.is_numeric_dtype(labels):
        invalid = ~labels.isin([0, 1])
        if invalid.any():
            examples = labels[invalid].unique()[:5].tolist()
            raise DatasetValidationError(
                f"Numeric labels must be 0 or 1 but found other values such as {examples}."
            )
        return labels.astype("int64")

    text = labels.astype(str).str.strip().str.lower()
    if (text == "").any():
        raise DatasetValidationError(
            "Some labels are empty text. Run clean_dataset() first to remove them."
        )
    is_benign = text.isin(BENIGN_LABEL_NAMES)
    return (~is_benign).astype("int64")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_dataset(
    df: pd.DataFrame,
    label_column: str = C.LABEL_COLUMN,
    min_rows: int = MIN_ROWS_DEFAULT,
    require_both_classes: bool = False,
) -> None:
    """Check that df can be used. Raises DatasetValidationError with a clear message."""
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError(
            f"Expected a pandas DataFrame but received {type(df).__name__}."
        )
    if df.empty:
        raise DatasetValidationError("The dataset is empty (no rows or no columns).")

    data = clean_column_names(df)
    label_col = find_label_column(data, label_column)

    if len(data) < min_rows:
        raise DatasetValidationError(
            f"The dataset has only {len(data)} row(s); at least {min_rows} are required."
        )

    feature_cols = [
        c for c in data.columns
        if c != label_col and c.lower() not in IDENTIFIER_COLUMNS
    ]
    if not feature_cols:
        raise DatasetValidationError(
            "No feature columns remain after removing the label and identifier columns."
        )

    labels = data[label_col].dropna()
    if not pd.api.types.is_numeric_dtype(labels):
        labels = labels[labels.astype(str).str.strip() != ""]
    if labels.empty:
        raise DatasetValidationError(f"Column '{label_col}' contains no usable labels.")

    if require_both_classes:
        classes = set(encode_labels(labels).unique().tolist())
        if classes != {0, 1}:
            found = "Benign only" if classes == {0} else "Attack only"
            raise DatasetValidationError(
                f"Both Benign and Attack records are required, but only {found} was found. "
                "For CICIDS2017 combine several day-files (Monday alone is all benign)."
            )


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def _coerce_numeric_like_columns(data: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Convert text columns that are really numbers (e.g. 'Infinity' or '12.5') to numeric.

    Works in place on `data` (which the caller must own) and returns it.
    Text columns that are genuinely categorical (e.g. 'TCP', 'UDP') are left alone.
    """
    for col in feature_cols:
        series = data[col]
        if pd.api.types.is_numeric_dtype(series):
            continue
        non_null = int(series.notna().sum())
        if non_null == 0:
            continue
        converted = pd.to_numeric(series, errors="coerce")
        if int(converted.notna().sum()) >= NUMERIC_LIKE_THRESHOLD * non_null:
            data[col] = converted  # values that cannot be parsed become NaN
    return data


def clean_dataset_with_report(
    df: pd.DataFrame,
    label_column: str = C.LABEL_COLUMN,
    remove_duplicates: bool = True,
    drop_identifiers: bool = True,
) -> tuple:
    """Clean a dataset and return (cleaned_df, report_dict).

    Steps: clean names -> drop identifier columns -> drop rows without a label
    -> drop completely empty columns -> convert numeric-like text -> turn
    +-inf into NaN -> drop rows with NaN -> drop exact duplicate rows ->
    encode labels as 0 / 1.

    Duplicates are rows identical in ALL columns including the label, so
    identical features with different labels are kept (a genuine conflict).
    The input DataFrame is never modified.
    """
    validate_dataset(df, label_column, min_rows=1)

    data = clean_column_names(df)
    found = find_label_column(data, label_column)
    if found != label_column:
        data = data.rename(columns={found: label_column})

    report = {"rows_before": int(len(data))}

    # 1. Identifier columns (logged so nothing disappears silently).
    identifiers = find_identifier_columns(data) if drop_identifiers else []
    if identifiers:
        data = data.drop(columns=identifiers)
        logger.info("Dropped identifier columns: %s", identifiers)
    report["dropped_identifier_columns"] = identifiers

    # 2. Rows with a missing label.
    labels = data[label_column]
    missing_label = labels.isna()
    if not pd.api.types.is_numeric_dtype(labels):
        missing_label = missing_label | (labels.astype(str).str.strip() == "")
    report["rows_removed_missing_label"] = int(missing_label.sum())
    data = data.loc[~missing_label].copy()  # .copy() so we own the data
    if data.empty:
        raise DatasetValidationError("No rows have a valid label.")

    # 3. Columns that are completely empty carry no information.
    feature_cols = [c for c in data.columns if c != label_column]
    empty_cols = [c for c in feature_cols if data[c].isna().all()]
    if empty_cols:
        data = data.drop(columns=empty_cols)
        feature_cols = [c for c in feature_cols if c not in empty_cols]
        logger.warning("Dropped completely empty columns: %s", empty_cols)
    report["dropped_empty_columns"] = empty_cols
    if not feature_cols:
        raise DatasetValidationError("No feature columns remain after cleaning.")

    # 4. Numbers stored as text -> numbers.
    data = _coerce_numeric_like_columns(data, feature_cols)

    # 5. Infinite values -> NaN, then remove rows that contain any NaN.
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(data[c])]
    rows_with_inf = 0
    if numeric_cols:
        block = data[numeric_cols]
        rows_with_inf = int(np.isinf(block).any(axis=1).sum())
        if rows_with_inf:
            data[numeric_cols] = block.replace([np.inf, -np.inf], np.nan)
    bad_rows = data[feature_cols].isna().any(axis=1)
    report["rows_with_infinite_values"] = rows_with_inf
    report["rows_removed_invalid_values"] = int(bad_rows.sum())
    data = data.loc[~bad_rows].reset_index(drop=True)
    if data.empty:
        raise DatasetValidationError(
            "Every row contained missing or infinite values; nothing is left after cleaning."
        )

    # 6. Exact duplicates.
    removed_duplicates = 0
    if remove_duplicates:
        duplicate_mask = data.duplicated()
        removed_duplicates = int(duplicate_mask.sum())
        if removed_duplicates:
            data = data.loc[~duplicate_mask].reset_index(drop=True)
    report["rows_removed_duplicates"] = removed_duplicates

    # 7. Labels -> 0 / 1.
    data[label_column] = encode_labels(data[label_column]).to_numpy()

    report["rows_after"] = int(len(data))
    return data, report


def clean_dataset(
    df: pd.DataFrame,
    label_column: str = C.LABEL_COLUMN,
    remove_duplicates: bool = True,
    drop_identifiers: bool = True,
) -> pd.DataFrame:
    """Clean a dataset (see clean_dataset_with_report) and return only the DataFrame."""
    cleaned, _ = clean_dataset_with_report(
        df, label_column, remove_duplicates, drop_identifiers
    )
    return cleaned


# ---------------------------------------------------------------------------
# Features and labels
# ---------------------------------------------------------------------------
def split_features_and_labels(
    df: pd.DataFrame,
    label_column: str = C.LABEL_COLUMN,
    feature_names: list = None,
    require_label: bool = True,
) -> tuple:
    """Return (X_dataframe, y_series_or_None).

    * feature_names=None  -> features are every column except the label and the
      identifier columns, in the dataset's own column order (used when fitting).
    * feature_names=[...] -> exactly those columns, in exactly that order
      (used for client data and new traffic). Missing columns raise an error.
    * require_label=False -> y is None when the label column does not exist
      (new, unlabeled traffic).
    """
    data = clean_column_names(df)

    label_col = None
    try:
        label_col = find_label_column(data, label_column)
    except DatasetValidationError:
        if require_label:
            raise

    y = encode_labels(data[label_col]) if label_col is not None else None

    if feature_names is None:
        feature_names = [
            c for c in data.columns
            if c != label_col and c.lower() not in IDENTIFIER_COLUMNS
        ]
        if not feature_names:
            raise DatasetValidationError(
                "No feature columns remain after removing the label and identifier columns."
            )
    else:
        missing = [c for c in feature_names if c not in data.columns]
        if missing:
            shown = ", ".join(missing[:10])
            raise DatasetValidationError(
                f"{len(missing)} required feature column(s) are missing: {shown}"
                f"{' ...' if len(missing) > 10 else ''}"
            )

    return data[list(feature_names)], y


# ---------------------------------------------------------------------------
# Fit / transform
# ---------------------------------------------------------------------------
def _to_unscaled_matrix(X_df: pd.DataFrame, preprocessor: dict) -> np.ndarray:
    """Turn a feature DataFrame into a float64 matrix (categories coded, gaps filled).

    Uses only values stored in the preprocessor, so train and test data are
    treated identically.
    """
    feature_names = preprocessor["feature_names"]
    categorical_maps = preprocessor["categorical_maps"]
    fill_values = preprocessor["fill_values"]

    matrix = np.empty((len(X_df), len(feature_names)), dtype=np.float64)
    for j, col in enumerate(feature_names):
        if col in categorical_maps:
            codes = X_df[col].astype(str).map(categorical_maps[col])
            matrix[:, j] = np.array(codes.fillna(UNSEEN_CATEGORY_CODE), dtype=np.float64)
        else:
            values = np.array(pd.to_numeric(X_df[col], errors="coerce"), dtype=np.float64)
            values[~np.isfinite(values)] = np.nan          # +-inf -> NaN
            nan_mask = np.isnan(values)
            if nan_mask.any():
                values[nan_mask] = fill_values[col]        # train median
            matrix[:, j] = values
    return matrix


def fit_preprocessor(train_df: pd.DataFrame, label_column: str = C.LABEL_COLUMN) -> dict:
    """Learn all preprocessing objects from TRAINING data only.

    train_df should already be cleaned (clean_dataset). Returns a dictionary
    ("preprocessor bundle") holding: feature order, numeric/categorical column
    lists, categorical codes, median fill values and the fitted StandardScaler.
    """
    validate_dataset(train_df, label_column, require_both_classes=True)
    X_df, _ = split_features_and_labels(train_df, label_column, require_label=True)

    feature_names = list(X_df.columns)
    numeric_features = [c for c in feature_names if pd.api.types.is_numeric_dtype(X_df[c])]
    categorical_features = [c for c in feature_names if c not in numeric_features]

    # Text columns -> ordinal codes (sorted so the codes are reproducible).
    categorical_maps = {}
    for col in categorical_features:
        categories = sorted(X_df[col].astype(str).unique().tolist())
        categorical_maps[col] = {cat: float(i) for i, cat in enumerate(categories)}

    # Median of every numeric column, used to fill gaps in NEW traffic later.
    fill_values = {}
    for col in numeric_features:
        values = np.array(pd.to_numeric(X_df[col], errors="coerce"), dtype=np.float64)
        values[~np.isfinite(values)] = np.nan
        fill_values[col] = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0

    preprocessor = {
        "version": PREPROCESSOR_VERSION,
        "label_column": label_column,
        "task": C.TASK_BINARY,
        "feature_names": feature_names,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "categorical_maps": categorical_maps,
        "fill_values": fill_values,
        "scaler": None,  # filled in below
        "dropped_identifier_columns": find_identifier_columns(clean_column_names(train_df)),
        "num_train_samples": int(len(X_df)),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    matrix = _to_unscaled_matrix(X_df, preprocessor)
    # StandardScaler keeps constant (zero-variance) columns as zeros, so no
    # feature is silently discarded.
    preprocessor["scaler"] = StandardScaler().fit(matrix)

    logger.info(
        "Fitted preprocessor on %d training rows with %d features.",
        len(X_df), len(feature_names),
    )
    return preprocessor


def _check_preprocessor(preprocessor: dict) -> None:
    """Raise a clear error if the preprocessor bundle is not valid."""
    if not isinstance(preprocessor, dict):
        raise DatasetValidationError("The preprocessor must be the dictionary from fit_preprocessor().")
    missing = [k for k in REQUIRED_PREPROCESSOR_KEYS if k not in preprocessor]
    if missing:
        raise DatasetValidationError(f"The preprocessor is missing keys: {missing}")
    if preprocessor["scaler"] is None:
        raise DatasetValidationError("The preprocessor has no fitted scaler.")


def transform_dataset(
    df: pd.DataFrame,
    preprocessor: dict,
    label_column: str = None,
) -> tuple:
    """Apply a fitted preprocessor. Returns (X, y).

    X : float32 array, shape (n_samples, n_features), columns in the fitted order
    y : int64 array of 0/1 labels, or None if df has no label column

    Nothing is re-fitted here, so the same function serves client data, test
    data and brand-new network traffic. Unlike clean_dataset(), no rows are
    removed: gaps are filled with the training medians so every input row
    receives a prediction.
    """
    _check_preprocessor(preprocessor)
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DatasetValidationError("Cannot transform an empty or invalid dataset.")

    label_column = label_column or preprocessor["label_column"]
    X_df, y = split_features_and_labels(
        df, label_column, feature_names=preprocessor["feature_names"], require_label=False
    )

    matrix = _to_unscaled_matrix(X_df, preprocessor)
    X = preprocessor["scaler"].transform(matrix).astype(np.float32)
    if not np.isfinite(X).all():
        raise DatasetValidationError(
            "Non-finite values appeared after scaling. Check the dataset for extreme values."
        )

    y_array = None if y is None else y.to_numpy(dtype=np.int64)
    return X, y_array


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------
def save_preprocessor(
    preprocessor: dict,
    scaler_path: Path = SCALER_PATH,
    feature_names_path: Path = FEATURE_NAMES_PATH,
) -> Path:
    """Save the preprocessor bundle (Joblib) and the ordered feature list (JSON).

    scaler.joblib       : the whole bundle (scaler + feature order + categories + fill values)
    feature_names.json  : human-readable feature list for the dashboard and for the MLP input size
    """
    _check_preprocessor(preprocessor)
    scaler_path = Path(scaler_path)
    feature_names_path = Path(feature_names_path)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    feature_names_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, scaler_path)

    summary = {
        "version": preprocessor["version"],
        "label_column": preprocessor["label_column"],
        "num_features": len(preprocessor["feature_names"]),
        "feature_names": list(preprocessor["feature_names"]),
        "numeric_features": list(preprocessor["numeric_features"]),
        "categorical_features": list(preprocessor["categorical_features"]),
        "dropped_identifier_columns": list(preprocessor.get("dropped_identifier_columns", [])),
    }
    with open(feature_names_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    return scaler_path


def load_preprocessor(scaler_path: Path = SCALER_PATH) -> dict:
    """Load a preprocessor saved by save_preprocessor().

    Only load files created by this project: Joblib files can run code when
    loaded, so never open one from an untrusted source.
    """
    scaler_path = Path(scaler_path)
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Preprocessor file not found: {scaler_path}. "
            "Build the datasets first: python -m backend.dataset_manager build --input <csv>"
        )
    try:
        preprocessor = joblib.load(scaler_path)
    except Exception as exc:  # corrupted file, version mismatch, ...
        raise DatasetValidationError(f"Could not load preprocessor '{scaler_path}': {exc}") from exc
    _check_preprocessor(preprocessor)
    return preprocessor


def load_feature_names(path: Path = FEATURE_NAMES_PATH) -> list:
    """Return the ordered feature names from feature_names.json."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Feature list not found: {path}")
    with open(path, "r", encoding="utf-8") as file:
        return list(json.load(file)["feature_names"])


def get_feature_names(preprocessor: dict) -> list:
    """Return the ordered feature names of a fitted preprocessor."""
    _check_preprocessor(preprocessor)
    return list(preprocessor["feature_names"])


def get_input_dim(preprocessor: dict) -> int:
    """Return the number of input features (the `input_dim` of the future MLP)."""
    return len(get_feature_names(preprocessor))