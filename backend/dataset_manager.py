"""
FedShield - backend/dataset_manager.py

Dataset management:
  load -> summarise -> clean -> split -> distribute to 3 organizations -> save

PRIVACY DESIGN
--------------
* Each organization's data is stored ONLY in data/clients/<client_id>/.
* No pooled TRAINING file is ever written. The only central data file is
  data/processed/global_test.csv (evaluation data for the server).
* The central folders also hold the shared preprocessor (statistics, no rows)
  and dataset_metadata.json (counts only).
* Client files contain CLEANED but UNSCALED values. Scaling happens when a
  client loads its data, using the single shared preprocessor.

Command line (run from the FedShield folder):
    python -m backend.dataset_manager build   --input data\\sample\\synthetic_traffic.csv
    python -m backend.dataset_manager verify
    python -m backend.dataset_manager summary --input data\\sample\\synthetic_traffic.csv
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.preprocessing import (
    DatasetValidationError,
    clean_column_names,
    clean_dataset_with_report,
    encode_labels,
    find_identifier_columns,
    find_label_column,
    fit_preprocessor,
    load_preprocessor,
    save_preprocessor,
    transform_dataset,
    validate_dataset,
)
from config import constants as C
from config.settings import (
    GLOBAL_TEST_PATH,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    ensure_directories,
    get_client_test_path,
    get_client_train_path,
    get_preprocessing_config,
)

logger = logging.getLogger(__name__)

METADATA_PATH = PROCESSED_DATA_DIR / "dataset_metadata.json"

# Class shares for the NON-IID strategy: what fraction of ALL records of a
# class each organization receives. Class 0 = Benign, class 1 = Attack.
# Every column sums to 1.0. College A receives few attacks, College B most of
# them, Organization C is in between, so each organization sees a different
# class mix. Pass your own table through `class_shares=` to change this.
DEFAULT_NON_IID_CLASS_SHARES = {
    0: {C.CLIENT_COLLEGE_A: 0.40, C.CLIENT_COLLEGE_B: 0.25, C.CLIENT_ORG_C: 0.35},
    1: {C.CLIENT_COLLEGE_A: 0.15, C.CLIENT_COLLEGE_B: 0.55, C.CLIENT_ORG_C: 0.30},
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def read_csv_file(file_path, nrows: int = None) -> pd.DataFrame:
    """Read a CSV safely (UTF-8 first, then Latin-1) with clear error messages.

    Returns the raw DataFrame. Column names are NOT cleaned here.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise DatasetValidationError(f"Not a file: {path}")
    if path.suffix.lower() != ".csv":
        raise DatasetValidationError(f"Expected a .csv file but got '{path.suffix}': {path.name}")
    if path.stat().st_size == 0:
        raise DatasetValidationError(f"The file is empty: {path}")

    last_error = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False, nrows=nrows)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DatasetValidationError(f"The CSV has no data: {path}") from exc
        except pd.errors.ParserError as exc:
            raise DatasetValidationError(f"The CSV could not be parsed ({path.name}): {exc}") from exc
    raise DatasetValidationError(f"Could not decode the file {path}: {last_error}")


def load_dataset(
    file_path,
    label_column: str = C.LABEL_COLUMN,
    require_label: bool = True,
) -> pd.DataFrame:
    """Load a dataset CSV, clean its column names and validate the label column.

    The values are NOT cleaned, so get_dataset_summary() can still report
    missing values, infinities and duplicates of the original file.
    """
    df = clean_column_names(read_csv_file(file_path))
    if require_label:
        validate_dataset(df, label_column)
        found = find_label_column(df, label_column)
        if found != label_column:
            df = df.rename(columns={found: label_column})
    return df


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def get_dataset_summary(df: pd.DataFrame, label_column: str = C.LABEL_COLUMN) -> dict:
    """Return a dictionary describing the dataset (also used by the dashboard later)."""
    data = clean_column_names(df)
    label_col = find_label_column(data, label_column)
    identifiers = find_identifier_columns(data)
    feature_cols = [c for c in data.columns if c != label_col and c not in identifiers]

    # Label counts (rows without a usable label are counted separately).
    labels = data[label_col]
    usable = labels.notna()
    if not pd.api.types.is_numeric_dtype(labels):
        usable = usable & (labels.astype(str).str.strip() != "")
    encoded = encode_labels(labels[usable]) if usable.any() else pd.Series([], dtype="int64")
    normal = int((encoded == 0).sum())
    malicious = int((encoded == 1).sum())
    labeled_total = normal + malicious

    features = data[feature_cols]
    numeric_block = features.select_dtypes(include=[np.number])

    return {
        "total_records": int(len(data)),
        "total_columns": int(data.shape[1]),
        "total_features": int(len(feature_cols)),
        "label_column": label_col,
        "normal_count": normal,
        "malicious_count": malicious,
        "malicious_percent": round(100.0 * malicious / labeled_total, 2) if labeled_total else 0.0,
        "unlabeled_records": int((~usable).sum()),
        "missing_values": int(features.isna().sum().sum()),
        "infinite_values": int(np.isinf(numeric_block).to_numpy().sum()) if numeric_block.shape[1] else 0,
        "duplicate_records": int(data.drop(columns=identifiers).duplicated().sum()),
        "identifier_columns": identifiers,
    }


def format_dataset_summary(summary: dict, title: str = "Dataset summary") -> str:
    """Return the summary dictionary as readable text for the console."""
    lines = [title, "-" * len(title)]
    lines.append(f"Total records        : {summary['total_records']:,}")
    lines.append(f"Total features       : {summary['total_features']}")
    lines.append(f"Normal (benign)      : {summary['normal_count']:,}")
    lines.append(
        f"Malicious (attack)   : {summary['malicious_count']:,} ({summary['malicious_percent']}%)"
    )
    lines.append(f"Unlabeled records    : {summary['unlabeled_records']:,}")
    lines.append(f"Missing values       : {summary['missing_values']:,}")
    lines.append(f"Infinite values      : {summary['infinite_values']:,}")
    lines.append(f"Duplicate records    : {summary['duplicate_records']:,}")
    if summary["identifier_columns"]:
        lines.append(f"Identifier columns   : {', '.join(summary['identifier_columns'])} (excluded from features)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Split and distribution
# ---------------------------------------------------------------------------
def split_dataset(
    df: pd.DataFrame,
    test_size: float = None,
    random_seed: int = None,
    label_column: str = C.LABEL_COLUMN,
) -> tuple:
    """Split into (train_df, test_df), stratified by class and reproducible.

    Pass CLEANED data (duplicates removed) so identical rows cannot land in
    both train and test. Defaults come from settings.get_preprocessing_config().
    """
    config = get_preprocessing_config()
    test_size = config["test_size"] if test_size is None else test_size
    seed = RANDOM_SEED if random_seed is None else int(random_seed)
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1 (got {test_size}).")

    data = clean_column_names(df)
    found = find_label_column(data, label_column)
    if found != label_column:
        data = data.rename(columns={found: label_column})

    labels = encode_labels(data[label_column])
    counts = labels.value_counts()
    if len(counts) < 2 or int(counts.min()) < 2:
        raise DatasetValidationError(
            "A stratified split needs at least 2 records of BOTH classes. "
            f"Class counts found: {counts.to_dict()}"
        )

    train_df, test_df = train_test_split(
        data, test_size=test_size, random_state=seed, shuffle=True, stratify=labels
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def normalize_strategy(strategy: str) -> str:
    """Return 'iid' or 'non_iid'. 'balanced' is accepted as a synonym for 'iid'."""
    aliases = {
        "iid": C.PARTITION_IID,
        "balanced": C.PARTITION_IID,
        "non_iid": C.PARTITION_NON_IID,
        "non-iid": C.PARTITION_NON_IID,
        "noniid": C.PARTITION_NON_IID,
    }
    key = str(strategy).strip().lower()
    if key not in aliases:
        raise ValueError(
            f"Unknown distribution strategy '{strategy}'. Use 'iid' (or 'balanced') or 'non_iid'."
        )
    return aliases[key]


def _build_class_shares(strategy: str, client_ids: list, class_shares: dict = None) -> dict:
    """Return {class_value: numpy array of shares per client (sums to 1)}."""
    if strategy == C.PARTITION_IID:
        equal = np.full(len(client_ids), 1.0 / len(client_ids))
        return {0: equal, 1: equal}

    table = class_shares if class_shares is not None else DEFAULT_NON_IID_CLASS_SHARES
    shares = {}
    for class_value in (0, 1):
        if class_value not in table:
            raise ValueError(f"class_shares has no entry for class {class_value}.")
        missing = [cid for cid in client_ids if cid not in table[class_value]]
        if missing:
            raise ValueError(f"class_shares for class {class_value} is missing clients: {missing}")
        values = np.array([table[class_value][cid] for cid in client_ids], dtype=np.float64)
        if (values < 0).any() or values.sum() <= 0:
            raise ValueError("Class shares must be non-negative and not all zero.")
        shares[class_value] = values / values.sum()
    return shares


def distribute_dataset_to_clients(
    df: pd.DataFrame,
    strategy: str = C.PARTITION_NON_IID,
    client_ids: list = None,
    random_seed: int = None,
    label_column: str = C.LABEL_COLUMN,
    class_shares: dict = None,
) -> dict:
    """Divide df among the organizations. Returns {client_id: DataFrame}.

    strategy 'iid' / 'balanced' : every client gets the same class mix and a similar size.
    strategy 'non_iid'          : clients get different class mixes (see DEFAULT_NON_IID_CLASS_SHARES).

    Every record goes to exactly one client. All clients receive the same
    columns in the same order (they are slices of the same DataFrame).
    The result depends only on the data, strategy and seed.
    """
    strategy = normalize_strategy(strategy)
    ids = list(client_ids) if client_ids else list(C.CLIENT_IDS)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Provide at least two different client IDs.")
    seed = RANDOM_SEED if random_seed is None else int(random_seed)

    data = clean_column_names(df)
    found = find_label_column(data, label_column)
    if found != label_column:
        data = data.rename(columns={found: label_column})
    labels = encode_labels(data[label_column]).to_numpy()

    shares = _build_class_shares(strategy, ids, class_shares)
    rng = np.random.default_rng(seed)

    # Split the rows of each class separately, according to the class shares.
    chunks_per_client = {cid: [] for cid in ids}
    for class_value in sorted(int(v) for v in np.unique(labels)):
        positions = rng.permutation(np.flatnonzero(labels == class_value))
        cut_points = (np.cumsum(shares[class_value])[:-1] * len(positions)).astype(int)
        for cid, chunk in zip(ids, np.split(positions, cut_points)):
            chunks_per_client[cid].append(chunk)

    result = {}
    for cid in ids:
        rows = rng.permutation(np.concatenate(chunks_per_client[cid]))
        client_labels = labels[rows]
        for class_value in (0, 1):
            if not (client_labels == class_value).any():
                raise DatasetValidationError(
                    f"Client '{cid}' would receive no records of class {class_value}. "
                    "The dataset is too small for this strategy; use more rows or the 'iid' strategy."
                )
        result[cid] = data.iloc[rows].reset_index(drop=True)

    _ensure_same_columns(result)
    return result


def _ensure_same_columns(frames: dict) -> None:
    """Raise an error if the DataFrames do not all have identical columns in identical order."""
    reference_name, reference_frame = next(iter(frames.items()))
    reference = list(reference_frame.columns)
    for name, frame in frames.items():
        if list(frame.columns) != reference:
            raise DatasetValidationError(
                f"Feature columns of '{name}' differ from those of '{reference_name}'."
            )


# ---------------------------------------------------------------------------
# Saving and loading processed datasets
# ---------------------------------------------------------------------------
def save_processed_dataset(df: pd.DataFrame, file_path) -> Path:
    """Save a DataFrame as CSV (creating the folder if needed) and return the path."""
    if df is None or df.empty:
        raise DatasetValidationError("Refusing to save an empty dataset.")
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_processed_dataset(file_path) -> pd.DataFrame:
    """Load a CSV previously written by save_processed_dataset()."""
    df = clean_column_names(read_csv_file(file_path))
    validate_dataset(df, min_rows=1)
    return df


def get_client_dataset(client_id: str, split: str = "train") -> pd.DataFrame:
    """Return the PRIVATE dataset of one client ('train' or 'test').

    Only code running for that client should call this.
    """
    if client_id not in C.CLIENT_IDS:
        raise ValueError(f"Unknown client_id '{client_id}'. Valid IDs: {C.CLIENT_IDS}")
    if split == "train":
        path = get_client_train_path(client_id)
    elif split == "test":
        path = get_client_test_path(client_id)
    else:
        raise ValueError("split must be 'train' or 'test'.")
    if not path.exists():
        raise FileNotFoundError(
            f"No {split} data for '{client_id}' at {path}. "
            "Run: python -m backend.dataset_manager build --input <csv>"
        )
    return load_processed_dataset(path)


def get_client_arrays(client_id: str, preprocessor: dict, split: str = "train") -> tuple:
    """Return (X, y) arrays for one client, scaled with the SHARED preprocessor.

    X is float32 (n, n_features), y is int64 (n,). Used later by the Flower client.
    """
    return transform_dataset(get_client_dataset(client_id, split), preprocessor)


def get_global_test_dataset() -> pd.DataFrame:
    """Return the held-out global test set used by the server for evaluation."""
    if not GLOBAL_TEST_PATH.exists():
        raise FileNotFoundError(
            f"Global test set not found at {GLOBAL_TEST_PATH}. "
            "Run: python -m backend.dataset_manager build --input <csv>"
        )
    return load_processed_dataset(GLOBAL_TEST_PATH)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def _class_counts(frame: pd.DataFrame, label_column: str) -> dict:
    """Return {'benign': n, 'attack': n} for a DataFrame."""
    encoded = encode_labels(frame[label_column])
    return {"benign": int((encoded == 0).sum()), "attack": int((encoded == 1).sum())}


def build_federated_datasets(
    df: pd.DataFrame,
    strategy: str = C.PARTITION_NON_IID,
    test_size: float = None,
    random_seed: int = None,
    source_name: str = "unknown",
    label_column: str = C.LABEL_COLUMN,
) -> dict:
    """Run the complete data pipeline and write all files. Returns the metadata dictionary.

    Order (prevents data leakage):
      1. validate and clean the full dataset
      2. split into train / test
      3. fit the shared preprocessor on TRAIN only and save it
      4. distribute train and test data to the three organizations
      5. save each client's files separately + the global test set + counts-only metadata
    """
    config = get_preprocessing_config()
    test_size = config["test_size"] if test_size is None else test_size
    seed = RANDOM_SEED if random_seed is None else int(random_seed)
    strategy = normalize_strategy(strategy)
    ensure_directories()

    validate_dataset(df, label_column, require_both_classes=True)
    cleaned, cleaning_report = clean_dataset_with_report(df, label_column)
    validate_dataset(cleaned, label_column, require_both_classes=True)

    train_df, test_df = split_dataset(cleaned, test_size, seed, label_column)

    preprocessor = fit_preprocessor(train_df, label_column)  # TRAIN data only
    save_preprocessor(preprocessor)

    client_train = distribute_dataset_to_clients(train_df, strategy, random_seed=seed, label_column=label_column)
    client_test = distribute_dataset_to_clients(test_df, strategy, random_seed=seed, label_column=label_column)
    _ensure_same_columns({**{f"{k}/train": v for k, v in client_train.items()},
                          **{f"{k}/test": v for k, v in client_test.items()}})

    clients_info = {}
    for cid in C.CLIENT_IDS:
        save_processed_dataset(client_train[cid], get_client_train_path(cid))
        save_processed_dataset(client_test[cid], get_client_test_path(cid))
        clients_info[cid] = {
            "display_name": C.CLIENT_DISPLAY_NAMES[cid],
            "train_rows": int(len(client_train[cid])),
            "test_rows": int(len(client_test[cid])),
            "train_classes": _class_counts(client_train[cid], label_column),
            "test_classes": _class_counts(client_test[cid], label_column),
        }

    save_processed_dataset(test_df, GLOBAL_TEST_PATH)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_name": source_name,
        "strategy": strategy,
        "random_seed": seed,
        "test_size": test_size,
        "label_column": label_column,
        "num_features": len(preprocessor["feature_names"]),
        "feature_names": list(preprocessor["feature_names"]),
        "cleaning_report": cleaning_report,
        "global_test_rows": int(len(test_df)),
        "global_test_classes": _class_counts(test_df, label_column),
        "clients": clients_info,
    }
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    logger.info("Client datasets written to data/clients/<client_id>/")
    return metadata


def get_dataset_info() -> dict:
    """Return information about the currently prepared datasets (for the dashboard)."""
    if not METADATA_PATH.exists():
        return {"prepared": False}
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        info = json.load(file)
    info["prepared"] = True
    return info


def verify_client_datasets(client_ids: list = None) -> dict:
    """Check the prepared files. Returns {'ok': bool, 'problems': [...], 'clients': {...}}.

    Checks: all client files exist, have identical columns in identical order,
    contain both classes, match the saved preprocessor's feature list, and no
    client-style train/test files exist in central folders (a file-name check).
    """
    ids = list(client_ids) if client_ids else list(C.CLIENT_IDS)
    problems = []
    clients_info = {}
    reference_columns = None
    label_column = C.LABEL_COLUMN

    for cid in ids:
        info = {}
        for split in ("train", "test"):
            try:
                frame = get_client_dataset(cid, split)
            except (FileNotFoundError, DatasetValidationError, ValueError) as exc:
                problems.append(str(exc))
                continue
            columns = list(frame.columns)
            if reference_columns is None:
                reference_columns = columns
            elif columns != reference_columns:
                problems.append(f"{cid} {split}: columns differ from the first client file.")
            try:
                counts = _class_counts(frame, label_column)
            except (KeyError, DatasetValidationError) as exc:
                problems.append(f"{cid} {split}: {exc}")
                continue
            info[f"{split}_rows"] = int(len(frame))
            info[f"{split}_benign"] = counts["benign"]
            info[f"{split}_attack"] = counts["attack"]
            if counts["benign"] == 0 or counts["attack"] == 0:
                problems.append(f"{cid} {split}: one class is missing.")
        clients_info[cid] = info

    num_features = None
    try:
        preprocessor = load_preprocessor()
        num_features = len(preprocessor["feature_names"])
        label_column = preprocessor["label_column"]
        if reference_columns is not None:
            client_features = [c for c in reference_columns if c != label_column]
            if client_features != list(preprocessor["feature_names"]):
                problems.append("Client feature columns do not match the saved preprocessor's feature list.")
    except (FileNotFoundError, DatasetValidationError) as exc:
        problems.append(str(exc))

    forbidden_names = {C.CLIENT_TRAIN_FILENAME, C.CLIENT_TEST_FILENAME}
    for central_dir in (PROCESSED_DATA_DIR, MODEL_DIR):
        if central_dir.exists():
            for path in central_dir.rglob("*"):
                if path.is_file() and path.name in forbidden_names:
                    problems.append(f"Client-style data file found in a central folder: {path}")

    return {"ok": not problems, "problems": problems, "clients": clients_info, "num_features": num_features}


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def _print_build_report(metadata: dict) -> None:
    """Print the result of build_federated_datasets()."""
    report = metadata["cleaning_report"]
    print("\nCleaning report")
    print("---------------")
    print(f"Rows before cleaning            : {report['rows_before']:,}")
    print(f"Removed (missing label)         : {report['rows_removed_missing_label']:,}")
    print(f"Removed (missing/infinite value): {report['rows_removed_invalid_values']:,}")
    print(f"Removed (duplicates)            : {report['rows_removed_duplicates']:,}")
    print(f"Rows after cleaning             : {report['rows_after']:,}")
    if report["dropped_identifier_columns"]:
        print(f"Identifier columns excluded     : {', '.join(report['dropped_identifier_columns'])}")

    print(f"\nStrategy: {metadata['strategy']} | seed: {metadata['random_seed']} | "
          f"features: {metadata['num_features']} | source: {metadata['source_name']}")
    print("\nClient datasets (private, stored under data/clients/<client_id>/)")
    header = f"{'Client':<16}{'Train rows':>11}{'Train attack %':>16}{'Test rows':>11}{'Test attack %':>15}"
    print(header)
    print("-" * len(header))
    for cid in C.CLIENT_IDS:
        info = metadata["clients"][cid]
        tr, te = info["train_classes"], info["test_classes"]
        tr_pct = 100.0 * tr["attack"] / max(info["train_rows"], 1)
        te_pct = 100.0 * te["attack"] / max(info["test_rows"], 1)
        print(f"{info['display_name']:<16}{info['train_rows']:>11,}{tr_pct:>15.1f}%{info['test_rows']:>11,}{te_pct:>14.1f}%")
    print(f"\nGlobal test set (evaluation only): {metadata['global_test_rows']:,} rows")


def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success, 1 on error."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="FedShield dataset manager")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="clean, split and distribute a dataset to the 3 organizations")
    build.add_argument("--input", required=True, help="path of the dataset CSV")
    build.add_argument("--strategy", default=C.PARTITION_NON_IID,
                       choices=["iid", "balanced", "non_iid"], help="distribution strategy")
    build.add_argument("--seed", type=int, default=RANDOM_SEED, help="random seed")
    build.add_argument("--test-size", type=float, default=None, help="test fraction (default from settings)")
    build.add_argument("--source-name", default=None, help="label stored in the metadata (default: file name)")

    sub.add_parser("verify", help="check the prepared client datasets")

    summary = sub.add_parser("summary", help="print the summary of a dataset CSV")
    summary.add_argument("--input", required=True, help="path of the dataset CSV")

    args = parser.parse_args(argv)

    try:
        if args.command == "summary":
            df = load_dataset(args.input)
            print(format_dataset_summary(get_dataset_summary(df), f"Summary of {Path(args.input).name}"))
            return 0

        if args.command == "build":
            df = load_dataset(args.input)
            print(format_dataset_summary(get_dataset_summary(df), "Input dataset (before cleaning)"))
            metadata = build_federated_datasets(
                df, strategy=args.strategy, test_size=args.test_size, random_seed=args.seed,
                source_name=args.source_name or Path(args.input).stem,
            )
            _print_build_report(metadata)
            print("\nDone. Run 'python -m backend.dataset_manager verify' to check the files.")
            return 0

        if args.command == "verify":
            result = verify_client_datasets()
            for cid, info in result["clients"].items():
                print(f"{cid}: {info}")
            print(f"Features in preprocessor: {result['num_features']}")
            if result["ok"]:
                print("VERIFY OK: identical feature columns/order for all clients, both classes present, "
                      "no client-style files in central folders.")
                return 0
            print("VERIFY FAILED:")
            for problem in result["problems"]:
                print(f"  - {problem}")
            return 1
    except (FileNotFoundError, DatasetValidationError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())