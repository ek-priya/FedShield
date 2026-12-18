"""
FedShield - scripts/prepare_dataset.py

Prepares downloaded CICIDS2017 CSV file(s) for FedShield.

What it does
  1. reads one or more CSV files (or every CSV inside a folder)
  2. cleans column names and labels
  3. converts labels to 0 (BENIGN) / 1 (any recognised attack)
  4. removes invalid rows (missing label, missing/infinite values, duplicates)
  5. prints the class distribution before and after cleaning
  6. saves one cleaned CSV (default folder: data/processed/)

This script does NOT download anything. Get CICIDS2017 yourself from the
official source (see data/README.md).

Usage (from the FedShield folder):
    python scripts\\prepare_dataset.py
    python scripts\\prepare_dataset.py --input data\\raw\\cicids2017
    python scripts\\prepare_dataset.py --input data\\raw\\cicids2017\\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
    python scripts\\prepare_dataset.py --input data\\raw\\cicids2017 --max-rows 200000
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from backend.dataset_manager import read_csv_file  # noqa: E402
from backend.preprocessing import (  # noqa: E402
    DatasetValidationError,
    clean_column_names,
    clean_dataset_with_report,
    find_identifier_columns,
    find_label_column,
)
from config import constants as C  # noqa: E402
from config.settings import CICIDS_RAW_DIR, PROCESSED_DATA_DIR, RANDOM_SEED  # noqa: E402

DEFAULT_OUTPUT_NAME = "cicids2017_all_files_prepared.csv"


def label_to_binary(raw_label):
    """Return 0 for BENIGN, 1 for a recognised CICIDS2017 attack label, None otherwise.

    Recognised attacks come from config.constants.RAW_LABEL_TO_FAMILY plus every
    label starting with 'Web Attack'. Comparison ignores case and spaces.
    """
    text = str(raw_label).strip().lower()
    key = text.replace(" ", "")
    if key == "benign":
        return 0
    if text.startswith("web attack") or key in C.RAW_LABEL_TO_FAMILY:
        return 1
    return None


def find_input_files(input_paths) -> list:
    """Return the list of CSV files from the given files/folders (default: data/raw/cicids2017)."""
    if not input_paths:
        input_paths = [str(CICIDS_RAW_DIR)]
    files = []
    for item in input_paths:
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(f"Input not found: {path}")
        if path.is_dir():
            files.extend(sorted(path.glob("*.csv")))
        else:
            files.append(path)
    if not files:
        raise FileNotFoundError(
            "No CSV files found. Place the CICIDS2017 CSV files in data\\raw\\cicids2017 "
            "or pass --input with a file or folder path."
        )
    return files


def _print_binary_distribution(title: str, labels: pd.Series) -> None:
    """Print how many BENIGN (0) and ATTACK (1) rows there are."""
    total = len(labels)
    benign = int((labels == 0).sum())
    attack = int((labels == 1).sum())
    print(f"\n{title}")
    print("-" * len(title))
    for name, count in (("BENIGN (0)", benign), ("ATTACK (1)", attack)):
        percent = 100.0 * count / total if total else 0.0
        print(f"  {name:<12}{count:>12,}  ({percent:.2f}%)")
    print(f"  {'Total':<12}{total:>12,}")


def prepare_cicids(input_paths, output_dir, output_name=None, max_rows=None, seed=RANDOM_SEED) -> Path:
    """Run the whole preparation and return the path of the saved CSV."""
    files = find_input_files(input_paths)
    print(f"Reading {len(files)} file(s)...")

    frames = []
    reference_columns = None
    for path in files:
        print(f"  - {path.name}")
        frame = clean_column_names(read_csv_file(path))
        if reference_columns is None:
            reference_columns = set(frame.columns)
        elif set(frame.columns) != reference_columns:
            difference = sorted(reference_columns.symmetric_difference(set(frame.columns)))
            raise DatasetValidationError(
                f"'{path.name}' has different columns than the first file. Differences: {difference[:8]}"
            )
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    del frames

    label_col = find_label_column(data, C.LABEL_COLUMN)
    if label_col != C.LABEL_COLUMN:
        data = data.rename(columns={label_col: C.LABEL_COLUMN})
    label = C.LABEL_COLUMN

    # ---- Before cleaning: original label counts -----------------------------
    raw_text = data[label].astype(str).str.strip()
    print(f"\nRecords read: {len(data):,}")
    print("\nOriginal label distribution (before cleaning)")
    print("---------------------------------------------")
    for value, count in raw_text.value_counts().items():
        print(f"  {ascii(value):<40}{count:>12,}")

    identifiers = find_identifier_columns(data)
    if identifiers:
        print(f"\nIdentifier columns that will be excluded: {identifiers}")

    # ---- Labels -> 0 / 1 -----------------------------------------------------
    mapping = {value: label_to_binary(value) for value in raw_text.unique()}
    binary = raw_text.map(mapping)  # NaN for unrecognised labels
    unrecognized = sorted(v for v, b in mapping.items() if b is None)
    keep = binary.notna()
    if unrecognized:
        print(f"\nWARNING: removing {int((~keep).sum()):,} row(s) with unrecognised or missing labels: "
              f"{[ascii(v) for v in unrecognized]}")
    if not keep.any():
        raise DatasetValidationError("No row has a recognised CICIDS2017 label (BENIGN or a known attack).")
    data = data.loc[keep].copy()
    data[label] = binary.loc[keep].astype("int64").to_numpy()
    _print_binary_distribution("Binary distribution before cleaning", data[label])

    # ---- Clean values ---------------------------------------------------------
    cleaned, report = clean_dataset_with_report(data, label)
    del data
    print("\nCleaning report")
    print("---------------")
    print(f"  Rows before                          : {report['rows_before']:,}")
    print(f"  Rows with infinite values (removed)  : {report['rows_with_infinite_values']:,}")
    print(f"  Removed (missing or infinite values) : {report['rows_removed_invalid_values']:,}")
    print(f"  Removed (exact duplicates)           : {report['rows_removed_duplicates']:,}")
    print(f"  Rows after                           : {report['rows_after']:,}")

    # ---- Optional stratified down-sampling -------------------------------------
    if max_rows and len(cleaned) > max_rows:
        fraction = max_rows / len(cleaned)
        parts = []
        for _, group in cleaned.groupby(label, sort=True):
            n_keep = max(1, int(round(len(group) * fraction)))
            parts.append(group.sample(n=n_keep, random_state=seed))
        cleaned = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        print(f"\nDown-sampled to {len(cleaned):,} rows (--max-rows {max_rows:,}), class ratio kept, seed {seed}.")

    _print_binary_distribution("Binary distribution after cleaning", cleaned[label])
    if cleaned[label].nunique() < 2:
        print("\nWARNING: only one class is present. FedShield needs BENIGN and ATTACK rows; "
              "include several day-files (Monday alone is all benign).")

    # ---- Save ---------------------------------------------------------------------
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_name is None:
        output_name = DEFAULT_OUTPUT_NAME if len(files) > 1 else f"{files[0].stem}_prepared.csv"
    output_path = output_dir / output_name
    cleaned.to_csv(output_path, index=False)
    return output_path


def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success, 1 on error."""
    parser = argparse.ArgumentParser(description="Prepare CICIDS2017 CSV file(s) for FedShield.")
    parser.add_argument("--input", nargs="+", default=None,
                        help="CSV file(s) or a folder (default: data\\raw\\cicids2017)")
    parser.add_argument("--output-dir", default=str(PROCESSED_DATA_DIR),
                        help="folder for the cleaned CSV (default: data\\processed)")
    parser.add_argument("--output-name", default=None, help="name of the cleaned CSV file")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="optional: keep at most this many rows (stratified), useful on low-memory PCs")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="random seed for down-sampling")
    args = parser.parse_args(argv)

    try:
        output_path = prepare_cicids(args.input, args.output_dir, args.output_name, args.max_rows, args.seed)
    except (FileNotFoundError, DatasetValidationError, ValueError, OSError, MemoryError) as exc:
        print(f"\nERROR: {exc}")
        return 1

    print(f"\nSUCCESS: cleaned dataset saved to {output_path}")
    print("Next step:")
    print(f"  python -m backend.dataset_manager build --input \"{output_path}\" --source-name cicids2017")
    return 0


if __name__ == "__main__":
    sys.exit(main())