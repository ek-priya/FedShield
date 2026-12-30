"""
FedShield - backend/experiment_store.py

Database operations for federated EXPERIMENTS and their per-round metrics, plus
sync_experiment_record(), the bridge from the Phase 6 experiment.json record to SQLite.

How Phase 6 uses it
-------------------
federated_learning/experiment_manager.save_experiment() calls sync_experiment_record(record) after
writing experiment.json. The record always holds the full state, so the sync is an idempotent
UPSERT: the experiments row and the training_rounds rows are inserted the first time and updated
later, never duplicated. Every number comes from the record, i.e. from the real Flower history and
the real final evaluation; nothing is computed or invented here.

Round 0 = the untrained initial global model (evaluated on the held-out test set). Rounds 1..N are
the federated rounds. `aggregated` is 0 when a round was skipped (global model unchanged).

Only configuration, counts and scalar metrics are stored. No traffic rows, no client data.
"""

import argparse
import json
import math
import re
import sys
from numbers import Integral, Real
from pathlib import Path
from typing import Optional

from backend.database import (
    EXPERIMENT_STATUSES,
    DatabaseError,
    DatabaseIntegrityError,
    execute_query,
    fetch_all,
    fetch_one,
    transaction,
    utc_now,
)
from config import constants as C
from config.settings import REPORT_DIR

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_EPSILON = 1e-9

_INT_MINIMUM = {"total_rounds": 1, "rounds_completed": 0, "local_epochs": 1, "batch_size": 1, "random_seed": 0}
_METRIC_FIELDS = ("final_accuracy", "final_precision", "final_recall", "final_f1_score", "final_roc_auc")
_TEXT_LIMITS = {"dataset_name": 200, "model_name": 100, "aggregation_strategy": 50, "global_model_path": 500,
                "started_at": 40, "completed_at": 40, "error_message": 4000}
_REQUIRED_TEXT = ("dataset_name", "model_name", "aggregation_strategy")
_ROUND_COLUMNS = ("aggregated", "num_clients_fit", "total_training_examples", "global_accuracy",
                  "global_loss", "global_precision", "global_recall", "global_f1_score")


class ExperimentStoreError(ValueError):
    """Raised for invalid experiment data or invalid state changes."""


class ExperimentNotFoundError(ExperimentStoreError):
    """Raised when an experiment ID is not in the database."""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _check_experiment_id(experiment_id) -> str:
    if not isinstance(experiment_id, str) or not _ID_PATTERN.match(experiment_id):
        raise ExperimentStoreError(f"Invalid experiment id {experiment_id!r} (use 1-64 letters, digits, '_' or '-').")
    return experiment_id


def _metric(value, name: str, upper: Optional[float] = 1.0) -> Optional[float]:
    """Return a float in [0, upper] (None if value is None or not a finite number)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ExperimentStoreError(f"{name} must be a number or None (got {value!r}).")
    number = float(value)
    if not math.isfinite(number):
        return None                      # "could not be computed" is stored as NULL
    if number < -_EPSILON or (upper is not None and number > upper + _EPSILON):
        raise ExperimentStoreError(f"{name}={number} is outside the allowed range 0..{upper}.")
    number = max(number, 0.0)
    return number if upper is None else min(number, upper)


def _validate_field(name: str, value):
    """Validate one experiments column value and return the clean value."""
    if name == "status":
        text = value.strip().lower() if isinstance(value, str) else ""
        if text not in EXPERIMENT_STATUSES:
            raise ExperimentStoreError(f"Invalid experiment status {value!r}. Allowed: {list(EXPERIMENT_STATUSES)}")
        return text
    if name in _INT_MINIMUM:
        if value is None:
            if name == "rounds_completed":
                raise ExperimentStoreError("rounds_completed cannot be None.")
            return None
        if isinstance(value, bool) or not isinstance(value, Integral) or value < _INT_MINIMUM[name]:
            raise ExperimentStoreError(f"{name} must be an integer >= {_INT_MINIMUM[name]} (got {value!r}).")
        return int(value)
    if name == "learning_rate":
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or value <= 0:
            raise ExperimentStoreError(f"learning_rate must be a number > 0 (got {value!r}).")
        return float(value)
    if name in _METRIC_FIELDS:
        return _metric(value, name)
    if name in _TEXT_LIMITS:
        if value is None:
            if name in _REQUIRED_TEXT:
                raise ExperimentStoreError(f"{name} is required.")
            return None
        text = str(value).strip()
        if name == "error_message":
            text = text[:_TEXT_LIMITS[name]]
        if not text and name in _REQUIRED_TEXT:
            raise ExperimentStoreError(f"{name} cannot be empty.")
        if len(text) > _TEXT_LIMITS[name]:
            raise ExperimentStoreError(f"{name} is longer than {_TEXT_LIMITS[name]} characters.")
        return text or None
    raise ExperimentStoreError(f"Unknown experiment field '{name}'.")


def _validate_fields(fields: dict) -> dict:
    return {name: _validate_field(name, value) for name, value in fields.items()}


def _round_values(row: dict) -> dict:
    """Validate one round (Phase 6 rounds_table names: round, accuracy, loss, f1, clients_fit, ...)."""
    number = row.get("round")
    if isinstance(number, bool) or not isinstance(number, Integral) or number < 0:
        raise ExperimentStoreError(f"round must be an integer >= 0 (got {number!r}).")

    def count(key: str) -> Optional[int]:
        value = row.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ExperimentStoreError(f"{key} must be an integer >= 0 (got {value!r}).")
        return int(value)

    aggregated = row.get("aggregated")
    return {
        "round_number": int(number),
        "aggregated": None if aggregated is None else int(bool(aggregated)),
        "num_clients_fit": count("clients_fit"),
        "total_training_examples": count("total_training_examples"),
        "global_accuracy": _metric(row.get("accuracy"), "accuracy"),
        "global_loss": _metric(row.get("loss"), "loss", upper=None),
        "global_precision": _metric(row.get("precision"), "precision"),
        "global_recall": _metric(row.get("recall"), "recall"),
        "global_f1_score": _metric(row.get("f1"), "f1"),
    }


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def get_experiment_record(experiment_id: str, *, db_path=None, conn=None) -> Optional[dict]:
    """Return one experiment row (dict) or None."""
    return fetch_one("SELECT * FROM experiments WHERE experiment_id = ?", (_check_experiment_id(experiment_id),),
                     conn=conn, db_path=db_path)


def _require_experiment(experiment_id: str, conn) -> dict:
    row = get_experiment_record(experiment_id, conn=conn)
    if row is None:
        raise ExperimentNotFoundError(f"Experiment '{experiment_id}' does not exist in the database.")
    return row


def register_experiment(experiment_id: str, dataset_name: str, model_name: str = C.MODEL_MLP,
                        aggregation_strategy: str = C.STRATEGY_FEDAVG, *, status: str = "created",
                        created_at: Optional[str] = None, db_path=None, **fields) -> dict:
    """Insert a new experiment (status 'created' by default). Extra keyword fields are the other columns."""
    experiment_id = _check_experiment_id(experiment_id)
    clean = _validate_fields({"dataset_name": dataset_name, "model_name": model_name,
                              "aggregation_strategy": aggregation_strategy, "status": status, **fields})
    columns = ["experiment_id", "created_at", *clean]
    marks = ", ".join("?" for _ in columns)
    try:
        with transaction(db_path) as conn:
            if get_experiment_record(experiment_id, conn=conn) is not None:
                raise ExperimentStoreError(f"Experiment '{experiment_id}' is already registered.")
            execute_query(f"INSERT INTO experiments ({', '.join(columns)}) VALUES ({marks})",   # fixed names
                          (experiment_id, created_at or utc_now(), *clean.values()), conn=conn)
            return get_experiment_record(experiment_id, conn=conn)
    except DatabaseIntegrityError as exc:
        raise ExperimentStoreError(f"The experiment could not be saved: {exc}") from exc


def update_experiment_record(experiment_id: str, *, db_path=None, **fields) -> dict:
    """Update columns of an existing experiment (see _validate_field for the allowed names)."""
    if not fields:
        raise ExperimentStoreError("No fields to update.")
    clean = _validate_fields(fields)
    assignments = ", ".join(f"{name} = ?" for name in clean)                                  # fixed names
    try:
        with transaction(db_path) as conn:
            _require_experiment(experiment_id, conn)
            execute_query(f"UPDATE experiments SET {assignments} WHERE experiment_id = ?",
                          (*clean.values(), experiment_id), conn=conn)
            return get_experiment_record(experiment_id, conn=conn)
    except DatabaseIntegrityError as exc:
        raise ExperimentStoreError(f"The experiment could not be updated: {exc}") from exc


def _finish(experiment_id: str, status: str, fields: dict, db_path) -> dict:
    with transaction(db_path) as conn:
        current = _require_experiment(experiment_id, conn)
        if current["status"] in (C.RUN_STATUS_COMPLETED, C.RUN_STATUS_FAILED):
            raise ExperimentStoreError(f"Experiment '{experiment_id}' is already {current['status']}.")
    return update_experiment_record(experiment_id, db_path=db_path, status=status, **fields)


def complete_experiment_record(experiment_id: str, final_metrics: Optional[dict] = None,
                               global_model_path: Optional[str] = None, rounds_completed: Optional[int] = None,
                               completed_at: Optional[str] = None, *, db_path=None) -> dict:
    """Mark an experiment completed. Call it only after training really finished.

    final_metrics keys (all optional): accuracy, precision, recall, f1, roc_auc.
    """
    metrics = final_metrics or {}
    fields = {"completed_at": completed_at or utc_now(), "global_model_path": global_model_path,
              "final_accuracy": metrics.get("accuracy"), "final_precision": metrics.get("precision"),
              "final_recall": metrics.get("recall"), "final_f1_score": metrics.get("f1"),
              "final_roc_auc": metrics.get("roc_auc")}
    if rounds_completed is not None:
        fields["rounds_completed"] = rounds_completed
    return _finish(experiment_id, C.RUN_STATUS_COMPLETED, fields, db_path)


def fail_experiment_record(experiment_id: str, error_message: str, completed_at: Optional[str] = None,
                           *, db_path=None) -> dict:
    """Mark an experiment failed and store the reason."""
    return _finish(experiment_id, C.RUN_STATUS_FAILED,
                   {"completed_at": completed_at or utc_now(), "error_message": error_message}, db_path)


def list_experiment_records(status: Optional[str] = None, limit: Optional[int] = None, *, db_path=None) -> list:
    """Return experiments, newest first (optionally filtered by status)."""
    sql, params = "SELECT * FROM experiments", []
    if status is not None:
        sql += " WHERE status = ?"
        params.append(_validate_field("status", status))
    sql += " ORDER BY created_at DESC, id DESC"
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1:
            raise ExperimentStoreError("limit must be a positive integer or None.")
        sql += " LIMIT ?"
        params.append(int(limit))
    return fetch_all(sql, params, db_path=db_path)


# ---------------------------------------------------------------------------
# Training rounds
# ---------------------------------------------------------------------------
def save_training_round(experiment_id: str, round_number: int, *, accuracy=None, loss=None, precision=None,
                        recall=None, f1=None, aggregated: Optional[bool] = None, num_clients_fit=None,
                        total_training_examples=None, db_path=None) -> dict:
    """Insert the metrics of one round. A second insert for the same round raises ExperimentStoreError."""
    values = _round_values({"round": round_number, "accuracy": accuracy, "loss": loss, "precision": precision,
                            "recall": recall, "f1": f1, "aggregated": aggregated, "clients_fit": num_clients_fit,
                            "total_training_examples": total_training_examples})
    experiment_id = _check_experiment_id(experiment_id)
    try:
        with transaction(db_path) as conn:
            _require_experiment(experiment_id, conn)
            if fetch_one("SELECT id FROM training_rounds WHERE experiment_id = ? AND round_number = ?",
                         (experiment_id, values["round_number"]), conn=conn):
                raise ExperimentStoreError(
                    f"Round {values['round_number']} of experiment '{experiment_id}' is already recorded.")
            _insert_round(conn, experiment_id, values)
            return fetch_one("SELECT * FROM training_rounds WHERE experiment_id = ? AND round_number = ?",
                             (experiment_id, values["round_number"]), conn=conn)
    except DatabaseIntegrityError as exc:
        raise ExperimentStoreError(f"The round could not be saved: {exc}") from exc


def _insert_round(conn, experiment_id: str, values: dict) -> None:
    columns = ["experiment_id", "round_number", *_ROUND_COLUMNS, "created_at"]
    execute_query(f"INSERT INTO training_rounds ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
                  (experiment_id, values["round_number"], *(values[c] for c in _ROUND_COLUMNS), utc_now()), conn=conn)


def _upsert_round(conn, experiment_id: str, values: dict) -> None:
    columns = ["experiment_id", "round_number", *_ROUND_COLUMNS, "created_at"]
    updates = ", ".join(f"{c} = excluded.{c}" for c in _ROUND_COLUMNS)
    execute_query(
        f"INSERT INTO training_rounds ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)}) "
        f"ON CONFLICT(experiment_id, round_number) DO UPDATE SET {updates}",
        (experiment_id, values["round_number"], *(values[c] for c in _ROUND_COLUMNS), utc_now()), conn=conn)


def get_training_rounds(experiment_id: str, *, db_path=None) -> list:
    """Return the stored rounds of an experiment ordered by round number ([] if none)."""
    rows = fetch_all("SELECT * FROM training_rounds WHERE experiment_id = ? ORDER BY round_number",
                     (_check_experiment_id(experiment_id),), db_path=db_path)
    for row in rows:
        row["aggregated"] = None if row["aggregated"] is None else bool(row["aggregated"])
    return rows


# ---------------------------------------------------------------------------
# Phase 6 bridge
# ---------------------------------------------------------------------------
def _first(*values):
    """Return the first value that is not None."""
    for value in values:
        if value is not None:
            return value
    return None


def _record_to_fields(record: dict) -> dict:
    """Map a Phase 6 experiment record to experiments columns (validated)."""
    dataset = record.get("dataset") or {}
    config = record.get("training_config") or {}
    requested = record.get("requested_config") or {}
    model = record.get("model") or {}
    status = record.get("status")
    final = ((record.get("final_evaluation") or {}).get("metrics") or {}) if status == C.RUN_STATUS_COMPLETED else {}
    return _validate_fields({
        "dataset_name": _first(dataset.get("source_name"), dataset.get("selection"), "unknown"),
        "model_name": C.MODEL_MLP,
        "aggregation_strategy": _first(config.get("strategy"), C.STRATEGY_FEDAVG),
        "total_rounds": _first(record.get("rounds_requested"), requested.get("num_rounds")),
        "rounds_completed": _first(record.get("rounds_completed"), 0),
        "local_epochs": _first(config.get("local_epochs"), requested.get("local_epochs")),
        "batch_size": _first(config.get("batch_size"), requested.get("batch_size")),
        "learning_rate": _first(config.get("learning_rate"), requested.get("learning_rate")),
        "random_seed": _first(config.get("random_seed"), requested.get("random_seed")),
        "started_at": record.get("started_at"),
        "completed_at": record.get("completed_at"),
        "status": status,
        "final_accuracy": final.get("accuracy"),
        "final_precision": final.get("precision"),
        "final_recall": final.get("recall"),
        "final_f1_score": final.get("f1"),
        "final_roc_auc": final.get("roc_auc"),
        "global_model_path": model.get("path"),
        "error_message": record.get("error"),
    })


def sync_experiment_record(record: dict, *, db_path=None) -> dict:
    """Insert or update the experiment (and its rounds) from a Phase 6 record. Idempotent.

    Everything is validated first and written in ONE transaction: either all of it is saved or none.
    Returns {"experiment_id", "rounds_synced"}.
    """
    if not isinstance(record, dict):
        raise ExperimentStoreError("The experiment record must be a dictionary.")
    experiment_id = _check_experiment_id(record.get("experiment_id"))
    fields = _record_to_fields(record)
    created_at = str(record.get("created_at") or utc_now())[:40]
    rounds = [_round_values(r) for r in (record.get("rounds_table") or []) if isinstance(r, dict) and "round" in r]

    columns = ["experiment_id", "created_at", *fields]
    updates = ", ".join(f"{c} = excluded.{c}" for c in fields)
    with transaction(db_path) as conn:
        execute_query(
            f"INSERT INTO experiments ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)}) "
            f"ON CONFLICT(experiment_id) DO UPDATE SET {updates}",
            (experiment_id, created_at, *fields.values()), conn=conn)
        for values in rounds:
            _upsert_round(conn, experiment_id, values)
    return {"experiment_id": experiment_id, "rounds_synced": len(rounds)}


def import_experiment_files(directory=None, *, db_path=None) -> dict:
    """Load existing Phase 6 experiment.json files (reports/experiments/exp_*) into the database.

    Useful for experiments created before Phase 7. Returns {"imported": [ids], "errors": {id: message}}.
    """
    folder = Path(directory) if directory else REPORT_DIR / "experiments"
    imported, errors = [], {}
    files = sorted(folder.glob("exp_*/experiment.json")) if folder.exists() else []
    for file in files:
        try:
            record = json.loads(file.read_text(encoding="utf-8"))
            sync_experiment_record(record, db_path=db_path)
            imported.append(file.parent.name)
        except (OSError, ValueError, DatabaseError) as exc:      # ValueError includes JSON errors
            errors[file.parent.name] = str(exc)
    return {"imported": imported, "errors": errors}


def main(argv=None) -> int:
    """Command line: --import-existing loads old experiment.json files; --list shows stored experiments."""
    parser = argparse.ArgumentParser(prog="python -m backend.experiment_store",
                                     description="FedShield experiment database tools.")
    parser.add_argument("--import-existing", action="store_true", help="import reports/experiments/*/experiment.json")
    parser.add_argument("--list", action="store_true", help="list experiments stored in the database")
    args = parser.parse_args(argv)
    if not (args.import_existing or args.list):
        parser.print_help()
        return 0
    try:
        if args.import_existing:
            result = import_experiment_files()
            print(f"Imported {len(result['imported'])} experiment(s).")
            for name, message in result["errors"].items():
                print(f"  could not import {name}: {message}")
        if args.list:
            rows = list_experiment_records()
            if not rows:
                print("No experiments in the database.")
            for row in rows:
                def pct(value):
                    return "n/a" if value is None else f"{value:.4f}"
                print(f"{row['experiment_id']:<26}{row['status']:<11}{row['dataset_name']:<12}"
                      f"rounds {row['rounds_completed']}/{row['total_rounds']}  "
                      f"acc {pct(row['final_accuracy'])}  F1 {pct(row['final_f1_score'])}")
        return 0
    except (DatabaseError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())