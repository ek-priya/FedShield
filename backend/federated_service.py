"""
FedShield - backend/federated_service.py

Federated learning service: runs and reads Phase 5/6 experiments. It starts Flower ONLY through the Phase 6
experiment_manager.run_experiment() (server + three client processes). Nothing here averages weights.

EXECUTION: start_federated_training() is SYNCHRONOUS and blocks until the run ends (minutes on real data). The
Phase 6 code has no progress callback, so none is offered; the UI should show a spinner. One run at a time per
Python process (a second call raises BusyError). Streamlit sessions in OTHER processes are not coordinated.

READING (no Flower import, so the dashboard stays fast): experiments come from the SQLite mirror (Phase 7) and the
experiment.json files of Phase 6.

Functions (raise ServiceError subclasses):
  start_federated_training(dataset="current", prepare=False, strategy=None, rounds=None, local_epochs=None,
        batch_size=None, learning_rate=None, seed=None, validation_fraction=None, min_successful_clients=None,
        use_pos_weight=None, threshold=0.5, promote=True, deep_check=True, client_tests=False, name=None,
        confirm_overwrite=False) -> dict      (training failure is reported in the result: success=False)
  get_federated_readiness(dataset="current", deep_check=False) -> dict
  get_experiment_history(status=None, limit=None) -> list[dict]
  get_experiment_details(experiment_id) -> dict
  get_experiment_status(experiment_id) -> dict
  get_experiment_rounds(experiment_id) -> list[dict]             round 0 = untrained global model
  get_experiment_final_evaluation(experiment_id) -> dict
  get_global_model_path(experiment_id) -> {"experiment_id","path","exists"}
  get_latest_experiment(status=None) -> dict | None
  import_existing_experiments() -> {"imported": [...], "errors": {...}}
  is_training_running() -> bool
Privacy: only configuration, counts and scalar metrics are returned; no traffic rows exist in these records.
"""

import json
import logging
import threading
from pathlib import Path
from typing import Optional

from backend import experiment_store as es
from backend import model_service
from backend.service_common import (BusyError, InvalidInputError, NotFoundError, UnavailableError, guarded,
                                    public_message, relative_path, require_choice, require_int, require_number,
                                    to_jsonable)
from config import constants as C
from config.settings import PROJECT_ROOT, REPORT_DIR

logger = logging.getLogger(__name__)

EXPERIMENT_DIR = REPORT_DIR / "experiments"
DATASET_CHOICES = ("current", "synthetic", "cicids2017")
STRATEGY_CHOICES = ("iid", "balanced", "non_iid")
_TRAINING_LOCK = threading.Lock()
_FINAL_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def is_training_running() -> bool:
    """True while start_federated_training() is running in THIS Python process."""
    return _TRAINING_LOCK.locked()


def _experiment_runner():
    from federated_learning.experiment_manager import run_experiment     # imports Flower + PyTorch
    return run_experiment


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _read_experiment_json(experiment_id: str) -> Optional[dict]:
    path = Path(EXPERIMENT_DIR) / experiment_id / "experiment.json"
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _final_from_row(row: dict) -> Optional[dict]:
    if row["status"] != C.RUN_STATUS_COMPLETED:
        return None
    return {"accuracy": row["final_accuracy"], "precision": row["final_precision"], "recall": row["final_recall"],
            "f1": row["final_f1_score"], "roc_auc": row["final_roc_auc"]}


def _summary_from_row(row: dict) -> dict:
    unfinished = row["status"] in ("created", C.RUN_STATUS_RUNNING)
    return {
        "experiment_id": row["experiment_id"], "status": row["status"], "dataset_name": row["dataset_name"],
        "model_name": row["model_name"], "aggregation_strategy": row["aggregation_strategy"],
        "total_rounds": row["total_rounds"], "rounds_completed": row["rounds_completed"],
        "local_epochs": row["local_epochs"], "batch_size": row["batch_size"], "learning_rate": row["learning_rate"],
        "random_seed": row["random_seed"], "created_at": row["created_at"], "started_at": row["started_at"],
        "completed_at": row["completed_at"], "final_metrics": _final_from_row(row),
        "global_model_path": row["global_model_path"], "error": row["error_message"],
        "is_incomplete": unfinished, "possibly_interrupted": unfinished and not is_training_running(),
    }


def _summary_from_record(record: dict) -> dict:
    config, dataset = record.get("training_config") or {}, record.get("dataset") or {}
    metrics = ((record.get("final_evaluation") or {}).get("metrics") or {}) \
        if record.get("status") == C.RUN_STATUS_COMPLETED else {}
    unfinished = record.get("status") in ("created", C.RUN_STATUS_RUNNING)
    return {
        "experiment_id": record.get("experiment_id"), "status": record.get("status"),
        "dataset_name": dataset.get("source_name") or dataset.get("selection"), "model_name": C.MODEL_MLP,
        "aggregation_strategy": config.get("strategy", C.STRATEGY_FEDAVG), "total_rounds": record.get("rounds_requested"),
        "rounds_completed": record.get("rounds_completed", 0), "local_epochs": config.get("local_epochs"),
        "batch_size": config.get("batch_size"), "learning_rate": config.get("learning_rate"),
        "random_seed": config.get("random_seed"), "created_at": record.get("created_at"),
        "started_at": record.get("started_at"), "completed_at": record.get("completed_at"),
        "final_metrics": {k: metrics.get(k) for k in _FINAL_KEYS} if metrics else None,
        "global_model_path": (record.get("model") or {}).get("path"), "error": record.get("error"),
        "is_incomplete": unfinished, "possibly_interrupted": unfinished and not is_training_running(),
    }


def _rounds_from_record(record: dict) -> list:
    return [{"round_number": r.get("round"), "aggregated": r.get("aggregated"), "num_clients_fit": r.get("clients_fit"),
             "total_training_examples": r.get("total_training_examples"), "global_accuracy": r.get("accuracy"),
             "global_loss": r.get("loss"), "global_precision": r.get("precision"), "global_recall": r.get("recall"),
             "global_f1_score": r.get("f1")} for r in (record.get("rounds_table") or [])]


def _load(experiment_id: str) -> tuple:
    """Return (summary, db_row, json_record); NotFoundError if the experiment is in neither place."""
    row = es.get_experiment_record(experiment_id)                       # also validates the id format
    record = _read_experiment_json(experiment_id)
    if row is None and record is None:
        raise NotFoundError(f"Experiment '{experiment_id}' was not found.")
    return (_summary_from_row(row) if row else _summary_from_record(record)), row, record


@guarded
def get_experiment_history(status: Optional[str] = None, limit: Optional[int] = None) -> list:
    """Return summaries of saved experiments, newest first."""
    if limit is not None:
        limit = require_int(limit, "limit", 1)
    return to_jsonable([_summary_from_row(r) for r in es.list_experiment_records(status=status, limit=limit)])


@guarded
def get_latest_experiment(status: Optional[str] = None) -> Optional[dict]:
    """Return the newest experiment summary (optionally with a given status) or None."""
    rows = get_experiment_history(status=status, limit=1)
    return rows[0] if rows else None


@guarded
def get_experiment_rounds(experiment_id: str) -> list:
    """Return the stored per-round global metrics (round 0 = untrained initial model)."""
    _, row, record = _load(experiment_id)
    rounds = es.get_training_rounds(experiment_id) if row else []
    if not rounds and record:
        rounds = _rounds_from_record(record)
    return to_jsonable(rounds)


@guarded
def get_experiment_final_evaluation(experiment_id: str) -> dict:
    """Return the final evaluation of the saved global model (full metrics when the experiment file exists)."""
    summary, _, record = _load(experiment_id)
    evaluation = (record or {}).get("final_evaluation")
    if evaluation:
        return to_jsonable({"available": True, "experiment_id": experiment_id, "threshold": evaluation.get("threshold"),
                            "summary": evaluation.get("summary"), "metrics": evaluation.get("metrics"),
                            "dataset": evaluation.get("dataset"),
                            "consistency_with_training_history": evaluation.get("consistency_with_training_history"),
                            "client_test_metrics": evaluation.get("client_test_metrics")})
    if summary["final_metrics"]:
        return {"available": True, "experiment_id": experiment_id, "summary": summary["final_metrics"], "metrics": None}
    return {"available": False, "experiment_id": experiment_id, "status": summary["status"],
            "reason": "This experiment has no final evaluation (not completed, or it failed)."}


@guarded
def get_experiment_details(experiment_id: str) -> dict:
    """Return everything stored about one experiment (summary, config, rounds, client table, final evaluation)."""
    summary, row, record = _load(experiment_id)
    record = record or {}
    return to_jsonable({
        "summary": summary, "phase": record.get("phase"), "failed_phase": record.get("failed_phase"),
        "configuration": record.get("training_config") or {}, "dataset": record.get("dataset") or {},
        "preflight_validation": record.get("validation"), "num_clients": record.get("num_clients"),
        "rounds": get_experiment_rounds(experiment_id), "client_table": record.get("client_table") or [],
        "final_evaluation": get_experiment_final_evaluation(experiment_id),
        "model": record.get("model"), "warnings": record.get("warnings") or [],
        "run_logs": record.get("run_logs") or {}, "data_sources": {"database": row is not None, "file": bool(record)},
    })


@guarded
def get_experiment_status(experiment_id: str) -> dict:
    """Return the status of one experiment (including whether it may have been interrupted)."""
    summary, _, record = _load(experiment_id)
    return {"experiment_id": experiment_id, "status": summary["status"], "phase": (record or {}).get("phase"),
            "rounds_requested": summary["total_rounds"], "rounds_completed": summary["rounds_completed"],
            "finished": summary["status"] in (C.RUN_STATUS_COMPLETED, C.RUN_STATUS_FAILED),
            "training_in_progress_in_this_process": is_training_running(),
            "possibly_interrupted": summary["possibly_interrupted"], "error": summary["error"],
            "updated_at": (record or {}).get("updated_at")}


@guarded
def get_global_model_path(experiment_id: str) -> dict:
    """Return the experiment's global model path (relative to the project) and whether the file exists."""
    summary, _, _ = _load(experiment_id)
    stored = summary["global_model_path"]
    if not stored:
        return {"experiment_id": experiment_id, "path": None, "exists": False}
    path = Path(stored) if Path(stored).is_absolute() else PROJECT_ROOT / stored
    return {"experiment_id": experiment_id, "path": relative_path(stored), "exists": path.is_file()}


@guarded
def import_existing_experiments() -> dict:
    """Load experiment.json files created before the database existed (idempotent)."""
    return to_jsonable(es.import_experiment_files(EXPERIMENT_DIR))


# ---------------------------------------------------------------------------
# Starting training
# ---------------------------------------------------------------------------
@guarded
def get_federated_readiness(dataset: str = "current", deep_check: bool = False) -> dict:
    """Run the Phase 6 preflight checks. Returns {'ok', 'problems', 'commands', 'clients', 'flower'}."""
    require_choice(dataset, "dataset", DATASET_CHOICES)
    try:
        from federated_learning.experiment_manager import run_preflight_checks
    except ImportError as exc:
        raise UnavailableError("Federated training needs Flower and PyTorch. Run: pip install -r requirements.txt") from exc
    result = run_preflight_checks(dataset, deep_check)
    flower = result["flower"]
    return to_jsonable({
        "ok": result["ok"], "problems": result["problems"], "commands": result["commands"],
        "clients": result["validation"]["clients"], "input_dim": result["validation"].get("input_dim"),
        "partition_strategy": result["readiness"].get("partition_strategy"),
        "source_name": result["readiness"].get("source_name"),
        "flower": {"version": flower["version"], "expected_version": flower["expected_version"], "api_ok": flower["api_ok"]},
    })


@guarded
def start_federated_training(
    dataset: str = "current", prepare: bool = False, strategy: Optional[str] = None, rounds: Optional[int] = None,
    local_epochs: Optional[int] = None, batch_size: Optional[int] = None, learning_rate: Optional[float] = None,
    seed: Optional[int] = None, validation_fraction: Optional[float] = None,
    min_successful_clients: Optional[int] = None, use_pos_weight: Optional[bool] = None, threshold: float = 0.5,
    promote: bool = True, deep_check: bool = True, client_tests: bool = False, name: Optional[str] = None,
    confirm_overwrite: bool = False,
) -> dict:
    """Run a complete federated experiment (SYNCHRONOUS). A failed training returns success=False (no exception).

    Invalid arguments raise InvalidInputError before anything starts. prepare=True rebuilds data/clients/* and
    needs confirm_overwrite=True. Omitted options use the project defaults of Phase 5/6.
    """
    require_choice(dataset, "dataset", DATASET_CHOICES)
    if strategy is not None:
        require_choice(strategy, "strategy", STRATEGY_CHOICES)
    if prepare and not confirm_overwrite:
        raise InvalidInputError("prepare=True rebuilds data/clients/* and the shared preprocessor. "
                                "Pass confirm_overwrite=True to continue.")
    if prepare and dataset == "current":
        raise InvalidInputError("prepare=True needs dataset='synthetic' or 'cicids2017'.")
    options = {
        "num_rounds": None if rounds is None else require_int(rounds, "rounds", 1, 1000),
        "local_epochs": None if local_epochs is None else require_int(local_epochs, "local_epochs", 1, 1000),
        "batch_size": None if batch_size is None else require_int(batch_size, "batch_size", 1, 1_000_000),
        "learning_rate": None if learning_rate is None else require_number(learning_rate, "learning_rate", low=0.0, low_open=True),
        "random_seed": None if seed is None else require_int(seed, "seed", 0),
        "validation_fraction": None if validation_fraction is None else require_number(
            validation_fraction, "validation_fraction", low=0.0, high=0.5, low_open=True, high_open=True),
        "min_successful_clients": None if min_successful_clients is None else require_int(
            min_successful_clients, "min_successful_clients", 1, 3),
        "use_pos_weight": None if use_pos_weight is None else bool(use_pos_weight),
    }
    thr = require_number(threshold, "threshold", low=0.0, high=1.0, low_open=True, high_open=True)

    try:
        runner = _experiment_runner()
    except ImportError as exc:
        raise UnavailableError("Federated training needs Flower and PyTorch. Run: pip install -r requirements.txt") from exc
    if not _TRAINING_LOCK.acquire(blocking=False):
        raise BusyError("A federated training run is already in progress in this application.")
    try:
        record = runner(dataset=dataset, prepare=prepare, strategy=strategy, threshold=thr, promote=promote,
                        deep_check=deep_check, client_tests=client_tests, show_progress=False, name=name, **options)
    finally:
        _TRAINING_LOCK.release()
        model_service.clear_model_cache()

    status = record.get("status")
    final = ((record.get("final_evaluation") or {}).get("metrics") or {}) if status == C.RUN_STATUS_COMPLETED else {}
    dataset_info = record.get("dataset") or {}
    return to_jsonable({
        "success": status == C.RUN_STATUS_COMPLETED, "experiment_id": record.get("experiment_id"), "status": status,
        "error": public_message(record["error"]) if record.get("error") else None,
        "rounds_requested": record.get("rounds_requested"), "rounds_completed": record.get("rounds_completed"),
        "duration_seconds": record.get("duration_seconds"),
        "dataset": {"selection": dataset_info.get("selection"), "source_name": dataset_info.get("source_name"),
                    "partition_strategy": dataset_info.get("partition_strategy")},
        "final_metrics": {k: final.get(k) for k in _FINAL_KEYS} if final else None,
        "global_model_path": (record.get("model") or {}).get("path"), "warnings": record.get("warnings") or [],
        "next_step": "Call get_experiment_details(experiment_id) for round-wise metrics.",
    })