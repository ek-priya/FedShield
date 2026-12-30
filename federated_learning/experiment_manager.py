"""
FedShield - federated_learning/experiment_manager.py

Experiment records + the single integration entry point run_experiment().

Each federated training run becomes an EXPERIMENT with its own folder:
    reports/experiments/<experiment_id>/
        experiment.json                  status, config, round-wise metrics, final evaluation, paths
        federated_history.json           full Phase 5 history (real per-round server/client results)
        final_global_evaluation.json     final evaluation of the saved global model
        final_global_confusion_matrix.png, final_global_training_rounds.png
and its own model:
    models/global/experiments/<experiment_id>/global_mlp.pt (+ global_mlp_metadata.json)

Records are never overwritten: the folder is created with exist_ok=False and every later write goes
only to that experiment's own files. Failed or interrupted experiments are saved with status
"failed" and the reason; an experiment still marked "created"/"running" while nothing is running was
interrupted (for example by a power loss) and is shown as incomplete.

PRIVACY
-------
Records contain only configuration, counts, scalar metrics, parameter-update norms, feature NAMES and
relative file paths. They never contain traffic rows. Basic federated learning is not a complete
privacy guarantee: model updates can still leak information about training data.

THE DEEP DATA CHECK (simulation only)
-------------------------------------
deep_validate_client_data() loads the clients' files one at a time INSIDE the coordinator process to check:
all values finite after preprocessing, validation split sizes, and that no row appears both in a client's
train and test file or in the global test set (data leakage). Only counts are kept. In a real deployment each
organization would run this locally. Use deep_check=False (--no-deep-check) to skip it.

Training itself is delegated to Phase 5 training_manager.run_federated_training() (server + three client
processes). Nothing here talks to Flower directly.
"""

import json
import logging
import math
import os
import platform
import re
import secrets
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from backend.dataset_manager import (
    build_federated_datasets,
    get_client_dataset,
    get_dataset_info,
    get_global_test_dataset,
    load_dataset,
)
from backend.preprocessing import DatasetValidationError, get_feature_names, load_preprocessor, transform_dataset
from backend.experiment_store import sync_experiment_record 
from config import constants as C
from config.settings import (
    CICIDS_RAW_DIR,
    GLOBAL_MLP_PATH,
    GLOBAL_MODEL_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORT_DIR,
    ensure_directories,
)
from federated_learning.client import _split_local_validation   # the exact split the clients use
from federated_learning.evaluation import (
    DEFAULT_THRESHOLD,
    GlobalEvaluationError,
    evaluate_final_global_model,
    verify_saved_evaluation,
)
from federated_learning.training_manager import (
    check_flower_installation,
    get_federated_training_summary,
    run_federated_training,
    validate_client_datasets,
)
from machine_learning.evaluate_model import save_metrics_json
from machine_learning.mlp_utils import get_model_metadata_path
from machine_learning.train_model import (
    DATASET_SHORTCUTS,
    PREPARED_CICIDS2017_FILENAME,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
EXPERIMENT_DIR = REPORT_DIR / "experiments"
EXPERIMENT_MODEL_DIR = GLOBAL_MODEL_DIR / "experiments"
EXPERIMENT_FILENAME = "experiment.json"
HISTORY_COPY_FILENAME = "federated_history.json"
EVALUATION_PREFIX = "final_global"
DEFAULT_VALIDATION_FRACTION = 0.1
DATASET_CHOICES = ("current", "synthetic", "cicids2017")

STATUS_CREATED = "created"
STATUS_RUNNING = C.RUN_STATUS_RUNNING
STATUS_COMPLETED = C.RUN_STATUS_COMPLETED
STATUS_FAILED = C.RUN_STATUS_FAILED

_ID_PATTERN = re.compile(r"^exp_\d{8}_\d{6}_[0-9a-f]{4}$")
_PROTECTED_FIELDS = {"experiment_id", "created_at", "schema_version"}
TRAINING_CONFIG_KEYS = ("strategy", "client_ids", "num_rounds", "local_epochs", "batch_size", "learning_rate",
                        "weight_decay", "use_pos_weight", "hidden_dims", "dropout", "random_seed",
                        "validation_fraction", "min_successful_clients", "threshold")


class ExperimentError(ValueError):
    """Raised for invalid experiment operations or when preflight checks fail."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_project_relative(path):
    """Return a path relative to the project root (forward slashes) when possible, else the text path."""
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return str(path)


def resolve_project_path(text) -> Path:
    """Turn a stored (relative or absolute) path back into a real Path."""
    path = Path(text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _display_path(path) -> str:
    """Path as typed in PowerShell (relative, with backslashes on Windows)."""
    relative = to_project_relative(path)
    return str(Path(relative)) if relative else ""


def _jsonable(value):
    """Convert numpy values / Paths / NaN into plain JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, Path):
        return to_project_relative(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _fmt(value, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.2f}%" if percent else f"{value:.4f}"


def _check_id(experiment_id) -> str:
    if not isinstance(experiment_id, str) or not _ID_PATTERN.match(experiment_id):
        raise ExperimentError(f"Invalid experiment id {experiment_id!r}. Expected something like exp_20260101_120000_ab12.")
    return experiment_id


def get_experiment_dir(experiment_id: str) -> Path:
    """Return reports/experiments/<experiment_id>."""
    return EXPERIMENT_DIR / _check_id(experiment_id)


def get_experiment_model_path(experiment_id: str) -> Path:
    """Return models/global/experiments/<experiment_id>/global_mlp.pt."""
    return EXPERIMENT_MODEL_DIR / _check_id(experiment_id) / C.GLOBAL_MLP_FILENAME


# ---------------------------------------------------------------------------
# Experiment records
# ---------------------------------------------------------------------------
def _sync_database(record: dict) -> None:
    """Mirror the record into SQLite (Phase 7). A database problem must never stop training: log only."""
    try:
        sync_experiment_record(record)
    except Exception as exc:  # noqa: BLE001 - JSON stays the source of truth if the database fails
        logger.warning("Experiment %s could not be saved to the database: %s", record.get("experiment_id"), exc)


def save_experiment(record: dict) -> Path:
    """Write the record to its experiment.json (atomic replace). Returns the file path."""
    experiment_id = _check_id(record.get("experiment_id"))
    directory = get_experiment_dir(experiment_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / EXPERIMENT_FILENAME
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_text(json.dumps(_jsonable(record), indent=2), encoding="utf-8")
        temp.replace(path)
    except (OSError, TypeError, ValueError) as exc:
        temp.unlink(missing_ok=True)
        raise ExperimentError(f"Could not save experiment {experiment_id}: {exc}") from exc
    _sync_database(record)
    return path


def create_experiment(dataset_selection: str = "current", requested_config: dict = None,
                      name: str = None, notes: str = None) -> dict:
    """Create a NEW experiment (unique id + its own folder) and save the initial record."""
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    experiment_id = None
    for _ in range(25):
        candidate = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"
        try:
            (EXPERIMENT_DIR / candidate).mkdir(exist_ok=False)     # never reuse an existing folder
            experiment_id = candidate
            break
        except FileExistsError:
            continue
    if experiment_id is None:
        raise ExperimentError("Could not create a unique experiment folder.")

    now = _now()
    record = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "name": name,
        "notes": notes,
        "status": STATUS_CREATED,
        "phase": "created",
        "created_at": now,
        "updated_at": now,
        "started_at": None,
        "completed_at": None,
        "duration_seconds": None,
        "dataset": {"selection": dataset_selection},
        "requested_config": dict(requested_config or {}),
        "num_clients": None,
        "rounds_requested": None,
        "rounds_completed": 0,
        "training_config": {},
        "rounds_table": [],
        "client_table": [],
        "model": None,
        "final_evaluation": None,
        "warnings": [],
        "error": None,
    }
    save_experiment(record)
    return record


def update_experiment(record: dict, **fields) -> dict:
    """Merge `fields` into the record, refresh updated_at and save. Returns the record."""
    blocked = _PROTECTED_FIELDS & set(fields)
    if blocked:
        raise ExperimentError(f"These fields cannot be changed: {sorted(blocked)}")
    record.update(fields)
    record["updated_at"] = _now()
    save_experiment(record)
    return record


def _duration(record: dict):
    try:
        start = datetime.fromisoformat(record.get("started_at") or record["created_at"])
        return round((datetime.now(timezone.utc) - start).total_seconds(), 2)
    except (KeyError, ValueError, TypeError):
        return None


def complete_experiment(record: dict, **fields) -> dict:
    """Mark the experiment completed (status, completion time, duration) and save."""
    return update_experiment(record, status=STATUS_COMPLETED, phase="done", completed_at=_now(),
                             duration_seconds=_duration(record), error=None, **fields)


def fail_experiment(record: dict, error, phase: str = None, **fields) -> dict:
    """Mark the experiment failed with a reason and save (previous fields are kept)."""
    return update_experiment(record, status=STATUS_FAILED, failed_phase=phase or record.get("phase"),
                             completed_at=_now(), duration_seconds=_duration(record),
                             error=str(error)[:4000], **fields)


def load_experiment(experiment_id: str) -> dict:
    """Load one experiment record (FileNotFoundError / ExperimentError with a clear message)."""
    path = get_experiment_dir(experiment_id) / EXPERIMENT_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"Experiment not found: {experiment_id}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentError(f"Experiment {experiment_id} could not be read ({exc}). "
                              "It may be incomplete or corrupted.") from exc
    if not isinstance(record, dict) or record.get("experiment_id") != experiment_id:
        raise ExperimentError(f"Experiment {experiment_id} has an invalid record.")
    return record


def summarize_experiment(record: dict) -> dict:
    """Return one flat, dashboard-friendly row for an experiment record."""
    final = (record.get("final_evaluation") or {}).get("metrics") or {}
    dataset = record.get("dataset") or {}
    status = record.get("status")
    return {
        "experiment_id": record.get("experiment_id"), "name": record.get("name"), "status": status,
        "phase": record.get("phase"), "incomplete": status not in (STATUS_COMPLETED, STATUS_FAILED),
        "created_at": record.get("created_at"), "completed_at": record.get("completed_at"),
        "duration_seconds": record.get("duration_seconds"), "dataset": dataset.get("selection"),
        "source_name": dataset.get("source_name"), "partition_strategy": dataset.get("partition_strategy"),
        "num_clients": record.get("num_clients"), "rounds_requested": record.get("rounds_requested"),
        "rounds_completed": record.get("rounds_completed"),
        "accuracy": final.get("accuracy"), "precision": final.get("precision"),
        "recall": final.get("recall"), "f1": final.get("f1"),
        "model_path": (record.get("model") or {}).get("path"), "error": record.get("error"),
    }


def list_experiments(status: str = None, limit: int = None) -> list:
    """Return summary rows of saved experiments, newest first. Unreadable ones are listed, not hidden."""
    if not EXPERIMENT_DIR.exists():
        return []
    rows = []
    folders = sorted((d for d in EXPERIMENT_DIR.iterdir() if d.is_dir() and _ID_PATTERN.match(d.name)),
                     key=lambda d: d.name, reverse=True)
    for folder in folders:
        try:
            row = summarize_experiment(load_experiment(folder.name))
        except (FileNotFoundError, ExperimentError) as exc:
            row = {"experiment_id": folder.name, "status": "unreadable", "incomplete": True, "error": str(exc)}
        if status is None or row["status"] == status:
            rows.append(row)
        if limit and len(rows) >= limit:
            break
    return rows


def get_latest_experiment_id(status: str = None):
    """Return the newest experiment id (optionally with a given status) or None."""
    rows = list_experiments(status=status, limit=1)
    return rows[0]["experiment_id"] if rows else None


# ---------------------------------------------------------------------------
# Dataset selection and readiness
# ---------------------------------------------------------------------------
def _source_matches(selection: str, source_name) -> bool:
    text = str(source_name or "").lower()
    if selection == "synthetic":
        return text.startswith("synthetic")
    if selection == "cicids2017":
        return "cicids" in text or text.startswith("friday-workinghours")
    return True


def _build_command(selection: str, strategy: str = C.PARTITION_NON_IID) -> str:
    path = DATASET_SHORTCUTS[selection]
    return (f'python -m backend.dataset_manager build --input "{_display_path(path)}" '
            f"--strategy {strategy} --source-name {selection}")


def _prerequisite_command(selection: str) -> str:
    if selection == "synthetic":
        return "python scripts\\generate_sample_data.py"
    raw_name = PREPARED_CICIDS2017_FILENAME.replace("_prepared.csv", ".csv")
    return f'python scripts\\prepare_dataset.py --input "{_display_path(CICIDS_RAW_DIR / raw_name)}"'


def check_dataset_ready(selection: str) -> dict:
    """Check that the client datasets on disk belong to the selected dataset. Gives exact fix commands."""
    problems, commands = [], []
    info = get_dataset_info()
    prepared = bool(info.get("prepared"))
    if selection == "current":
        if not prepared:
            problems.append("No prepared client datasets were found (data/processed/dataset_metadata.json is missing).")
            commands.append("python -m backend.dataset_manager build --input <csv> --strategy non_iid")
    else:
        path = DATASET_SHORTCUTS[selection]
        if not path.exists():
            problems.append(f"The {selection} dataset file was not found: {_display_path(path)}")
            commands.append(_prerequisite_command(selection))
        if not prepared:
            problems.append("The three client datasets have not been built yet.")
            commands.append(_build_command(selection))
        elif not _source_matches(selection, info.get("source_name")):
            problems.append(f"The client datasets on disk were built from '{info.get('source_name')}', "
                            f"not from the {selection} dataset.")
            commands.append(_build_command(selection))
    return {"ok": not problems, "problems": problems, "commands": commands,
            "source_name": info.get("source_name") if prepared else None,
            "partition_strategy": info.get("strategy") if prepared else None}


def prepare_client_datasets(selection: str, strategy: str = C.PARTITION_NON_IID, random_seed: int = None) -> dict:
    """Run the real Phase 2 pipeline (clean, split, fit shared preprocessor, distribute). OVERWRITES data/clients/*."""
    if selection not in DATASET_SHORTCUTS:
        raise ExperimentError("--prepare needs --dataset synthetic or --dataset cicids2017.")
    path = DATASET_SHORTCUTS[selection]
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {_display_path(path)}. First run: {_prerequisite_command(selection)}")
    frame = load_dataset(path)
    return build_federated_datasets(frame, strategy=strategy, random_seed=random_seed, source_name=selection)


# ---------------------------------------------------------------------------
# Deep data validation and preflight
# ---------------------------------------------------------------------------
def _row_hashes(frame: pd.DataFrame) -> np.ndarray:
    """Hash every row (used only to count duplicates between files; the hashes are not stored)."""
    try:
        frame = frame.astype("float64")
    except (ValueError, TypeError):
        pass
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def deep_validate_client_data(client_ids: list = None, validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
                              random_seed: int = None) -> dict:
    """Per-client data checks (counts only; see the module docstring). Returns {ok, problems, clients}."""
    ids = list(client_ids) if client_ids else list(C.CLIENT_IDS)
    seed = RANDOM_SEED if random_seed is None else int(random_seed)
    try:
        preprocessor = load_preprocessor()
        input_dim = len(get_feature_names(preprocessor))
        global_hashes = _row_hashes(get_global_test_dataset())
    except (FileNotFoundError, ValueError) as exc:
        return {"ok": False, "problems": [f"Deep check could not start: {exc}"], "clients": {}}

    problems, clients = [], {}
    for cid in ids:
        try:
            train = get_client_dataset(cid, "train")
            test = get_client_dataset(cid, "test")
            X, y = transform_dataset(train, preprocessor)                 # raises if a value is not finite
            _, y_fit, _, y_val = _split_local_validation(X, y, validation_fraction, seed)
            train_hashes, test_hashes = _row_hashes(train), _row_hashes(test)
        except (FileNotFoundError, ValueError) as exc:
            problems.append(f"{cid}: {exc}")
            continue
        info = {
            "train_rows": int(len(y)), "fit_rows": int(len(y_fit)), "validation_rows": int(len(y_val)),
            "test_rows": int(len(test)), "num_features": int(X.shape[1]),
            "all_values_finite": bool(np.isfinite(X).all()),
            "labels_binary": bool(np.isin(y, [0, 1]).all()),
            "train_test_overlap_rows": int(np.intersect1d(train_hashes, test_hashes).size),
            "global_test_overlap_rows": int(np.intersect1d(train_hashes, global_hashes).size),
        }
        clients[cid] = info
        del train, test, X
        if info["fit_rows"] + info["validation_rows"] != info["train_rows"]:
            problems.append(f"{cid}: training and validation rows do not add up.")
        if info["num_features"] != input_dim:
            problems.append(f"{cid}: {info['num_features']} features but the model input is {input_dim}.")
        if not info["labels_binary"]:
            problems.append(f"{cid}: labels are not strictly 0/1.")
        if info["train_test_overlap_rows"] or info["global_test_overlap_rows"]:
            problems.append(f"{cid}: LEAKAGE - {info['train_test_overlap_rows']} training rows also appear in its test "
                            f"file and {info['global_test_overlap_rows']} in the global test set.")
    return {"ok": not problems, "problems": problems, "clients": clients}


def run_preflight_checks(dataset: str = "current", deep_check: bool = True,
                         validation_fraction: float = DEFAULT_VALIDATION_FRACTION, random_seed: int = None) -> dict:
    """Run every check that must pass BEFORE training. Returns {ok, problems, commands, ...parts}."""
    readiness = check_dataset_ready(dataset)
    flower = check_flower_installation()
    validation = validate_client_datasets()
    deep = None
    if deep_check and validation["ok"]:
        deep = deep_validate_client_data(validation_fraction=validation_fraction, random_seed=random_seed)

    problems = list(readiness["problems"]) + list(flower["problems"]) + list(validation["problems"])
    if deep is not None:
        problems += deep["problems"]
    unique = list(dict.fromkeys(problems))
    return {"ok": not unique, "problems": unique, "commands": list(dict.fromkeys(readiness["commands"])),
            "readiness": readiness, "flower": flower, "validation": validation, "deep": deep}


def format_preflight(preflight: dict) -> str:
    """Readable text for run_preflight_checks()."""
    lines = []
    validation = preflight["validation"]
    for cid, info in validation["clients"].items():
        if "train_rows" in info:
            lines.append(f"  {info['display_name']:<16} {info['train_rows']:>9,} training rows "
                         f"({info['benign']:,} benign / {info['attack']:,} attack), {info['num_features']} features")
    if preflight["deep"] is not None:
        for cid, info in preflight["deep"]["clients"].items():
            lines.append(f"  deep check {cid:<11} fit {info['fit_rows']:,} + validation {info['validation_rows']:,} rows, "
                         f"finite={info['all_values_finite']}, overlap train/test={info['train_test_overlap_rows']}, "
                         f"train/global-test={info['global_test_overlap_rows']}")
    flower = preflight["flower"]
    lines.append(f"  Flower {flower['version']} (pinned {flower['expected_version']}), API ok: {flower['api_ok']}")
    lines.append(f"  Dataset on disk: source '{preflight['readiness']['source_name']}', "
                 f"partition '{preflight['readiness']['partition_strategy']}', input dimension {validation['input_dim']}")
    if preflight["problems"]:
        lines.append("PROBLEMS:")
        lines.extend(f"  - {p}" for p in preflight["problems"])
        if preflight["commands"]:
            lines.append("Run these commands to fix it (PowerShell, from the FedShield folder):")
            lines.extend(f"  {c}" for c in preflight["commands"])
    else:
        lines.append("PREFLIGHT OK")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Promotion of the newest model
# ---------------------------------------------------------------------------
def promote_global_model(model_path, target_path=None) -> Path:
    """Copy a model (+ metadata) to models/global/global_mlp.pt so other modules use the newest one."""
    source = Path(model_path)
    target = Path(target_path) if target_path else GLOBAL_MLP_PATH
    source_meta, target_meta = get_model_metadata_path(source), get_model_metadata_path(target)
    if source.resolve() == target.resolve():
        return target
    if not source.exists() or not source_meta.exists():
        raise FileNotFoundError(f"Model or metadata missing for promotion: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_model, temp_meta = target.with_name(target.name + ".tmp"), target_meta.with_name(target_meta.name + ".tmp")
    try:
        shutil.copy2(source, temp_model)
        shutil.copy2(source_meta, temp_meta)
        temp_model.replace(target)
        temp_meta.replace(target_meta)
    except OSError:
        temp_model.unlink(missing_ok=True)
        temp_meta.unlink(missing_ok=True)
        raise
    return target


# ---------------------------------------------------------------------------
# The integrated workflow
# ---------------------------------------------------------------------------
def _training_fields(result: dict, experiment_dir: Path) -> dict:
    """Extract the persistent fields of a run_federated_training() result."""
    history = result.get("history") or {}
    config = result.get("config") or {}
    summary = get_federated_training_summary(result)
    fields = {
        "federated_run_id": result.get("run_id"),
        "server_address": result.get("server_address"),
        "rounds_requested": config.get("num_rounds"),
        "rounds_completed": sum(1 for r in history.get("rounds", []) if r.get("aggregated")),
        "training_config": {k: config.get(k) for k in TRAINING_CONFIG_KEYS if k in config},
        "initial_global_evaluation": history.get("initial_server_evaluation"),
        "rounds_table": summary["rounds_table"],
        "client_table": summary["client_table"],
        "run_logs": {name: to_project_relative(path) for name, path in (result.get("logs") or {}).items()},
        "exit_codes": result.get("exit_codes"),
        "federated_duration_seconds": result.get("duration_seconds"),
    }
    if history:
        fields["history_file"] = to_project_relative(save_metrics_json(history, experiment_dir / HISTORY_COPY_FILENAME))
    return fields


def run_experiment(
    dataset: str = "current", prepare: bool = False, strategy: str = None,
    num_rounds: int = None, local_epochs: int = None, batch_size: int = None, learning_rate: float = None,
    random_seed: int = None, validation_fraction: float = None, min_successful_clients: int = None,
    use_pos_weight: bool = None, threshold: float = DEFAULT_THRESHOLD, promote: bool = True,
    deep_check: bool = True, client_tests: bool = False, show_progress: bool = True, name: str = None,
) -> dict:
    """Run the complete workflow and return the experiment record (JSON-serializable).

    dataset: 'current' (whatever is prepared), 'synthetic' or 'cicids2017'.
    prepare=True: first run the real Phase 2 build for the chosen dataset (overwrites data/clients/*).
    Steps: create record -> (prepare) -> preflight checks -> federated training (Phase 5) -> evaluate the
    saved model -> (promote) -> complete record. Any failure is saved as status 'failed' with the reason and
    returned; only Ctrl+C is re-raised (after recording it). Invalid `dataset` raises ValueError first.
    """
    if dataset not in DATASET_CHOICES:
        raise ValueError(f"dataset must be one of {DATASET_CHOICES} (got {dataset!r}).")
    ensure_directories()
    requested = {k: v for k, v in {
        "prepare": prepare, "strategy": strategy, "num_rounds": num_rounds, "local_epochs": local_epochs,
        "batch_size": batch_size, "learning_rate": learning_rate, "random_seed": random_seed,
        "validation_fraction": validation_fraction, "min_successful_clients": min_successful_clients,
        "use_pos_weight": use_pos_weight, "threshold": threshold, "promote": promote,
        "deep_check": deep_check, "client_tests": client_tests}.items() if v is not None}
    record = create_experiment(dataset, requested, name)
    experiment_id = record["experiment_id"]
    experiment_dir = get_experiment_dir(experiment_id)

    try:
        update_experiment(record, status=STATUS_RUNNING, phase="dataset_check", started_at=_now())

        if prepare:
            prepare_client_datasets(dataset, strategy or C.PARTITION_NON_IID, random_seed)

        fraction = DEFAULT_VALIDATION_FRACTION if validation_fraction is None else validation_fraction
        preflight = run_preflight_checks(dataset, deep_check, fraction, random_seed)
        if not preflight["ok"]:
            raise ExperimentError("Preflight checks failed.\n" + format_preflight(preflight))

        validation, info = preflight["validation"], get_dataset_info()
        flower = preflight["flower"]
        update_experiment(
            record, phase="training", num_clients=len(validation["clients"]),
            dataset={
                "selection": dataset, "source_name": info.get("source_name"),
                "partition_strategy": info.get("strategy"), "data_random_seed": info.get("random_seed"),
                "test_size": info.get("test_size"), "num_features": validation["input_dim"],
                "global_test_rows": info.get("global_test_rows"), "prepared_by_this_experiment": bool(prepare),
                "clients": {cid: {k: v for k, v in c.items() if k in ("display_name", "train_rows", "benign", "attack")}
                            for cid, c in validation["clients"].items()},
            },
            validation={"identical_feature_order": validation["identical_feature_order"],
                        "input_dim": validation["input_dim"], "deep_check": preflight["deep"]},
            environment={"python": platform.python_version(), "os": platform.platform(),
                         "flwr": flower["version"], "torch": torch.__version__},
        )

        model_path = get_experiment_model_path(experiment_id)
        result = run_federated_training(
            num_rounds=num_rounds, local_epochs=local_epochs, batch_size=batch_size, learning_rate=learning_rate,
            random_seed=random_seed, validation_fraction=validation_fraction,
            min_successful_clients=min_successful_clients, use_pos_weight=use_pos_weight,
            model_path=str(model_path), show_progress=show_progress,
        )
        update_experiment(record, warnings=list(result.get("warnings", [])), **_training_fields(result, experiment_dir))
        if result["status"] != STATUS_COMPLETED:
            return fail_experiment(record, result.get("error") or "Federated training failed.", phase="training")

        history = result["history"]
        update_experiment(record, phase="evaluation")
        evaluation = evaluate_final_global_model(
            model_path=model_path, threshold=threshold, output_dir=experiment_dir, prefix=EVALUATION_PREFIX,
            history=history, include_client_tests=client_tests,
        )

        warnings = list(record.get("warnings", [])) + list(evaluation["warnings"])
        promoted = None
        if promote:
            try:
                promoted = promote_global_model(model_path)
            except (OSError, ValueError) as exc:
                warnings.append(f"The model could not be copied to {to_project_relative(GLOBAL_MLP_PATH)}: {exc}")
        model_info = history.get("model") or {}
        return complete_experiment(
            record, warnings=warnings, final_evaluation=evaluation,
            model={"path": to_project_relative(model_path),
                   "metadata_path": to_project_relative(get_model_metadata_path(model_path)),
                   "promoted_path": to_project_relative(promoted) if promoted else None,
                   "architecture": model_info.get("architecture"), "num_parameters": model_info.get("num_parameters"),
                   "input_dim": model_info.get("input_dim"), "feature_names": model_info.get("feature_names"),
                   "signature": model_info.get("signature")},
        )
    except KeyboardInterrupt:
        fail_experiment(record, "Interrupted by the user (Ctrl+C).")
        raise
    except (ValueError, OSError) as exc:                    # expected problems: message only
        return fail_experiment(record, f"{exc}")
    except Exception as exc:                                # noqa: BLE001 - unexpected: keep the traceback
        return fail_experiment(record, f"{type(exc).__name__}: {exc}", error_detail=traceback.format_exc()[-3000:])


# ---------------------------------------------------------------------------
# Verification of a saved experiment
# ---------------------------------------------------------------------------
def verify_experiment(experiment_id: str) -> dict:
    """Check a saved experiment against its files and re-evaluate its model. Returns {ok, checks}."""
    checks = []

    def add(name, passed, detail=""):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    record = load_experiment(experiment_id)
    add("experiment record loads", True, experiment_id)
    add("status is 'completed'", record.get("status") == STATUS_COMPLETED, str(record.get("status")))
    if record.get("status") != STATUS_COMPLETED:
        return {"ok": False, "checks": checks}

    history_file = record.get("history_file")
    history = None
    if history_file and resolve_project_path(history_file).exists():
        try:
            history = json.loads(resolve_project_path(history_file).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            history = None
    add("round-wise history file exists and can be read", history is not None, str(history_file))
    if history is not None:
        aggregated = sum(1 for r in history.get("rounds", []) if r.get("aggregated"))
        add("recorded rounds_completed equals aggregated rounds in the history",
            aggregated == record.get("rounds_completed") and aggregated >= 1, f"{aggregated} aggregated")
    add("round table contains real results", any(row.get("accuracy") is not None for row in record.get("rounds_table", [])))

    model = record.get("model") or {}
    model_path = resolve_project_path(model["path"]) if model.get("path") else None
    add("model file exists", bool(model_path and model_path.exists()), str(model.get("path")))
    if not (model_path and model_path.exists()):
        return {"ok": False, "checks": checks}

    info = get_dataset_info()
    expected_source = (record.get("dataset") or {}).get("source_name")
    same_dataset = info.get("prepared") and info.get("source_name") == expected_source
    add("the prepared client datasets on disk are the ones this experiment used", same_dataset,
        f"experiment: '{expected_source}', on disk: '{info.get('source_name')}'. "
        "Re-evaluation needs the same prepared dataset; rebuild it with dataset_manager build if they differ.")
    if not same_dataset:
        return {"ok": False, "checks": checks}

    recorded = (record.get("final_evaluation") or {}).get("metrics")
    add("final evaluation metrics were recorded", bool(recorded))
    if recorded:
        try:
            outcome = verify_saved_evaluation(model_path, recorded, float(record["final_evaluation"]["threshold"]))
            checks.extend(outcome["checks"])
        except (FileNotFoundError, ValueError, OSError) as exc:
            add("re-evaluation of the saved model", False, str(exc))
    return {"ok": all(c["passed"] for c in checks), "checks": checks}


# ---------------------------------------------------------------------------
# Text output
# ---------------------------------------------------------------------------
def format_experiment_list(rows: list) -> str:
    """Readable table of list_experiments() rows."""
    if not rows:
        return "No experiments found yet."
    lines = [f"{'experiment_id':<26}{'status':<11}{'dataset':<12}{'rounds':>8}{'accuracy':>10}{'F1':>9}  note"]
    for row in rows:
        rounds = f"{row.get('rounds_completed')}/{row.get('rounds_requested')}"
        note = "INCOMPLETE (not finished)" if row.get("incomplete") and row["status"] != "unreadable" else \
            (str(row.get("error") or "")[:50])
        lines.append(f"{row['experiment_id']:<26}{str(row['status']):<11}{str(row.get('dataset') or ''):<12}"
                     f"{rounds:>8}{_fmt(row.get('accuracy')):>10}{_fmt(row.get('f1')):>9}  {note}")
    return "\n".join(lines)


def format_experiment_summary(record: dict, include_rounds: bool = True) -> str:
    """Readable summary of one experiment record."""
    dataset, config = record.get("dataset") or {}, record.get("training_config") or {}
    final = (record.get("final_evaluation") or {}).get("metrics") or {}
    lines = ["=" * 70, f"EXPERIMENT {record['experiment_id']} - {str(record.get('status')).upper()}", "=" * 70]
    if record.get("name"):
        lines.append(f"Name             : {record['name']}")
    lines += [
        f"Dataset          : {dataset.get('selection')} (source '{dataset.get('source_name')}', "
        f"partition '{dataset.get('partition_strategy')}', {dataset.get('num_features')} features)",
        f"Clients          : {record.get('num_clients')}",
        f"Rounds           : {record.get('rounds_completed')} aggregated of {record.get('rounds_requested')} requested",
        f"Local training   : epochs {config.get('local_epochs')}, batch {config.get('batch_size')}, "
        f"learning rate {config.get('learning_rate')}, seed {config.get('random_seed')}",
        f"Started / ended  : {record.get('started_at')} / {record.get('completed_at')}",
        f"Duration         : {record.get('duration_seconds')} s",
    ]
    if record.get("status") != STATUS_COMPLETED:
        lines.append(f"Last phase       : {record.get('failed_phase') or record.get('phase')}")
    if include_rounds and record.get("rounds_table"):
        lines += ["", "Round-wise global model metrics (held-out global test set; round 0 = untrained model)",
                  f"{'round':>5} {'agg':>5} {'accuracy':>9} {'precision':>10} {'recall':>8} {'F1':>8} {'loss':>8} {'L2 move':>9}"]
        for row in record["rounds_table"]:
            lines.append(f"{row['round']:>5} {str(row.get('aggregated')):>5} {_fmt(row.get('accuracy')):>9} "
                         f"{_fmt(row.get('precision')):>10} {_fmt(row.get('recall')):>8} {_fmt(row.get('f1')):>8} "
                         f"{_fmt(row.get('loss')):>8} {_fmt(row.get('global_update_l2_norm')):>9}")
    model = record.get("model") or {}
    if model.get("path"):
        lines += ["", f"Global model     : {model['path']}"]
        if model.get("promoted_path"):
            lines.append(f"Copied to        : {model['promoted_path']} (newest model)")
    if final:
        lines += [f"Final evaluation : accuracy {_fmt(final.get('accuracy'), True)}, precision {_fmt(final.get('precision'), True)}, "
                  f"recall {_fmt(final.get('recall'), True)}, F1 {_fmt(final.get('f1'), True)}, "
                  f"ROC-AUC {_fmt(final.get('roc_auc'))}, FPR {_fmt(final.get('false_positive_rate'), True)}, "
                  f"FNR {_fmt(final.get('false_negative_rate'), True)}"]
        consistency = (record.get("final_evaluation") or {}).get("consistency_with_training_history")
        if consistency and consistency.get("compared"):
            lines.append(f"Matches server's last round evaluation: {consistency['matches']}")
    if record.get("history_file"):
        lines.append(f"History file     : {record['history_file']}")
    lines.extend(f"WARNING: {w}" for w in record.get("warnings", []))
    if record.get("error"):
        lines += ["", f"ERROR: {record['error']}"]
    return "\n".join(lines)