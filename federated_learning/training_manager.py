"""
FedShield - federated_learning/training_manager.py

High-level entry point for federated training (the future Streamlit page calls
run_federated_training()).

HOW IT RUNS ON ONE WINDOWS LAPTOP
---------------------------------
Flower's Ray-based simulation is not installed (requirements.txt pins flwr==1.9.0 without
[simulation]). Instead this module starts FOUR REAL PROCESSES on 127.0.0.1, using Flower's
normal gRPC server/client code:
    python -m federated_learning.server --config <run_config.json>
    python -m federated_learning.client --client-id college_a|college_b|org_c --config <run_config.json>
Each process writes its own log in logs/federated/<run_id>/. Nothing is faked: the clients
really train, and the server really runs Flower's FedAvg.

PRIVACY NOTE
------------
validate_client_datasets() reads, for each client file, only the column NAMES and the LABEL
column (to count BENIGN/ATTACK rows). In this one-laptop simulation the coordinator does that
check; in a real deployment each organization would run the check locally and report counts.
Feature rows are never read here and never sent anywhere.

Command line (from the FedShield folder):
    python -m federated_learning.training_manager --check
    python -m federated_learning.training_manager --rounds 5 --local-epochs 2
    python -m federated_learning.training_manager --summary
    python -m federated_learning.training_manager --verify
"""

import argparse
import importlib.util
import json
import logging
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path

import pandas as pd

from backend.dataset_manager import get_dataset_info, get_global_test_dataset
from backend.preprocessing import (
    DatasetValidationError,
    clean_column_names,
    get_feature_names,
    get_input_dim,
    load_preprocessor,
    transform_dataset,
)
from config import constants as C
from config.settings import (
    GLOBAL_MLP_PATH,
    GLOBAL_TEST_PATH,
    LOG_LEVEL,
    PROJECT_ROOT,
    SCALER_PATH,
    ensure_directories,
    get_client_test_path,
    get_client_train_path,
)
from federated_learning.model_utils import (
    FEDERATED_HISTORY_PATH,
    HISTORY_FILENAME,
    RUN_CONFIG_FILENAME,
    FederatedModelError,
    build_run_config,
    check_model_compatibility,
    evaluate_model_on_arrays,
    get_parameters,
    load_global_model,
    parameters_difference_norm,
    save_run_config,
    validate_run_config,
)
from machine_learning.mlp_model import build_mlp_from_config
from machine_learning.train_mlp import MLPTrainingError, get_mlp_training_config

logger = logging.getLogger(__name__)

MIN_CLIENT_TRAIN_ROWS = 50
MIN_ROWS_PER_CLASS = 5
CLIENT_EXIT_WAIT_SECONDS = 30
ALL_CLIENTS_GONE_GRACE_SECONDS = 60
LOOPBACK_HOSTS = ("0.0.0.0", "::", "[::]", "")


class FederatedTrainingError(RuntimeError):
    """Raised inside this module for expected failures (reported in the result dictionary)."""


# ---------------------------------------------------------------------------
# Flower installation check
# ---------------------------------------------------------------------------
def _pinned_flower_version() -> str:
    """Read the Flower version pinned in requirements.txt (fallback 1.9.0)."""
    try:
        text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        match = re.search(r"^\s*flwr(?:\[[^\]]*\])?\s*==\s*([0-9][^\s#;]*)", text, flags=re.MULTILINE)
        if match:
            return match.group(1)
    except OSError:
        pass
    return "1.9.0"


def check_flower_installation() -> dict:
    """Check that Flower is installed with the pinned version and the API this project uses."""
    info = {"installed": False, "version": None, "expected_version": _pinned_flower_version(),
            "matches_pinned": False, "api_ok": False, "ray_installed": importlib.util.find_spec("ray") is not None,
            "problems": []}
    try:
        info["version"] = importlib_metadata.version("flwr")
        info["installed"] = True
    except importlib_metadata.PackageNotFoundError:
        info["problems"].append("Flower (flwr) is not installed. Run: pip install -r requirements.txt")
        return info
    info["matches_pinned"] = info["version"] == info["expected_version"]
    if not info["matches_pinned"]:
        info["problems"].append(
            f"Installed Flower {info['version']} differs from the pinned {info['expected_version']}. "
            "Run: pip install -r requirements.txt"
        )
    try:
        import flwr as fl
        from flwr.server import ServerConfig, start_server  # noqa: F401
        from flwr.server.strategy import FedAvg  # noqa: F401
        info["api_ok"] = hasattr(fl.client, "NumPyClient") and hasattr(fl.client, "start_client") \
            and hasattr(fl.client.NumPyClient, "to_client")
        if not info["api_ok"]:
            info["problems"].append("This Flower version lacks NumPyClient.to_client()/start_client().")
    except ImportError as exc:
        info["problems"].append(f"Flower could not be imported: {exc}")
    return info


# ---------------------------------------------------------------------------
# Dataset validation
# ---------------------------------------------------------------------------
def validate_client_datasets(client_ids: list = None) -> dict:
    """Check that every client's data is ready and compatible (see the privacy note above).

    Checks: shared preprocessor and global test set exist; each client's train/test file exists;
    identical feature columns in identical order (also equal to the preprocessor's list); label
    values only 0/1 with both classes present; MLP input_dim equals the feature count.
    """
    ids = list(client_ids) if client_ids else list(C.CLIENT_IDS)
    problems, clients = [], {}
    feature_names, label_column, input_dim = None, C.LABEL_COLUMN, None

    if not Path(SCALER_PATH).exists():
        problems.append(f"Shared preprocessor not found: {SCALER_PATH}. "
                        "Run: python -m backend.dataset_manager build --input <csv>")
    else:
        try:
            preprocessor = load_preprocessor()
            feature_names = get_feature_names(preprocessor)
            input_dim = get_input_dim(preprocessor)
            label_column = preprocessor["label_column"]
        except (DatasetValidationError, FileNotFoundError) as exc:
            problems.append(str(exc))
    if not Path(GLOBAL_TEST_PATH).exists():
        problems.append(f"Global test set not found: {GLOBAL_TEST_PATH}.")

    reference = None
    for cid in ids:
        info = {"display_name": C.CLIENT_DISPLAY_NAMES.get(cid, cid)}
        clients[cid] = info
        train_path = get_client_train_path(cid)
        if not Path(train_path).exists():
            problems.append(f"{cid}: training file not found: {train_path}")
            continue
        if not Path(get_client_test_path(cid)).exists():
            problems.append(f"{cid}: test file not found: {get_client_test_path(cid)}")
        try:
            header = clean_column_names(pd.read_csv(train_path, nrows=0))
            columns = [c for c in header.columns if c != label_column]
            if label_column not in header.columns:
                problems.append(f"{cid}: label column '{label_column}' is missing.")
                continue
            labels = pd.read_csv(train_path, usecols=lambda name: str(name).strip() == label_column).iloc[:, 0]
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            problems.append(f"{cid}: could not read {Path(train_path).name}: {exc}")
            continue

        values = pd.to_numeric(labels, errors="coerce")
        if values.isna().any() or not values.isin([0, 1]).all():
            problems.append(f"{cid}: labels must be 0 (BENIGN) or 1 (ATTACK) only.")
            continue
        benign, attack = int((values == 0).sum()), int((values == 1).sum())
        info.update({"train_rows": benign + attack, "benign": benign, "attack": attack,
                     "num_features": len(columns)})
        if benign + attack < MIN_CLIENT_TRAIN_ROWS or min(benign, attack) < MIN_ROWS_PER_CLASS:
            problems.append(f"{cid}: too little data ({benign} benign, {attack} attack); need >= "
                            f"{MIN_CLIENT_TRAIN_ROWS} rows and >= {MIN_ROWS_PER_CLASS} per class.")
        if reference is None:
            reference = columns
        elif columns != reference:
            problems.append(f"{cid}: feature columns or their order differ from the first client's.")
        if feature_names is not None and columns != feature_names:
            problems.append(f"{cid}: feature columns/order differ from the shared preprocessor's feature list.")
        if input_dim is not None and len(columns) != input_dim:
            problems.append(f"{cid}: {len(columns)} features but the MLP input dimension is {input_dim}.")

    dataset_info = get_dataset_info()
    return {
        "ok": not problems,
        "problems": problems,
        "clients": clients,
        "num_features": input_dim,
        "input_dim": input_dim,
        "identical_feature_order": bool(reference is not None and not any("differ" in p for p in problems)),
        "partition_strategy": dataset_info.get("strategy") if dataset_info.get("prepared") else None,
        "source_name": dataset_info.get("source_name") if dataset_info.get("prepared") else None,
    }


# ---------------------------------------------------------------------------
# Processes
# ---------------------------------------------------------------------------
@dataclass
class ManagedProcess:
    """A started child process with its log file."""
    name: str
    process: subprocess.Popen
    log_path: Path
    log_handle: object


def _launch_process(name: str, module: str, args: list, log_path: Path) -> ManagedProcess:
    """Start `python -m <module> <args>` from the project root, writing output to log_path."""
    env = os.environ.copy()
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "GRPC_VERBOSITY": "ERROR",
                "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
    handle = open(log_path, "wb")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    process = subprocess.Popen([sys.executable, "-m", module, *args], cwd=str(PROJECT_ROOT), env=env,
                               stdout=handle, stderr=subprocess.STDOUT, creationflags=flags)
    return ManagedProcess(name, process, log_path, handle)


def _stop_process(item: ManagedProcess) -> None:
    """Terminate a process if it is still running, then close its log file."""
    if item.process.poll() is None:
        item.process.terminate()
        try:
            item.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            item.process.kill()
            item.process.wait(timeout=5)
    try:
        item.log_handle.close()
    except OSError:
        pass


def _tail_text(path: Path, lines: int = 12) -> str:
    """Return the last lines of a log file (for error messages)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(log not available)"
    return "\n".join(text.strip().splitlines()[-lines:])


class _LogTail:
    """Prints new complete lines of a log file as they appear."""

    def __init__(self, path: Path, prefix: str) -> None:
        self.path, self.prefix, self.offset, self.pending = Path(path), prefix, 0, ""

    def print_new(self, final: bool = False) -> None:
        if self.path.exists():
            with open(self.path, "rb") as file:
                file.seek(self.offset)
                data = file.read()
            self.offset += len(data)
            self.pending += data.decode("utf-8", errors="replace")
        parts = self.pending.split("\n")
        self.pending = "" if final else parts.pop()
        for line in parts:
            if line.strip():
                print(f"{self.prefix}{line.rstrip()}", flush=True)


def _split_address(address: str) -> tuple:
    host, _, port = address.rpartition(":")
    return host, int(port)


def choose_server_address(requested: str) -> tuple:
    """Return (address, note). Uses the requested port if free, otherwise a free port on the same host."""
    host, port = _split_address(requested)
    bind_host = "127.0.0.1" if host in LOOPBACK_HOSTS else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((bind_host, port))
            return requested, None
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((bind_host, 0))
        new_port = probe.getsockname()[1]
    return f"{host}:{new_port}", f"Port {port} is busy; using port {new_port} instead."


def _wait_for_server_port(address: str, server: ManagedProcess, timeout: float) -> None:
    host, port = _split_address(address)
    connect_host = "127.0.0.1" if host in LOOPBACK_HOSTS else host
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.process.poll() is not None:
            raise FederatedTrainingError(
                f"The server stopped before it was ready (exit code {server.process.returncode}):\n"
                f"{_tail_text(server.log_path)}")
        try:
            with socket.create_connection((connect_host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.5)
    raise FederatedTrainingError(f"The server did not open {address} within {timeout:.0f} s. "
                                 f"Log: {server.log_path}")


def _monitor(server: ManagedProcess, clients: list, total_timeout: float, show_progress: bool) -> None:
    """Wait for the server to finish, printing its progress; detect timeouts and dead clients."""
    tail = _LogTail(server.log_path, "  ") if show_progress else None
    deadline = time.monotonic() + total_timeout
    all_gone_since = None
    while server.process.poll() is None:
        if tail:
            tail.print_new()
        if all(c.process.poll() is not None for c in clients):
            all_gone_since = all_gone_since or time.monotonic()
            if time.monotonic() - all_gone_since > ALL_CLIENTS_GONE_GRACE_SECONDS:
                raise FederatedTrainingError("All clients stopped but the server did not finish.")
        if time.monotonic() > deadline:
            raise FederatedTrainingError(f"Federated training exceeded {total_timeout:.0f} s and was stopped.")
        time.sleep(1.0)
    if tail:
        tail.print_new(final=True)


# ---------------------------------------------------------------------------
# History access
# ---------------------------------------------------------------------------
def load_federated_history(path=None):
    """Return the saved history document (default: models/global/federated_history.json) or None."""
    target = Path(path) if path else FEDERATED_HISTORY_PATH
    if not target.exists():
        return None
    try:
        with open(target, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def get_federated_training_summary(source=None) -> dict:
    """Return a dashboard-friendly summary.

    `source` may be None (latest successful history), a path, a history dict or the result of
    run_federated_training(). Keys: available, status, rounds_table (one row per round: global
    test-set metrics + aggregation info), client_table (one row per client per round), summary.
    """
    if isinstance(source, dict):
        document = source.get("history") if "history" in source and "rounds" not in source else source
    else:
        document = load_federated_history(source)
    if not document or "rounds" not in document:
        return {"available": False, "status": None, "rounds_table": [], "client_table": [], "summary": {}}

    rounds_table, client_table = [], []
    initial = document.get("initial_server_evaluation") or {}
    if initial:
        rounds_table.append({"round": 0, "aggregated": None, **{k: initial.get(k) for k in (
            "accuracy", "precision", "recall", "f1", "loss", "roc_auc",
            "false_positive_rate", "false_negative_rate")}})
    for entry in document["rounds"]:
        server = entry.get("server_evaluation") or {}
        rounds_table.append({
            "round": entry["round"], "aggregated": entry["aggregated"],
            "clients_fit": entry["num_clients_fit"], "total_training_examples": entry["total_training_examples"],
            "global_update_l2_norm": entry["global_update_l2_norm"],
            "fedavg_check_max_abs_diff": entry["fedavg_check_max_abs_diff"],
            **{k: server.get(k) for k in ("accuracy", "precision", "recall", "f1", "loss", "roc_auc",
                                           "false_positive_rate", "false_negative_rate")},
        })
        evaluation = {row["client_id"]: row for row in entry.get("clients_evaluate", [])}
        for row in entry.get("clients_fit", []):
            local = evaluation.get(row["client_id"], {})
            client_table.append({
                "round": entry["round"], "client_id": row["client_id"],
                "display_name": C.CLIENT_DISPLAY_NAMES.get(row["client_id"], row["client_id"]),
                "num_examples": row["num_examples"], "aggregation_weight": row["aggregation_weight"],
                "train_loss": row.get("train_loss"), "update_l2_norm": row.get("update_l2_norm"),
                "validation_loss": local.get("loss"), "validation_accuracy": local.get("accuracy"),
                "validation_f1": local.get("f1"),
            })
    return {"available": True, "status": document.get("status"), "run_id": document.get("run_id"),
            "error": document.get("error"), "rounds_table": rounds_table, "client_table": client_table,
            "summary": document.get("summary", {}), "dataset": document.get("dataset", {}),
            "model": document.get("model", {}), "warnings": document.get("warnings", [])}


# ---------------------------------------------------------------------------
# The main workflow
# ---------------------------------------------------------------------------
def run_federated_training(
    num_rounds: int = None, local_epochs: int = None, batch_size: int = None, learning_rate: float = None,
    hidden_dims=None, dropout: float = None, random_seed: int = None, validation_fraction: float = None,
    min_successful_clients: int = None, use_pos_weight: bool = None, weight_decay: float = None,
    server_address: str = None, round_timeout_seconds: float = None, connect_timeout_seconds: float = None,
    model_path: str = None, show_progress: bool = True,
) -> dict:
    """Run complete federated training (server + three clients) and return a structured result.

    Expected failures (data not prepared, Flower missing, a crashed process, ...) do not raise:
    the result has status 'failed' and an 'error' text. Invalid option values raise ValueError.

    Result keys: status, run_id, error, warnings, config, server_address, run_dir, logs,
    exit_codes, flower, dataset_validation, model_path, history_path, history, summary,
    duration_seconds.
    """
    started = time.monotonic()
    result = {"status": C.RUN_STATUS_FAILED, "run_id": None, "error": None, "warnings": [], "config": None,
              "server_address": None, "run_dir": None, "logs": {}, "exit_codes": {}, "flower": None,
              "dataset_validation": None, "model_path": None, "history_path": None, "history": None,
              "summary": None, "duration_seconds": None}
    processes = []
    try:
        ensure_directories()
        result["flower"] = check_flower_installation()
        if result["flower"]["problems"]:
            raise FederatedTrainingError("; ".join(result["flower"]["problems"]))

        validation = validate_client_datasets()
        result["dataset_validation"] = validation
        if not validation["ok"]:
            raise FederatedTrainingError("The client datasets are not ready:\n  - " + "\n  - ".join(validation["problems"]))

        overrides = {"num_rounds": num_rounds, "local_epochs": local_epochs, "batch_size": batch_size,
                     "learning_rate": learning_rate, "hidden_dims": hidden_dims, "dropout": dropout,
                     "random_seed": random_seed, "validation_fraction": validation_fraction,
                     "min_successful_clients": min_successful_clients, "use_pos_weight": use_pos_weight,
                     "weight_decay": weight_decay, "server_address": server_address,
                     "round_timeout_seconds": round_timeout_seconds,
                     "connect_timeout_seconds": connect_timeout_seconds, "model_path": model_path}
        config = build_run_config({k: v for k, v in overrides.items() if v is not None})
        get_mlp_training_config({"epochs": config["local_epochs"], "batch_size": config["batch_size"],
                                 "learning_rate": config["learning_rate"], "weight_decay": config["weight_decay"],
                                 "use_pos_weight": config["use_pos_weight"], "random_seed": config["random_seed"]})
        address, note = choose_server_address(config["server_address"])
        if note:
            result["warnings"].append(note)
        config["server_address"] = address
        config = validate_run_config(config)

        run_dir = Path(config["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = save_run_config(config, run_dir / RUN_CONFIG_FILENAME)
        result.update({"config": config, "run_id": config["run_id"], "server_address": address,
                       "run_dir": str(run_dir)})

        if show_progress:
            print(f"FedShield federated training | run {config['run_id']} | {config['num_rounds']} rounds | "
                  f"{config['local_epochs']} local epochs | server {address}")
            print(f"Partition: {validation['partition_strategy']} | features: {validation['input_dim']} | "
                  f"logs: {run_dir}")
            for cid, info in validation["clients"].items():
                print(f"  {info['display_name']:<16} {info['train_rows']:>9,} local training rows "
                      f"(kept inside its own process)")

        server = _launch_process("server", "federated_learning.server", ["--config", str(config_path)],
                                 run_dir / "server.log")
        processes.append(server)
        _wait_for_server_port(address, server, config["connect_timeout_seconds"] + 60)

        clients = []
        for cid in config["client_ids"]:
            clients.append(_launch_process(cid, "federated_learning.client",
                                           ["--client-id", cid, "--config", str(config_path)],
                                           run_dir / f"client_{cid}.log"))
        processes.extend(clients)

        total_timeout = config["connect_timeout_seconds"] + 600 + config["num_rounds"] * 2 * config["round_timeout_seconds"]
        _monitor(server, clients, total_timeout, show_progress)

        deadline = time.monotonic() + CLIENT_EXIT_WAIT_SECONDS
        for item in clients:
            while item.process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.5)
    except (FederatedTrainingError, FederatedModelError, MLPTrainingError, DatasetValidationError,
            FileNotFoundError, OSError) as exc:
        result["error"] = str(exc)
    except ValueError as exc:
        raise ValueError(f"Invalid federated training option: {exc}") from exc
    finally:
        for item in processes:
            _stop_process(item)
        for item in processes:
            result["exit_codes"][item.name] = item.process.returncode
            result["logs"][item.name] = str(item.log_path)

    # Read what the server wrote.
    if result["run_dir"]:
        document = load_federated_history(Path(result["run_dir"]) / HISTORY_FILENAME)
        if document is not None:
            result["history"] = document
            result["summary"] = document.get("summary")
            result["warnings"].extend(document.get("warnings", []))
            if document.get("status") == C.RUN_STATUS_COMPLETED and result["error"] is None:
                result["status"] = C.RUN_STATUS_COMPLETED
                result["model_path"] = document.get("model_path")
                result["history_path"] = str(config["history_path"])
            elif result["error"] is None:
                result["error"] = document.get("error") or "The server reported a failed run."
        elif result["error"] is None:
            server_log = result["logs"].get("server")
            result["error"] = "The server produced no history file." + \
                (f"\n{_tail_text(Path(server_log))}" if server_log else "")
    bad = {name: code for name, code in result["exit_codes"].items() if code not in (0, None)}
    if bad and result["status"] == C.RUN_STATUS_COMPLETED:
        result["warnings"].append(f"Some processes exited with an error code: {bad} (see their logs).")
    result["duration_seconds"] = round(time.monotonic() - started, 2)
    return result


def format_training_report(result: dict) -> str:
    """Return a readable report for a run_federated_training() result."""
    lines = ["", "=" * 70, f"FEDERATED TRAINING RESULT: {result['status'].upper()}", "=" * 70]
    if result.get("error"):
        lines.append(f"ERROR: {result['error']}")
    summary = get_federated_training_summary(result)
    if summary["available"]:
        lines.append(f"{'round':>5} {'agg':>4} {'accuracy':>9} {'precision':>10} {'recall':>8} {'F1':>8} "
                     f"{'loss':>8} {'global move (L2)':>17}")
        for row in summary["rounds_table"]:
            def f(key):
                return "n/a" if row.get(key) is None else f"{row[key]:.4f}"
            lines.append(f"{row['round']:>5} {str(row.get('aggregated')):>4} {f('accuracy'):>9} {f('precision'):>10} "
                         f"{f('recall'):>8} {f('f1'):>8} {f('loss'):>8} {f('global_update_l2_norm'):>17}")
        lines.append("(round 0 = untrained initial global model; metrics are on the shared held-out test set)")
    if result.get("model_path"):
        lines.append(f"Global model : {result['model_path']}")
        lines.append(f"History      : {result['history_path']}")
    lines.append(f"Run folder   : {result.get('run_dir')}  (logs: {sorted(result['logs'])})")
    lines.append(f"Exit codes   : {result['exit_codes']} | duration {result['duration_seconds']} s")
    lines.extend(f"WARNING: {w}" for w in result.get("warnings", []))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Verification of saved outputs (real checks on the files your run produced)
# ---------------------------------------------------------------------------
def verify_training_outputs(model_path=None, history_path=None) -> dict:
    """Check the saved history and global model. Returns {'ok': bool, 'checks': [...]}."""
    checks = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    document = load_federated_history(history_path)
    add("history file exists and can be read", document is not None, str(history_path or FEDERATED_HISTORY_PATH))
    if document is None:
        return {"ok": False, "checks": checks}

    config = document.get("run_config", {})
    rounds = document.get("rounds", [])
    aggregated = [r for r in rounds if r.get("aggregated")]
    minimum = config.get("min_successful_clients", 1)
    add("run status is 'completed'", document.get("status") == C.RUN_STATUS_COMPLETED, str(document.get("status")))
    add("history contains real rounds", len(aggregated) >= 1, f"{len(aggregated)} aggregated of {len(rounds)} recorded")
    add("rounds are recorded in order", [r["round"] for r in rounds] == sorted(r["round"] for r in rounds))
    add("every aggregated round used enough clients",
        all(r["num_clients_fit"] >= minimum for r in aggregated), f"minimum {minimum}")
    add("all configured clients took part in every aggregated round",
        all(r["num_clients_fit"] == len(config.get("client_ids", [])) for r in aggregated),
        f"clients per round: {[r['num_clients_fit'] for r in aggregated]}")
    add("each client reported a positive training-sample count",
        all(c["num_examples"] > 0 for r in aggregated for c in r["clients_fit"]))
    add("aggregation weights sum to 1 in every round",
        all(abs(sum(c["aggregation_weight"] for c in r["clients_fit"]) - 1.0) < 1e-6 for r in aggregated))
    add("global model changed in every aggregated round (L2 move > 0)",
        all((r["global_update_l2_norm"] or 0) > 0 for r in aggregated),
        f"{[round(r['global_update_l2_norm'], 5) for r in aggregated if r['global_update_l2_norm'] is not None]}")
    add("Flower FedAvg result equals an independent sample-weighted average (max abs diff <= 1e-5)",
        all(r["fedavg_check_max_abs_diff"] is not None and r["fedavg_check_max_abs_diff"] <= 1e-5 for r in aggregated),
        f"largest difference {max((r['fedavg_check_max_abs_diff'] or 0) for r in aggregated):.2e}" if aggregated else "")
    add("server-side evaluation recorded for the initial model and every round",
        document.get("initial_server_evaluation") is not None and all(r.get("server_evaluation") for r in rounds))

    try:
        path = model_path or config.get("model_path") or str(GLOBAL_MLP_PATH)
        model, metadata = load_global_model(path)
        add("global model loads from disk", True, str(path))
    except (FileNotFoundError, FederatedModelError) as exc:
        add("global model loads from disk", False, str(exc))
        return {"ok": False, "checks": checks}

    try:
        preprocessor = load_preprocessor()
        features = get_feature_names(preprocessor)
        check_model_compatibility(model, features, metadata)
        add("model input size and feature names/order match the shared preprocessor", True,
            f"{len(features)} features")
        shapes = [list(p.shape) for p in get_parameters(model)]
        add("exported parameter shapes match the saved metadata", shapes == metadata["parameter_shapes"])
        fresh = build_mlp_from_config(metadata["architecture"], seed=config.get("random_seed"))
        moved = parameters_difference_norm(get_parameters(fresh), get_parameters(model))
        add("final model differs from the initial (untrained) model", moved > 0, f"L2 distance {moved:.4f}")
        if rounds and rounds[-1].get("server_evaluation"):
            X, y = transform_dataset(get_global_test_dataset(), preprocessor)
            metrics = evaluate_model_on_arrays(model, X, y, config.get("threshold", 0.5))
            recorded = rounds[-1]["server_evaluation"]["accuracy"]
            add("reloaded model reproduces the last recorded server-side accuracy",
                abs(metrics["accuracy"] - recorded) < 1e-6, f"reloaded {metrics['accuracy']:.6f} vs recorded {recorded:.6f}")
    except (FederatedModelError, DatasetValidationError, FileNotFoundError, KeyError, ValueError) as exc:
        add("model/preprocessor consistency checks", False, str(exc))
    return {"ok": all(c["passed"] for c in checks), "checks": checks}


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def _print_checks(rows: list) -> None:
    for row in rows:
        detail = f"  ({row['detail']})" if row["detail"] else ""
        print(f"[{'PASS' if row['passed'] else 'FAIL'}] {row['check']}{detail}")


def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success."""
    logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO), format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m federated_learning.training_manager",
                                     description="Run FedShield federated training (Flower + FedAvg).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check Flower and the three client datasets only")
    mode.add_argument("--summary", action="store_true", help="print the summary of the last successful run")
    mode.add_argument("--verify", action="store_true", help="verify the saved global model and history")
    parser.add_argument("--rounds", type=int, default=None, help="federated rounds (default from settings)")
    parser.add_argument("--local-epochs", type=int, default=None, help="local epochs per round (default from settings)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--hidden-dims", default=None, help="e.g. 128,64,32")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=None, help="local validation share (default 0.1)")
    parser.add_argument("--min-successful-clients", type=int, default=None, help="default 2")
    parser.add_argument("--no-pos-weight", action="store_true", help="do not weight classes in the local loss")
    parser.add_argument("--server-address", default=None, help="default from settings (127.0.0.1:8080)")
    parser.add_argument("--model-path", default=None, help="where to save the global model")
    parser.add_argument("--quiet", action="store_true", help="do not stream server progress")
    args = parser.parse_args(argv)

    try:
        if args.check:
            flower = check_flower_installation()
            print(f"Flower: installed={flower['installed']} version={flower['version']} "
                  f"pinned={flower['expected_version']} api_ok={flower['api_ok']} "
                  f"(Ray installed: {flower['ray_installed']}, not required)")
            validation = validate_client_datasets()
            for cid, info in validation["clients"].items():
                print(f"  {cid}: {info}")
            print(f"Input dimension: {validation['input_dim']} | partition: {validation['partition_strategy']} | "
                  f"source: {validation['source_name']}")
            problems = flower["problems"] + validation["problems"]
            if problems:
                print("CHECK FAILED:")
                for problem in problems:
                    print(f"  - {problem}")
                return 1
            print("CHECK OK: Flower is ready and all three clients have identical feature columns/order and valid labels.")
            return 0
        if args.summary:
            summary = get_federated_training_summary()
            if not summary["available"]:
                print("No successful federated run found. Run the training first.")
                return 1
            print(json.dumps({"run_id": summary["run_id"], "status": summary["status"],
                              "summary": summary["summary"]}, indent=2))
            for row in summary["rounds_table"]:
                print(row)
            return 0
        if args.verify:
            outcome = verify_training_outputs()
            _print_checks(outcome["checks"])
            passed = sum(c["passed"] for c in outcome["checks"])
            print(f"\n{passed} of {len(outcome['checks'])} checks passed.")
            return 0 if outcome["ok"] else 1

        hidden = tuple(int(p) for p in args.hidden_dims.split(",")) if args.hidden_dims else None
        result = run_federated_training(
            num_rounds=args.rounds, local_epochs=args.local_epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, hidden_dims=hidden, dropout=args.dropout, random_seed=args.seed,
            validation_fraction=args.validation_fraction, min_successful_clients=args.min_successful_clients,
            use_pos_weight=False if args.no_pos_weight else None, server_address=args.server_address,
            model_path=args.model_path, show_progress=not args.quiet,
        )
        print(format_training_report(result))
        return 0 if result["status"] == C.RUN_STATUS_COMPLETED else 1
    except (ValueError, OSError, FederatedModelError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())