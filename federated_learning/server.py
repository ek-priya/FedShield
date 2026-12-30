"""
FedShield - federated_learning/server.py

The central Flower server process.

What it does (python -m federated_learning.server --config <run_config.json>)
  1. loads the SHARED preprocessor (statistics only) and creates the global MLP;
  2. loads the shared held-out evaluation set data/processed/global_test.csv (never used for training);
  3. starts Flower's gRPC server with the FedShield FedAvg strategy;
  4. per round: sends parameters + settings, receives updates + sample counts, aggregates (FedAvg);
  5. saves the final global model and the training history.

This process NEVER reads data/clients/<id>/*. Clients send it only parameters, example counts and
scalar metrics. It listens on the address in the run configuration (default 127.0.0.1 = this PC only).

Failure handling
----------------
* TimeoutClientManager: round 1 waits up to connect_timeout_seconds for all clients; after that
  waits are short, so a client that dropped out does not stall every round.
* Flower's round_timeout stops waiting for a hung client; its result counts as a failure.
* A round with fewer than min_successful_clients usable updates is skipped (model unchanged).
* If NO round was aggregated the run is marked failed and the previous global model is NOT overwritten.
* The history is written to <run_dir>/history.json always, and to models/global/federated_history.json
  only on success, so a failed run never replaces the last good history.
"""

import argparse
import logging
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from flwr.server import ServerConfig, start_server
from flwr.server.client_manager import SimpleClientManager

from backend.dataset_manager import get_dataset_info, get_global_test_dataset
from backend.preprocessing import get_feature_names, load_preprocessor, transform_dataset
from config import constants as C
from config.settings import LOG_LEVEL, ensure_directories
from federated_learning.model_utils import (
    HISTORY_FILENAME,
    FederatedModelError,
    compact_metrics,
    compute_model_signature,
    create_global_model,
    get_parameters,
    load_run_config,
    save_global_model,
    set_parameters,
)
from federated_learning.strategy import (
    FederatedHistoryRecorder,
    build_server_evaluate_fn,
    create_fedavg_strategy,
)
from machine_learning.evaluate_model import save_metrics_json

logger = logging.getLogger(__name__)


class FederatedServerError(RuntimeError):
    """Raised when federated training could not produce a usable global model."""


class TimeoutClientManager(SimpleClientManager):
    """Flower's SimpleClientManager, but with a limit on how long it waits for clients.

    The default waits up to 24 hours for the required number of clients. The first wait uses
    startup_timeout; later waits use the short later_timeout.
    """

    def __init__(self, startup_timeout: float, later_timeout: float = 15.0) -> None:
        super().__init__()
        self.startup_timeout = float(startup_timeout)
        self.later_timeout = float(later_timeout)
        self._first_wait_done = False

    def wait_for(self, num_clients: int, timeout: int = 86400) -> bool:
        limit = self.later_timeout if self._first_wait_done else self.startup_timeout
        connected = super().wait_for(num_clients, timeout=int(min(timeout, limit)))
        self._first_wait_done = True
        return connected


def _plain(value):
    """Convert a value from Flower's History into something JSON-friendly."""
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def _history_to_dict(history) -> dict:
    """Convert Flower's History object into plain lists (round, value)."""
    def pairs(items):
        return [[int(r), _plain(v)] for r, v in items]

    def series(mapping):
        return {str(k): pairs(v) for k, v in mapping.items()}

    return {
        "losses_distributed": pairs(history.losses_distributed),
        "losses_centralized": pairs(history.losses_centralized),
        "metrics_distributed_fit": series(history.metrics_distributed_fit),
        "metrics_distributed": series(history.metrics_distributed),
        "metrics_centralized": series(history.metrics_centralized),
    }


def _dataset_overview(info: dict) -> dict:
    """Counts-only description of how the data was distributed (from Phase 2 metadata)."""
    if not info.get("prepared"):
        return {}
    return {
        "source_name": info.get("source_name"),
        "partition_strategy": info.get("strategy"),
        "random_seed": info.get("random_seed"),
        "num_features": info.get("num_features"),
        "global_test_rows": info.get("global_test_rows"),
        "clients": info.get("clients", {}),
    }


def format_server_summary(document: dict) -> str:
    """Return a readable summary of a history document."""
    summary = document.get("summary") or {}
    lines = ["=" * 70, f"FEDERATED TRAINING - {document['status'].upper()}", "=" * 70,
             f"Run: {document['run_id']} | duration: {document.get('duration_seconds')} s"]
    if document.get("error"):
        lines.append(f"ERROR: {document['error']}")
    lines.append(f"Rounds aggregated: {summary.get('rounds_aggregated')} of {summary.get('rounds_requested')}"
                 f" | skipped: {summary.get('rounds_skipped')}")
    for name in ("initial_global", "final_global"):
        metrics = summary.get(name)
        if metrics:
            lines.append(f"{name:<15}: accuracy {metrics['accuracy']}, F1 {metrics['f1']}, "
                         f"recall {metrics['recall']}, loss {metrics['loss']}")
    for warning in document.get("warnings", []):
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


def run_server(run_config: dict, verbose: bool = True) -> dict:
    """Run federated training as the server. Blocks until training ends. Returns the history document."""
    config = load_run_config(run_config) if isinstance(run_config, (str, Path)) else run_config
    started = time.time()
    run_dir = Path(config["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    document = {
        "schema_version": 1,
        "status": C.RUN_STATUS_FAILED,
        "error": None,
        "run_id": config["run_id"],
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "run_config": config,
        "warnings": [],
    }
    strategy = None
    recorder = FederatedHistoryRecorder(verbose)
    try:
        ensure_directories()
        preprocessor = load_preprocessor()                         # statistics only, no rows
        feature_names = get_feature_names(preprocessor)
        global_model = create_global_model(preprocessor, config["hidden_dims"], config["dropout"],
                                           config["random_seed"])
        signature = compute_model_signature(global_model, feature_names)
        initial_parameters = get_parameters(global_model)

        # Shared evaluation set (central by design, used for evaluation only).
        X_eval, y_eval = transform_dataset(get_global_test_dataset(), preprocessor)
        eval_model = create_global_model(preprocessor, config["hidden_dims"], config["dropout"],
                                         config["random_seed"])
        evaluate_fn = build_server_evaluate_fn(eval_model, X_eval, y_eval, recorder, config["threshold"])
        strategy = create_fedavg_strategy(config, initial_parameters, evaluate_fn, recorder, signature)
        client_manager = TimeoutClientManager(config["connect_timeout_seconds"])

        document["model"] = {
            "architecture": global_model.get_config(),
            "num_parameters": global_model.count_parameters(),
            "input_dim": global_model.input_dim,
            "feature_names": feature_names,
            "signature": signature,
        }
        document["dataset"] = _dataset_overview(get_dataset_info())

        recorder.say("=" * 70)
        recorder.say(f"FedShield federated server | run {config['run_id']} | strategy FedAvg")
        recorder.say(f"Address {config['server_address']} | rounds {config['num_rounds']} | "
                     f"clients expected {config['client_ids']} | min successful {config['min_successful_clients']}")
        recorder.say(f"Model {global_model.get_config()['hidden_dims']} -> 1 logit, "
                     f"{global_model.count_parameters():,} parameters, {len(feature_names)} features, "
                     f"signature {signature}")
        recorder.say("Only parameters, sample counts and scalar metrics are received. Raw client data is never requested.")
        recorder.say("=" * 70)

        flower_history = start_server(
            server_address=config["server_address"],
            config=ServerConfig(num_rounds=config["num_rounds"], round_timeout=config["round_timeout_seconds"]),
            strategy=strategy,
            client_manager=client_manager,
        )

        rounds = recorder.build_rounds()
        if not strategy.aggregated_rounds:
            raise FederatedServerError(
                "No round was aggregated (clients did not connect or every round failed). "
                "The global model was NOT saved. See the client logs in the run folder."
            )

        # The strategy holds exactly the parameters the Flower server ended with.
        set_parameters(global_model, strategy.get_latest_parameters())
        model_path = save_global_model(
            global_model, feature_names,
            training_config={k: config[k] for k in ("num_rounds", "local_epochs", "batch_size", "learning_rate",
                                                    "weight_decay", "use_pos_weight", "random_seed")},
            dataset_info=document["dataset"],
            federated_info={"run_id": config["run_id"], "strategy": C.STRATEGY_FEDAVG,
                            "client_ids": config["client_ids"],
                            "rounds_aggregated": strategy.aggregated_rounds,
                            "rounds_skipped": strategy.skipped_rounds},
            model_path=config["model_path"],
        )

        evaluated = [r["server_evaluation"] for r in rounds if r["server_evaluation"]]
        initial, final = recorder.initial_server_evaluation, (evaluated[-1] if evaluated else None)
        document.update({
            "status": C.RUN_STATUS_COMPLETED,
            "rounds": rounds,
            "initial_server_evaluation": initial,
            "flower_history": _history_to_dict(flower_history),
            "model_path": str(model_path),
            "summary": {
                "rounds_requested": config["num_rounds"],
                "rounds_aggregated": len(strategy.aggregated_rounds),
                "rounds_skipped": list(strategy.skipped_rounds),
                "initial_global": initial,
                "final_global": final,
                "f1_change": (final["f1"] - initial["f1"]) if initial and final
                             and initial["f1"] is not None and final["f1"] is not None else None,
            },
        })
        if strategy.skipped_rounds:
            document["warnings"].append(f"Rounds skipped (global model unchanged): {strategy.skipped_rounds}")
    except Exception as exc:  # noqa: BLE001 - everything is reported in the history document
        document["error"] = f"{type(exc).__name__}: {exc}"
        document["rounds"] = recorder.build_rounds()
        document["initial_server_evaluation"] = recorder.initial_server_evaluation
        document["traceback"] = traceback.format_exc()
        logger.error("Federated training failed: %s", document["error"])

    document["finished_at"] = datetime.now(timezone.utc).isoformat()
    document["duration_seconds"] = round(time.time() - started, 2)
    save_metrics_json(document, run_dir / HISTORY_FILENAME)
    if document["status"] == C.RUN_STATUS_COMPLETED:
        save_metrics_json(document, config["history_path"])
    recorder.say(format_server_summary(document))
    return document


def main(argv=None) -> int:
    """Command line entry point. Returns 0 only when training completed."""
    logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO), format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m federated_learning.server",
                                     description="Start the FedShield Flower server (FedAvg).")
    parser.add_argument("--config", required=True, help="run_config.json written by the training manager")
    args = parser.parse_args(argv)
    try:
        document = run_server(load_run_config(args.config))
    except (FileNotFoundError, FederatedModelError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", flush=True)
        return 1
    return 0 if document["status"] == C.RUN_STATUS_COMPLETED else 1


if __name__ == "__main__":
    sys.exit(main())