"""
FedShield - federated_learning/strategy.py

Federated Averaging (FedAvg) with Flower 1.9.0.

The averaging itself is done by Flower's own FedAvg code (FedAvg.aggregate_fit, inplace mode):
      w_global = sum_k (n_k / n_total) * w_k        n_k = local TRAINING examples of client k
FedShieldFedAvg is a thin subclass that
  * fixes the three-client configuration (see below),
  * sends the training settings and the model signature to the clients,
  * calls the real FedAvg aggregation,
  * RECORDS what happened (per-client results, how far the global model moved, server-side
    evaluation) for the dashboard.
It never replaces Flower's aggregated weights with its own numbers.

fedavg_check_max_abs_diff
-------------------------
After Flower aggregates, the strategy recomputes the weighted average independently, ONLY to
compare it with Flower's result. The difference is stored in the history as evidence that
Flower weighted the clients by their sample counts. The recomputed values are never used.

Client counts (all configured clients are required)
-----------------------------------------------------------
  min_available_clients = 3  : round 1 waits (up to a timeout) until all three have connected
  min_fit/min_evaluate = num_clients : every configured client must participate
  A round with fewer usable updates is SKIPPED: the global model stays unchanged and the
  reason is recorded. Averaging only 2 of 3 organizations gives a model biased towards them.

Privacy note: model updates are not a formal privacy guarantee. They can leak information
about the data they were trained on (for example through model inversion or membership
inference). Techniques such as secure aggregation or differential privacy would be needed
for stronger protection and are outside this project.
"""

import logging
import math

import numpy as np
from flwr.common import (
    EvaluateRes,
    FitRes,
    Metrics,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from federated_learning.model_utils import (
    FederatedModelError,
    compact_metrics,
    evaluate_model_on_arrays,
    parameters_difference_norm,
    set_parameters,
)
from machine_learning.mlp_model import MLPClassifier

logger = logging.getLogger(__name__)

_NOT_AVERAGED = ("update_l2_norm", "local_epochs", "training_seconds", "pos_weight")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _scalars(metrics) -> dict:
    """Keep only plain numbers/strings from a Flower metrics dictionary (NaN becomes None)."""
    clean = {}
    for key, value in (metrics or {}).items():
        if isinstance(value, bool) or isinstance(value, (int, str)):
            clean[str(key)] = value
        elif isinstance(value, float):
            clean[str(key)] = value if math.isfinite(value) else None
    return clean


def _fmt(value, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.2f}%" if percent else f"{value:.4f}"


def _describe_failure(item) -> str:
    """Return readable text for one Flower failure (an exception or a (proxy, result) pair)."""
    if isinstance(item, BaseException):
        return f"{type(item).__name__}: {item}"
    try:
        proxy, result = item
        message = getattr(getattr(result, "status", None), "message", "unknown error")
        return f"client {proxy.cid}: {message}"
    except (TypeError, ValueError, AttributeError):
        return str(item)


def weighted_average_metrics(metrics: list) -> Metrics:
    """Flower metrics aggregation: average numeric client metrics weighted by example count."""
    keys = set()
    for _, values in metrics:
        keys.update(values.keys())
    result = {}
    for key in sorted(keys):
        if key in _NOT_AVERAGED:
            continue
        pairs = [(n, v[key]) for n, v in metrics
                 if key in v and isinstance(v[key], (int, float)) and not isinstance(v[key], bool)
                 and math.isfinite(v[key])]
        weight = sum(n for n, _ in pairs)
        if weight > 0:
            result[key] = float(sum(n * v for n, v in pairs) / weight)
    return result


# ---------------------------------------------------------------------------
# Recorder (history for the dashboard)
# ---------------------------------------------------------------------------
class FederatedHistoryRecorder:
    """Collects the real per-round results produced during federated training."""

    def __init__(self, verbose: bool = True) -> None:
        self.verbose = verbose
        self.initial_server_evaluation = None
        self._server = {}
        self._fit = {}
        self._client_eval = {}

    def say(self, text: str) -> None:
        """Print one progress line (flushed, so it appears in the log file at once)."""
        if self.verbose:
            print(text, flush=True)

    def record_server_evaluation(self, server_round: int, metrics: dict) -> None:
        compact = compact_metrics(metrics)
        if server_round == 0:
            self.initial_server_evaluation = compact
            label = "initial (untrained) global model"
        else:
            self._server[server_round] = compact
            label = f"round {server_round} global model"
        self.say(
            f"[server] {label} on the shared test set: accuracy {_fmt(compact['accuracy'], True)} | "
            f"precision {_fmt(compact['precision'], True)} | recall {_fmt(compact['recall'], True)} | "
            f"F1 {_fmt(compact['f1'], True)} | loss {_fmt(compact['loss'])}"
        )

    def record_fit(self, server_round: int, entry: dict) -> None:
        self._fit[server_round] = entry

    def record_client_evaluation(self, server_round: int, entry: dict) -> None:
        self._client_eval[server_round] = entry

    def build_rounds(self) -> list:
        """Return one dictionary per round (rounds 1..N)."""
        numbers = sorted(set(self._fit) | set(self._client_eval) | set(self._server))
        rounds = []
        for number in numbers:
            fit = self._fit.get(number, {})
            ev = self._client_eval.get(number, {})
            rounds.append({
                "round": number,
                "aggregated": bool(fit.get("aggregated", False)),
                "skip_reason": fit.get("skip_reason"),
                "num_clients_fit": len(fit.get("clients", [])),
                "total_training_examples": fit.get("total_training_examples", 0),
                "clients_fit": fit.get("clients", []),
                "fit_failures": fit.get("failures", []),
                "global_update_l2_norm": fit.get("global_update_l2_norm"),
                "fedavg_check_max_abs_diff": fit.get("fedavg_check_max_abs_diff"),
                "fit_metrics_weighted": fit.get("fit_metrics_weighted", {}),
                "clients_evaluate": ev.get("clients", []),
                "evaluate_failures": ev.get("failures", []),
                "client_eval_loss_weighted": ev.get("loss_weighted"),
                "server_evaluation": self._server.get(number),
            })
        return rounds


# ---------------------------------------------------------------------------
# Server-side evaluation function
# ---------------------------------------------------------------------------
def build_server_evaluate_fn(model: MLPClassifier, X_eval: np.ndarray, y_eval: np.ndarray,
                             recorder: FederatedHistoryRecorder, threshold: float = 0.5):
    """Return the evaluate_fn that Flower calls once per round (and once with round 0).

    `model` is a separate server-side model object used only for evaluation. X_eval/y_eval is the
    shared held-out evaluation set (data/processed/global_test.csv); it is never used for training.
    """
    def evaluate_fn(server_round: int, parameters: list, config: dict):
        set_parameters(model, parameters)
        metrics = evaluate_model_on_arrays(model, X_eval, y_eval, threshold)
        recorder.record_server_evaluation(server_round, metrics)
        flower_metrics = {k: float(v) for k, v in compact_metrics(metrics).items()
                          if k in ("accuracy", "precision", "recall", "f1", "roc_auc") and v is not None}
        return float(metrics["loss"]), flower_metrics

    return evaluate_fn


# ---------------------------------------------------------------------------
# The strategy
# ---------------------------------------------------------------------------
class FedShieldFedAvg(FedAvg):
    """Flower FedAvg + recording + three-client configuration (see module docstring)."""

    def __init__(self, *, initial_ndarrays: list, recorder: FederatedHistoryRecorder, evaluate_fn,
                 fit_config: dict, evaluate_config: dict, num_clients: int = 3,
                 min_successful_clients: int = 2, accept_failures: bool = True) -> None:
        if num_clients < 2 or not 1 <= min_successful_clients <= num_clients:
            raise FederatedModelError("Need num_clients >= 2 and 1 <= min_successful_clients <= num_clients.")
        # Plain attributes are set BEFORE FedAvg.__init__ because it stores bound methods of this object.
        self.recorder = recorder
        self.min_successful_clients = int(min_successful_clients)
        self._fit_settings = dict(fit_config)
        self._evaluate_settings = dict(evaluate_config)
        self._latest = [np.array(a, copy=True) for a in initial_ndarrays]
        self.aggregated_rounds = []
        self.skipped_rounds = []
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=num_clients,
            min_evaluate_clients=num_clients,
            min_available_clients=num_clients,
            evaluate_fn=evaluate_fn,
            on_fit_config_fn=self._make_fit_config,
            on_evaluate_config_fn=self._make_evaluate_config,
            accept_failures=accept_failures,
            initial_parameters=ndarrays_to_parameters(initial_ndarrays),
            fit_metrics_aggregation_fn=weighted_average_metrics,
            evaluate_metrics_aggregation_fn=weighted_average_metrics,
            inplace=True,
        )

    def configure_fit(self, server_round, parameters, client_manager):
        """Require every configured client before starting a training round."""
        if not client_manager.wait_for(self.min_available_clients):
            raise FederatedModelError(
                f"Round {server_round}: timed out waiting for all "
                f"{self.min_available_clients} configured clients."
            )
        return super().configure_fit(server_round, parameters, client_manager)

    # -- configuration sent to the clients -------------------------------------------
    def _make_fit_config(self, server_round: int) -> dict:
        config = dict(self._fit_settings)
        config["server_round"] = int(server_round)
        return config

    def _make_evaluate_config(self, server_round: int) -> dict:
        config = dict(self._evaluate_settings)
        config["server_round"] = int(server_round)
        return config

    def get_latest_parameters(self) -> list:
        """Return copies of the current global parameters (after the last successful aggregation)."""
        return [a.copy() for a in self._latest]

    def _check_arrays(self, arrays: list) -> None:
        """Raise FederatedModelError unless `arrays` match the global model's shapes and are finite."""
        if len(arrays) != len(self._latest):
            raise FederatedModelError(f"expected {len(self._latest)} arrays, got {len(arrays)}")
        for index, (new, old) in enumerate(zip(arrays, self._latest)):
            if new.shape != old.shape:
                raise FederatedModelError(f"array {index} has shape {new.shape}, expected {old.shape}")
            if not np.isfinite(new).all():
                raise FederatedModelError(f"array {index} contains NaN or infinite values")

    def _skip(self, server_round: int, reason: str, failures: list):
        self.skipped_rounds.append(server_round)
        self.recorder.record_fit(server_round, {"aggregated": False, "skip_reason": reason, "failures": failures})
        self.recorder.say(f"[server] round {server_round}: NOT aggregated - {reason}")
        return None, {}

    # -- aggregation of the local training results ----------------------------------------
    def aggregate_fit(self, server_round: int, results: list, failures: list):
        notes = [_describe_failure(item) for item in failures]
        usable = []
        for proxy, fit_res in results:
            try:
                arrays = parameters_to_ndarrays(fit_res.parameters)
                self._check_arrays(arrays)
            except (FederatedModelError, ValueError) as exc:
                notes.append(f"client {proxy.cid}: update rejected ({exc})")
                continue
            if fit_res.num_examples <= 0:
                notes.append(f"client {proxy.cid}: reported no training examples")
                continue
            usable.append((proxy, fit_res, arrays))

        if len(usable) < self.min_successful_clients:
            return self._skip(
                server_round,
                f"only {len(usable)} usable client update(s); at least {self.min_successful_clients} required",
                notes,
            )

        total = int(sum(fit_res.num_examples for _, fit_res, _ in usable))
        rows = []
        for proxy, fit_res, arrays in usable:
            row = _scalars(fit_res.metrics)
            row["client_id"] = str(row.get("client_id", proxy.cid))
            row["num_examples"] = int(fit_res.num_examples)
            row["aggregation_weight"] = fit_res.num_examples / total
            row["update_l2_norm"] = parameters_difference_norm(self._latest, arrays)  # how far this client moved
            rows.append(row)
        rows.sort(key=lambda r: r["client_id"])

        # The real FedAvg aggregation (Flower). Weights = num_examples.
        aggregated, flower_metrics = super().aggregate_fit(
            server_round, [(proxy, fit_res) for proxy, fit_res, _ in usable], failures
        )
        if aggregated is None:
            return self._skip(server_round, "Flower returned no aggregated parameters", notes)

        new_arrays = parameters_to_ndarrays(aggregated)
        try:
            self._check_arrays(new_arrays)
        except FederatedModelError as exc:
            return self._skip(server_round, f"aggregated parameters are invalid ({exc})", notes)

        # Independent comparison only (see module docstring); never used as the model.
        check_diff = 0.0
        for layer, new_layer in enumerate(new_arrays):
            reference = sum(arrays[layer].astype(np.float64) * (fit_res.num_examples / total)
                            for _, fit_res, arrays in usable)
            check_diff = max(check_diff, float(np.max(np.abs(reference - new_layer.astype(np.float64)))))

        update_norm = parameters_difference_norm(self._latest, new_arrays)
        self._latest = [np.array(a, copy=True) for a in new_arrays]
        self.aggregated_rounds.append(server_round)

        self.recorder.record_fit(server_round, {
            "aggregated": True,
            "skip_reason": None,
            "clients": rows,
            "failures": notes,
            "total_training_examples": total,
            "global_update_l2_norm": update_norm,
            "fedavg_check_max_abs_diff": check_diff,
            "fit_metrics_weighted": _scalars(flower_metrics),
        })
        summary = ", ".join(f"{r['client_id']}: {r['num_examples']:,} examples, loss "
                            f"{_fmt(r.get('train_loss'))}" for r in rows)
        self.recorder.say(f"[server] round {server_round}: FedAvg over {len(rows)} clients ({total:,} examples) | "
                          f"global model moved by L2 = {update_norm:.5f} | {summary}")
        if notes:
            self.recorder.say(f"[server] round {server_round}: problems: {notes}")
        return aggregated, flower_metrics

    # -- aggregation of the clients' local evaluation ------------------------------------
    def aggregate_evaluate(self, server_round: int, results: list, failures: list):
        rows = []
        for proxy, eval_res in results:
            row = _scalars(eval_res.metrics)
            row["client_id"] = str(row.get("client_id", proxy.cid))
            row["num_examples"] = int(eval_res.num_examples)
            row["loss"] = float(eval_res.loss)
            rows.append(row)
        rows.sort(key=lambda r: r["client_id"])

        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        self.recorder.record_client_evaluation(server_round, {
            "clients": rows,
            "failures": [_describe_failure(item) for item in failures],
            "loss_weighted": None if loss is None else float(loss),
        })
        return loss, metrics


def create_fedavg_strategy(run_config: dict, initial_ndarrays: list, evaluate_fn,
                           recorder: FederatedHistoryRecorder, model_signature: str) -> FedShieldFedAvg:
    """Create the FedAvg strategy from a validated run configuration."""
    fit_config = {
        "epochs": run_config["local_epochs"],
        "batch_size": run_config["batch_size"],
        "learning_rate": run_config["learning_rate"],
        "weight_decay": run_config["weight_decay"],
        "use_pos_weight": run_config["use_pos_weight"],
        "random_seed": run_config["random_seed"],
        "model_signature": model_signature,
    }
    evaluate_config = {"threshold": run_config["threshold"], "model_signature": model_signature}
    return FedShieldFedAvg(
        initial_ndarrays=initial_ndarrays,
        recorder=recorder,
        evaluate_fn=evaluate_fn,
        fit_config=fit_config,
        evaluate_config=evaluate_config,
        num_clients=len(run_config["client_ids"]),
        min_successful_clients=run_config["min_successful_clients"],
    )