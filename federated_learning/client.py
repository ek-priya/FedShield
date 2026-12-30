"""
FedShield - federated_learning/client.py

One Flower client = one simulated organization (College A, College B or Organization C).

Each client process
  1. loads ONLY its own file  data/clients/<client_id>/train.csv  (the Phase 2 output),
  2. scales it with the SHARED preprocessor (models/preprocessing/scaler.joblib) - never its own scaler,
  3. keeps 10% of those rows in memory as local VALIDATION data (never trained on),
  4. builds the same MLP as the server (checked through the model signature),
  5. per round: loads the global parameters -> trains locally with Phase 4 train_mlp()
     -> returns (updated parameters, number of local training examples, scalar metrics).

PRIVACY
-------
* Raw rows never leave this process. Flower messages carry only: parameter arrays, an example
  count and scalar metrics (loss, accuracy, ... and the client's ID). No rows, no labels, no file paths.
* Logs print counts only, never feature values.
* pos_weight (reported, if used) indirectly reveals the local benign/attack ratio. Set
  use_pos_weight=False in the run configuration if you do not want that.
* Standard federated learning gives NO formal guarantee against information leakage from model
  updates: updates can still reveal information about training data (model inversion,
  membership inference). Secure aggregation or differential privacy would be needed for that.

Run one client by hand (the training manager normally starts all three):
  python -m federated_learning.client --client-id college_a --config logs\\federated\\<run_id>\\run_config.json
"""

import argparse
import inspect
import logging
import os
import sys
import time

import flwr as fl
import numpy as np
import torch
from sklearn.model_selection import train_test_split

from backend.dataset_manager import get_client_dataset
from backend.preprocessing import get_feature_names, get_input_dim, load_preprocessor, transform_dataset
from config import constants as C
from config.settings import LOG_LEVEL
from federated_learning import model_utils as mu
from machine_learning.mlp_model import build_mlp
from machine_learning.mlp_utils import get_device
from machine_learning.train_mlp import get_mlp_training_config, train_mlp

logger = logging.getLogger(__name__)

MIN_LOCAL_ROWS = 20


class ClientSetupError(ValueError):
    """Raised when a client cannot be set up or receives an incompatible instruction."""


def _split_local_validation(X: np.ndarray, y: np.ndarray, fraction: float, seed: int) -> tuple:
    """Split local rows into (fit, validation) arrays; stratified when possible."""
    indices = np.arange(len(y))
    try:
        fit_idx, val_idx = train_test_split(indices, test_size=fraction, random_state=seed, stratify=y)
    except ValueError:
        logger.warning("Stratified local validation split not possible; using a random split.")
        try:
            fit_idx, val_idx = train_test_split(indices, test_size=fraction, random_state=seed, shuffle=True)
        except ValueError as exc:
            raise ClientSetupError(f"Not enough local rows for a validation split: {exc}") from exc
    return X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]


class FedShieldClient(fl.client.NumPyClient):
    """Flower NumPyClient for one organization."""

    def __init__(self, client_id: str, run_config: dict = None, preprocessor: dict = None,
                 prefer_cuda: bool = False, verbose: bool = True) -> None:
        if client_id not in C.CLIENT_IDS:
            raise ClientSetupError(f"Unknown client_id '{client_id}'. Valid IDs: {C.CLIENT_IDS}")
        self.client_id = client_id
        self.display_name = C.CLIENT_DISPLAY_NAMES[client_id]
        self.client_index = C.CLIENT_IDS.index(client_id)
        self.verbose = verbose
        self.config = mu.validate_run_config(run_config if run_config is not None else mu.build_run_config())
        self.device = get_device(prefer_cuda)

        # Same shared preprocessor for every client -> same features, same order, same scaling.
        self.preprocessor = preprocessor if preprocessor is not None else load_preprocessor()
        self.feature_names = get_feature_names(self.preprocessor)
        self.model = build_mlp(
            get_input_dim(self.preprocessor), self.config["hidden_dims"], self.config["dropout"],
            seed=self.config["random_seed"],
        )
        self.signature = mu.compute_model_signature(self.model, self.feature_names)
        self._load_local_data()
        self.say(f"ready: {len(self.y_fit):,} training rows, {len(self.y_val):,} validation rows, "
                 f"{len(self.feature_names)} features, model signature {self.signature}")

    def say(self, text: str) -> None:
        if self.verbose:
            print(f"[{self.client_id}] {text}", flush=True)

    # -- local data (stays inside this process) -------------------------------------------
    def _load_local_data(self) -> None:
        frame = get_client_dataset(self.client_id, "train")        # THIS client's private file only
        label_column = self.preprocessor["label_column"]
        columns = [c for c in frame.columns if c != label_column]
        if columns != self.feature_names:
            raise ClientSetupError(
                f"{self.display_name}: the local data columns differ from the shared preprocessor's "
                "feature list (names or order). Rebuild the datasets with dataset_manager build."
            )
        X, y = transform_dataset(frame, self.preprocessor)
        del frame
        if X.shape[1] != self.model.input_dim:
            raise ClientSetupError(f"{self.display_name}: {X.shape[1]} features but the model expects "
                                   f"{self.model.input_dim}.")
        if len(y) < MIN_LOCAL_ROWS:
            raise ClientSetupError(f"{self.display_name}: only {len(y)} local rows (need >= {MIN_LOCAL_ROWS}).")
        self.X_fit, self.y_fit, self.X_val, self.y_val = _split_local_validation(
            X, y, self.config["validation_fraction"], self.config["random_seed"]
        )
        if len(np.unique(self.y_fit)) < 2:
            logger.warning("%s: the local training data contains only one class.", self.client_id)

    def _check_signature(self, config: dict) -> None:
        expected = config.get("model_signature")
        if expected is not None and str(expected) != self.signature:
            raise ClientSetupError(
                f"{self.display_name}: the server's model signature ({expected}) differs from this "
                f"client's ({self.signature}). Architecture or feature order is not identical."
            )

    # -- Flower NumPyClient API ---------------------------------------------------------
    def get_parameters(self, config: dict) -> list:
        return mu.get_parameters(self.model)

    def fit(self, parameters: list, config: dict) -> tuple:
        server_round = int(config.get("server_round", 0))
        try:
            self._check_signature(config)
            mu.set_parameters(self.model, parameters)                   # global weights from the server
            received = mu.get_parameters(self.model)

            cfg = get_mlp_training_config({
                "epochs": int(config.get("epochs", self.config["local_epochs"])),
                "batch_size": int(config.get("batch_size", self.config["batch_size"])),
                "learning_rate": float(config.get("learning_rate", self.config["learning_rate"])),
                "weight_decay": float(config.get("weight_decay", self.config["weight_decay"])),
                "use_pos_weight": bool(config.get("use_pos_weight", self.config["use_pos_weight"])),
                "random_seed": int(config.get("random_seed", self.config["random_seed"]))
                               + 1000 * server_round + self.client_index,
            })
            # The same Phase 4 training routine used for standalone training.
            result = train_mlp(self.model, self.X_fit, self.y_fit, cfg, self.device, verbose=False)

            updated = mu.get_parameters(self.model)
            mu.check_parameters(self.model, updated)                    # finite, right shapes
            losses = result["history"]["train_loss"]
            metrics = {
                "client_id": self.client_id,
                "train_loss": float(losses[-1]),
                "first_epoch_loss": float(losses[0]),
                "local_epochs": int(len(losses)),
                "training_seconds": float(result["training_seconds"]),
                "update_l2_norm": mu.parameters_difference_norm(received, updated),
            }
            if result["pos_weight"] is not None:
                metrics["pos_weight"] = float(result["pos_weight"])
            self.say(f"round {server_round}: trained on {result['num_samples']:,} local rows, "
                     f"loss {losses[0]:.4f} -> {losses[-1]:.4f}")
            return updated, int(result["num_samples"]), metrics
        except Exception as exc:
            self.say(f"round {server_round}: FIT FAILED - {type(exc).__name__}: {exc}")
            raise

    def evaluate(self, parameters: list, config: dict) -> tuple:
        server_round = int(config.get("server_round", 0))
        try:
            self._check_signature(config)
            mu.set_parameters(self.model, parameters)
            metrics = mu.evaluate_model_on_arrays(self.model, self.X_val, self.y_val,
                                                  float(config.get("threshold", self.config["threshold"])))
            payload = {"client_id": self.client_id}
            for key in ("accuracy", "precision", "recall", "f1", "roc_auc",
                        "false_positive_rate", "false_negative_rate"):
                if metrics.get(key) is not None:
                    payload[key] = float(metrics[key])
            self.say(f"round {server_round}: global model on local validation rows: "
                     f"accuracy {metrics['accuracy']:.4f}, loss {metrics['loss']:.4f}")
            return float(metrics["loss"]), int(len(self.y_val)), payload
        except Exception as exc:
            self.say(f"round {server_round}: EVALUATION FAILED - {type(exc).__name__}: {exc}")
            raise


# ---------------------------------------------------------------------------
# Creating and starting clients
# ---------------------------------------------------------------------------
def create_client(client_id: str, run_config: dict = None, preprocessor: dict = None,
                  prefer_cuda: bool = False, verbose: bool = True) -> FedShieldClient:
    """Create the client object for one organization (loads its local data)."""
    return FedShieldClient(client_id, run_config, preprocessor, prefer_cuda, verbose)


def start_client(client_id: str, server_address: str = None, run_config: dict = None,
                 preprocessor: dict = None, prefer_cuda: bool = False, verbose: bool = True) -> None:
    """Create a client and connect it to the Flower server. Returns when the server ends training."""
    numpy_client = create_client(client_id, run_config, preprocessor, prefer_cuda, verbose)
    address = server_address or numpy_client.config["server_address"]

    flower_client = numpy_client.to_client()
    parameters = inspect.signature(fl.client.start_client).parameters
    kwargs = {"server_address": address}
    if "insecure" in parameters:                   # newer 1.x versions need this for a plain local gRPC link
        kwargs["insecure"] = True
    if "client_fn" in parameters:
        # The SAME client object is returned every time, so data and model are loaded only once.
        kwargs["client_fn"] = lambda cid: flower_client
    else:
        kwargs["client"] = flower_client
    numpy_client.say(f"connecting to {address}")
    fl.client.start_client(**kwargs)
    numpy_client.say("training finished; disconnected")


def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success, 1 on error."""
    logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO), format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m federated_learning.client",
                                     description="Start one FedShield federated client.")
    parser.add_argument("--client-id", required=True, choices=C.CLIENT_IDS)
    parser.add_argument("--config", help="run_config.json written by the training manager")
    parser.add_argument("--server-address", default=None, help="override the address from the configuration")
    args = parser.parse_args(argv)
    try:
        run_config = mu.load_run_config(args.config) if args.config else None
        # Three client processes share one CPU: limit PyTorch threads so they do not fight each other.
        clients = len(run_config["client_ids"]) if run_config else len(C.CLIENT_IDS)
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // clients))
        start_client(args.client_id, args.server_address, run_config)
        return 0
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"[{args.client_id}] ERROR: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
