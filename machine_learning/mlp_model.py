"""
FedShield - machine_learning/mlp_model.py

PyTorch Multi-Layer Perceptron (MLP) for BINARY network-traffic classification.
Class convention (same as every other phase):  0 = BENIGN,  1 = ATTACK.

Architecture (default, from config.settings.get_model_config()):
    input (n_features)
      -> Linear(n_features, 128) -> ReLU -> Dropout
      -> Linear(128, 64)         -> ReLU -> Dropout
      -> Linear(64, 32)          -> ReLU -> Dropout
      -> Linear(32, 1)           -> ONE raw logit per record

Rules that keep it federated-learning friendly
----------------------------------------------
* forward() returns RAW LOGITS of shape (batch,). There is NO Sigmoid/Softmax
  inside the model, because the training loss is BCEWithLogitsLoss. Use
  predict_probabilities() (sigmoid applied outside) to get P(ATTACK).
* There is no BatchNorm, so state_dict() contains only trainable weights and
  biases. FedAvg can average every entry; there are no running statistics.
* The parameter names ("network.0.weight", ...) depend only on the
  architecture, so the global model and all three clients, built with the
  same arguments, have identical names, shapes and order.

This module imports only `config` and PyTorch/NumPy.
"""

from typing import Sequence

import numpy as np
import torch
from torch import nn

from config.settings import get_model_config

ARCHITECTURE_NAME = "mlp_binary_logit"
OUTPUT_DIM = 1


# ---------------------------------------------------------------------------
# Architecture helpers
# ---------------------------------------------------------------------------
def get_default_architecture() -> dict:
    """Return the default {'hidden_dims': tuple, 'dropout': float} from the project settings."""
    config = get_model_config()
    return {"hidden_dims": tuple(config["hidden_dims"]), "dropout": float(config["dropout"])}


def _is_int(value) -> bool:
    """True for real integers (bool is rejected)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def validate_architecture(input_dim, hidden_dims, dropout) -> tuple:
    """Check the architecture arguments. Returns (input_dim, hidden_dims_tuple, dropout)."""
    if not _is_int(input_dim) or input_dim < 1:
        raise ValueError(f"input_dim must be an integer >= 1 (got {input_dim!r}).")

    if _is_int(hidden_dims):
        hidden_dims = (hidden_dims,)
    try:
        dims = tuple(hidden_dims)
    except TypeError as exc:
        raise ValueError(f"hidden_dims must be a sequence of integers (got {hidden_dims!r}).") from exc
    if len(dims) == 0:
        raise ValueError("hidden_dims must contain at least one hidden layer.")
    if not all(_is_int(width) and width >= 1 for width in dims):
        raise ValueError(f"Every hidden layer width must be an integer >= 1 (got {dims!r}).")

    if isinstance(dropout, bool) or not isinstance(dropout, (int, float, np.floating)):
        raise ValueError(f"dropout must be a number in [0, 1) (got {dropout!r}).")
    if not 0.0 <= float(dropout) < 1.0:
        raise ValueError(f"dropout must be in [0, 1) (got {dropout}).")

    return int(input_dim), tuple(int(w) for w in dims), float(dropout)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class MLPClassifier(torch.nn.Module):
    """Fully connected network with ReLU and Dropout that outputs ONE logit per record.

    Parameters
    ----------
    input_dim   : number of input features (must equal the preprocessor's feature count)
    hidden_dims : widths of the hidden layers; default (128, 64, 32) from settings
    dropout     : dropout probability after every hidden ReLU, in [0, 1); default 0.2

    Input : float tensor, shape (batch, input_dim)
    Output: logits, shape (batch,)   -> P(ATTACK) = sigmoid(logit)
    """

    def __init__(self, input_dim: int, hidden_dims: Sequence[int] = None, dropout: float = None) -> None:
        super().__init__()
        defaults = get_default_architecture()
        hidden_dims = defaults["hidden_dims"] if hidden_dims is None else hidden_dims
        dropout = defaults["dropout"] if dropout is None else dropout
        self.input_dim, self.hidden_dims, self.dropout_rate = validate_architecture(
            input_dim, hidden_dims, dropout
        )

        layers = []
        previous = self.input_dim
        for width in self.hidden_dims:
            layers.append(nn.Linear(previous, width))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=self.dropout_rate))
            previous = width
        layers.append(nn.Linear(previous, OUTPUT_DIM))   # single logit, no activation
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch,) for an input of shape (batch, input_dim)."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Input must be a torch.Tensor (got {type(x).__name__}).")
        if x.dim() != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input of shape (batch, {self.input_dim}) but got {tuple(x.shape)}. "
                "The number of features must match the model's input_dim."
            )
        if not torch.is_floating_point(x):
            raise TypeError(f"Input must be a floating point tensor (got {x.dtype}).")
        return self.network(x).squeeze(-1)

    def get_config(self) -> dict:
        """Return the architecture as a JSON-friendly dictionary (enough to rebuild the model)."""
        return {
            "architecture": ARCHITECTURE_NAME,
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout_rate,
            "output_dim": OUTPUT_DIM,
        }

    def count_parameters(self) -> int:
        """Return the number of trainable scalar parameters."""
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_mlp(
    input_dim: int,
    hidden_dims: Sequence[int] = None,
    dropout: float = None,
    seed: int = None,
) -> MLPClassifier:
    """Create an MLP. With `seed`, the initial weights are reproducible.

    The seed is applied inside a forked random-number context, so the global
    PyTorch random state is not changed by building a model.
    """
    if seed is None:
        return MLPClassifier(input_dim, hidden_dims, dropout)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return MLPClassifier(input_dim, hidden_dims, dropout)


def build_mlp_from_config(config: dict, seed: int = None) -> MLPClassifier:
    """Rebuild a model from MLPClassifier.get_config() (used when loading saved models)."""
    if not isinstance(config, dict):
        raise ValueError("The model configuration must be a dictionary.")
    missing = [k for k in ("input_dim", "hidden_dims", "dropout") if k not in config]
    if missing:
        raise ValueError(f"The model configuration is missing keys: {missing}")
    if config.get("output_dim", OUTPUT_DIM) != OUTPUT_DIM:
        raise ValueError(f"Only single-logit models are supported (output_dim={OUTPUT_DIM}).")
    if config.get("architecture", ARCHITECTURE_NAME) != ARCHITECTURE_NAME:
        raise ValueError(f"Unknown architecture '{config.get('architecture')}'.")
    return build_mlp(config["input_dim"], config["hidden_dims"], config["dropout"], seed)


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------
def predict_probabilities(
    model: MLPClassifier,
    X: np.ndarray,
    device=None,
    batch_size: int = 4096,
) -> np.ndarray:
    """Return P(ATTACK) = sigmoid(logit) as a float64 array of shape (n,).

    X must be a 2-D array of finite numbers, already preprocessed with the
    preprocessor that belongs to the model. The model is put in evaluation mode
    (dropout off) for the call; its device and training mode are restored.
    `device=None` uses the device the model is already on.
    """
    if not isinstance(model, MLPClassifier):
        raise TypeError(f"model must be an MLPClassifier (got {type(model).__name__}).")
    if not _is_int(batch_size) or batch_size < 1:
        raise ValueError("batch_size must be an integer >= 1.")

    array = np.asarray(X)
    if array.ndim != 2 or array.shape[1] != model.input_dim:
        raise ValueError(
            f"X must have shape (n, {model.input_dim}) but has shape {array.shape}."
        )
    if array.dtype.kind not in "iuf":
        raise ValueError(f"X must contain numbers (got dtype {array.dtype}).")
    array = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("X contains NaN or infinite values.")

    original_device = next(model.parameters()).device
    target_device = original_device if device is None else torch.device(device)
    was_training = model.training
    model.to(target_device)
    model.eval()
    outputs = []
    try:
        with torch.no_grad():
            for start in range(0, len(array), batch_size):
                batch = torch.from_numpy(array[start:start + batch_size]).to(target_device)
                outputs.append(torch.sigmoid(model(batch)).cpu().numpy())
    finally:
        model.to(original_device)
        model.train(was_training)

    if not outputs:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(outputs).astype(np.float64)