"""
FedShield - machine_learning/mlp_utils.py

Shared MLP utilities for standalone training AND the future Flower federated
learning modules (Phase 5).

What is here
------------
* Paths of the standalone MLP files.
* get_model_parameters()/set_model_parameters(): the ONLY way weights should
  travel between the server and the clients.
* validate_parameters(): shape / dtype / finite checks before anything is loaded.
* save_mlp_model()/load_mlp_model(): state_dict (tensors only) + JSON metadata.
* save_model_metadata()/load_model_metadata().
* get_device(), set_global_seed().
* A self-check:  python -m machine_learning.mlp_utils --self-check

PARAMETER EXCHANGE CONTRACT (for Phase 5)
-----------------------------------------
  server : params = get_model_parameters(global_model)       # list[np.ndarray], float32
  client : set_model_parameters(local_model, params)         # validates, then loads
           ... train locally (train_mlp.train_mlp) ...
           return get_model_parameters(local_model), num_samples, metrics
  server : FedAvg  w = sum_k (n_k / n_total) * w_k    (done by Flower)
           set_model_parameters(global_model, averaged_params)
* The list order is the order of model.named_parameters(), which equals the
  order of state_dict() for this model. Never reorder or filter the list.
* A list of NumPy arrays is exactly what Flower calls NDArrays.
* Model files contain only a state_dict of tensors (no pickled Python
  objects) and are loaded with torch.load(weights_only=True).

This module imports only `config`, `machine_learning.mlp_model` and libraries.
"""

import json
import logging
import random
import re
import tempfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from config import constants as C
from config.settings import BASELINE_MODEL_DIR
from machine_learning.mlp_model import (
    MLPClassifier,
    build_mlp,
    build_mlp_from_config,
)

logger = logging.getLogger(__name__)

MODEL_FORMAT_VERSION = 1
CLASS_NAMES = [name.upper() for name in C.BINARY_LABELS]          # ["BENIGN", "ATTACK"]
DEFAULT_MLP_MODEL_NAME = "mlp_baseline"

# Names must start with "mlp" so MLP files can never collide with Random Forest files
# (both are stored in models/baseline/).
_MODEL_NAME_PATTERN = re.compile(r"^mlp[A-Za-z0-9_-]{0,60}$")

_REQUIRED_METADATA_KEYS = (
    "model_version", "model_type", "architecture", "input_dim",
    "feature_names", "parameter_names", "parameter_shapes",
)


class MLPUtilsError(ValueError):
    """Raised for invalid parameters, invalid metadata or unusable model files."""


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def get_mlp_model_path(model_name: str = DEFAULT_MLP_MODEL_NAME) -> Path:
    """Return models/baseline/<model_name>.pt (the name must start with 'mlp')."""
    if not isinstance(model_name, str) or not _MODEL_NAME_PATTERN.match(model_name):
        raise MLPUtilsError(
            f"Invalid MLP model name {model_name!r}. It must start with 'mlp' and use only "
            "letters, digits, '_' or '-' (for example 'mlp_baseline' or 'mlp_synthetic')."
        )
    return BASELINE_MODEL_DIR / f"{model_name}.pt"


def get_model_metadata_path(model_path: Path) -> Path:
    """Return <name>_metadata.json next to the model file."""
    model_path = Path(model_path)
    return model_path.with_name(f"{model_path.stem}_metadata.json")


def get_history_path(model_path: Path) -> Path:
    """Return <name>_history.json (per-epoch training loss)."""
    model_path = Path(model_path)
    return model_path.with_name(f"{model_path.stem}_history.json")


def get_metrics_path(model_path: Path) -> Path:
    """Return <name>_metrics.json (evaluation results)."""
    model_path = Path(model_path)
    return model_path.with_name(f"{model_path.stem}_metrics.json")


def get_preprocessor_paths(model_path: Path) -> tuple:
    """Return (scaler_path, feature_names_path) of the preprocessor saved with a standalone model."""
    model_path = Path(model_path)
    return (
        model_path.with_name(f"{model_path.stem}_preprocessor.joblib"),
        model_path.with_name(f"{model_path.stem}_feature_names.json"),
    )


# ---------------------------------------------------------------------------
# Device and seed
# ---------------------------------------------------------------------------
def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the CUDA device when requested AND available, otherwise the CPU.

    The torch wheel from requirements.txt is the CPU build on Windows, so CUDA
    is normally unavailable and the CPU is used automatically.
    """
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch random generators (note: this changes global state)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
def _check_model(model) -> None:
    """Raise a clear error unless `model` is an MLPClassifier."""
    if not isinstance(model, MLPClassifier):
        raise MLPUtilsError(f"Expected an MLPClassifier but received {type(model).__name__}.")


def get_model_config(model: MLPClassifier) -> dict:
    """Return the architecture dictionary (input_dim, hidden_dims, dropout, ...)."""
    _check_model(model)
    return model.get_config()


def get_input_feature_count(model: MLPClassifier) -> int:
    """Return the number of input features the model expects."""
    _check_model(model)
    return int(model.input_dim)


# ---------------------------------------------------------------------------
# Parameter export / import (Flower compatible)
# ---------------------------------------------------------------------------
def get_parameter_names(model: MLPClassifier) -> list:
    """Return the names of the trainable parameters in exchange order.

    Raises an error if the model has extra state (buffers such as BatchNorm
    statistics), because those would not travel with the parameter list.
    """
    _check_model(model)
    names = [name for name, _ in model.named_parameters()]
    if list(model.state_dict().keys()) != names:
        raise MLPUtilsError(
            "The model has non-parameter state (buffers) or an unexpected order; the FedShield "
            "parameter exchange supports only models whose state_dict is exactly their parameters."
        )
    return names


def get_parameter_shapes(model: MLPClassifier) -> list:
    """Return the shapes (tuples) of the parameters in exchange order."""
    _check_model(model)
    return [tuple(p.shape) for _, p in model.named_parameters()]


def get_model_parameters(model: MLPClassifier) -> list:
    """Export the parameters as a list of independent float32 NumPy arrays (Flower NDArrays)."""
    get_parameter_names(model)   # validates the model
    with torch.no_grad():
        return [p.detach().cpu().numpy().astype(np.float32, copy=True) for p in model.parameters()]


def validate_parameters(model: MLPClassifier, parameters) -> list:
    """Check incoming parameters against `model` and return clean float32 copies.

    Checks: list/tuple of NumPy arrays, correct count, floating dtype, exact shapes,
    only finite values. Float64 arrays (for example from an aggregation) are
    converted to float32. Nothing is loaded into the model here.
    """
    names = get_parameter_names(model)
    shapes = get_parameter_shapes(model)

    if not isinstance(parameters, (list, tuple)):
        raise MLPUtilsError(
            f"Parameters must be a list of NumPy arrays (got {type(parameters).__name__})."
        )
    if len(parameters) != len(names):
        raise MLPUtilsError(
            f"Expected {len(names)} parameter arrays but received {len(parameters)}."
        )

    cleaned = []
    for name, shape, array in zip(names, shapes, parameters):
        if not isinstance(array, np.ndarray):
            raise MLPUtilsError(f"Parameter '{name}' must be a NumPy array (got {type(array).__name__}).")
        if array.dtype.kind != "f":
            raise MLPUtilsError(f"Parameter '{name}' must be floating point (got dtype {array.dtype}).")
        if tuple(array.shape) != shape:
            raise MLPUtilsError(
                f"Parameter '{name}' has shape {tuple(array.shape)} but the model expects {shape}."
            )
        if not np.isfinite(array).all():
            raise MLPUtilsError(f"Parameter '{name}' contains NaN or infinite values.")
        cleaned.append(np.array(array, dtype=np.float32, copy=True))
    return cleaned


def set_model_parameters(model: MLPClassifier, parameters) -> None:
    """Load a list of NumPy arrays (for example from the FedAvg server) into the model.

    Everything is validated first, so a bad list leaves the model unchanged.
    """
    cleaned = validate_parameters(model, parameters)
    names = get_parameter_names(model)
    state = OrderedDict((name, torch.from_numpy(array)) for name, array in zip(names, cleaned))
    model.load_state_dict(state, strict=True)


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
def _json_default(value):
    """JSON fallback for NumPy values and other objects."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def build_model_metadata(
    model: MLPClassifier,
    feature_names: list,
    training_config: dict = None,
    dataset_info: dict = None,
    extra: dict = None,
) -> dict:
    """Build the metadata dictionary stored next to a saved model."""
    names = get_parameter_names(model)
    if (not isinstance(feature_names, (list, tuple)) or not feature_names
            or not all(isinstance(n, str) for n in feature_names)):
        raise MLPUtilsError("feature_names must be a non-empty list of text names.")
    feature_names = list(feature_names)
    if len(set(feature_names)) != len(feature_names):
        raise MLPUtilsError("feature_names contains duplicate names.")
    if len(feature_names) != model.input_dim:
        raise MLPUtilsError(
            f"{len(feature_names)} feature names were given but the model input_dim is {model.input_dim}."
        )

    return {
        "model_version": MODEL_FORMAT_VERSION,
        "model_type": C.MODEL_MLP,
        "architecture": model.get_config(),        # input_dim, hidden_dims, dropout, output_dim
        "input_dim": model.input_dim,
        "num_features": len(feature_names),
        "feature_names": feature_names,            # exact input order
        "class_names": list(CLASS_NAMES),
        "label_encoding": {"0": CLASS_NAMES[0], "1": CLASS_NAMES[1]},
        "output": "one logit per record; P(ATTACK) = sigmoid(logit)",
        "parameter_names": names,
        "parameter_shapes": [list(s) for s in get_parameter_shapes(model)],
        "num_parameters": model.count_parameters(),
        "training_config": training_config or {},
        "dataset_info": dataset_info or {},
        "extra": extra or {},
        "torch_version": torch.__version__,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }


def save_model_metadata(metadata: dict, path: Path) -> Path:
    """Write the metadata dictionary as JSON and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, default=_json_default)
    return path


def load_model_metadata(path: Path) -> dict:
    """Read and validate a metadata JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model metadata not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as file:
            metadata = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise MLPUtilsError(f"Could not read the metadata file {path.name}: {exc}") from exc

    if not isinstance(metadata, dict):
        raise MLPUtilsError(f"{path.name} does not contain a metadata dictionary.")
    missing = [k for k in _REQUIRED_METADATA_KEYS if k not in metadata]
    if missing:
        raise MLPUtilsError(f"{path.name} is missing keys: {missing}")
    if metadata["model_type"] != C.MODEL_MLP:
        raise MLPUtilsError(f"{path.name} describes a '{metadata['model_type']}' model, not an MLP.")
    if not isinstance(metadata["model_version"], int) or metadata["model_version"] > MODEL_FORMAT_VERSION:
        raise MLPUtilsError(
            f"Unsupported model version {metadata['model_version']!r} "
            f"(this code supports up to {MODEL_FORMAT_VERSION})."
        )
    if len(metadata["feature_names"]) != metadata["input_dim"]:
        raise MLPUtilsError("The metadata lists a different number of feature names than input_dim.")
    return metadata


# ---------------------------------------------------------------------------
# Save / load a model
# ---------------------------------------------------------------------------
def save_mlp_model(
    model: MLPClassifier,
    model_path: Path,
    feature_names: list,
    training_config: dict = None,
    dataset_info: dict = None,
    extra: dict = None,
) -> Path:
    """Save the model's state_dict (tensors only) and its metadata JSON. Returns the .pt path.

    No Python model object is pickled. Both files are written to temporary names
    first and renamed afterwards, so a failure does not leave a half-written model.
    """
    model_path = Path(model_path)
    metadata = build_model_metadata(model, feature_names, training_config, dataset_info, extra)
    metadata["model_file"] = model_path.name

    state = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
    for key, tensor in state.items():
        if not torch.isfinite(tensor).all():
            raise MLPUtilsError(f"Refusing to save: parameter '{key}' contains NaN or infinite values.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = get_model_metadata_path(model_path)
    temp_model = model_path.with_name(model_path.name + ".tmp")
    temp_metadata = metadata_path.with_name(metadata_path.name + ".tmp")
    try:
        torch.save(state, temp_model)
        save_model_metadata(metadata, temp_metadata)
        temp_model.replace(model_path)
        temp_metadata.replace(metadata_path)
    except OSError as exc:
        temp_model.unlink(missing_ok=True)
        temp_metadata.unlink(missing_ok=True)
        raise MLPUtilsError(f"Could not save the model to {model_path}: {exc}") from exc
    return model_path


def load_mlp_model(model_path: Path, device="cpu") -> tuple:
    """Load a saved model. Returns (model, metadata); the model is in evaluation mode.

    The architecture is rebuilt from the metadata and the saved tensors are
    validated (names, order, shapes, finite values) before they are loaded.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"MLP model file not found: {model_path}. Train it first: "
            "python -m machine_learning.train_mlp --dataset <csv>"
        )
    metadata = load_model_metadata(get_model_metadata_path(model_path))
    model = build_mlp_from_config(metadata["architecture"])

    try:
        state = torch.load(model_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # corrupted file, wrong format, ...
        raise MLPUtilsError(f"Could not load '{model_path.name}': {exc}") from exc

    names = get_parameter_names(model)
    if not isinstance(state, dict) or list(state.keys()) != names:
        raise MLPUtilsError(
            f"'{model_path.name}' does not contain the expected parameters in the expected order."
        )
    if not all(isinstance(t, torch.Tensor) for t in state.values()):
        raise MLPUtilsError(f"'{model_path.name}' contains values that are not tensors.")
    if [list(s) for s in get_parameter_shapes(model)] != [list(s) for s in metadata["parameter_shapes"]]:
        raise MLPUtilsError("The metadata parameter shapes do not match the rebuilt architecture.")

    set_model_parameters(model, [t.numpy() for t in state.values()])
    model.to(device)
    model.eval()
    return model, metadata


# ---------------------------------------------------------------------------
# Self-check (real checks, executed when YOU run it)
# ---------------------------------------------------------------------------
def run_self_check(input_dim: int = 20, model_name: str = None) -> list:
    """Run parameter export/import checks. Returns a list of {check, passed, detail}.

    Without model_name a freshly built model is used. With model_name, the saved
    model models/baseline/<model_name>.pt is checked. Temporary files are used
    for the save/load check, so no project file is changed.
    """
    results = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        results.append({"check": name, "passed": bool(condition), "detail": detail})

    def raises(function, *args) -> bool:
        try:
            function(*args)
        except (MLPUtilsError, ValueError):
            return True
        return False

    if model_name:
        reference, _ = load_mlp_model(get_mlp_model_path(model_name))
    else:
        reference = build_mlp(input_dim, seed=1)
    reference.eval()
    config = reference.get_config()
    width = config["input_dim"]

    x = torch.randn(8, width, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        reference_output = reference(x)
    check("forward pass gives one logit per record", tuple(reference_output.shape) == (8,),
          f"output shape {tuple(reference_output.shape)}")
    check("wrong input width is rejected", raises(reference, torch.randn(4, width + 1)))

    params = get_model_parameters(reference)
    shapes = get_parameter_shapes(reference)
    check("export gives float32 NumPy arrays",
          all(isinstance(p, np.ndarray) and p.dtype == np.float32 for p in params),
          f"{len(params)} arrays, {sum(p.size for p in params):,} values")
    check("exported shapes match the model", [tuple(p.shape) for p in params] == shapes)

    twin = build_mlp_from_config(config, seed=999)
    twin.eval()
    with torch.no_grad():
        check("a differently initialised model gives different output before import",
              not torch.equal(reference_output, twin(x)))
    set_model_parameters(twin, params)
    with torch.no_grad():
        check("after import both models give identical output", torch.equal(reference_output, twin(x)))
    check("shapes unchanged after import", [tuple(p.shape) for p in get_model_parameters(twin)] == shapes)

    wrong_shape = [p.copy() for p in params]
    wrong_shape[0] = wrong_shape[0][:-1]
    with_nan = [p.copy() for p in params]
    with_nan[0].flat[0] = np.nan
    check("wrong shape rejected", raises(set_model_parameters, twin, wrong_shape))
    check("NaN values rejected", raises(set_model_parameters, twin, with_nan))
    check("wrong number of arrays rejected", raises(set_model_parameters, twin, params[:-1]))
    check("integer arrays rejected", raises(set_model_parameters, twin, [p.astype(np.int32) for p in params]))
    with torch.no_grad():
        check("rejected imports leave the model unchanged", torch.equal(reference_output, twin(x)))

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "mlp_selfcheck.pt"
        names = [f"feature_{i}" for i in range(width)]
        save_mlp_model(reference, path, names, {"note": "self check"}, {"note": "self check"})
        loaded, metadata = load_mlp_model(path)
        with torch.no_grad():
            check("save then load reproduces identical output", torch.equal(reference_output, loaded(x)))
        check("metadata keeps feature names, order and architecture",
              metadata["feature_names"] == names and metadata["architecture"] == config)

    counts = [100, 300, 600]
    exported = [get_model_parameters(build_mlp_from_config(config, seed=s)) for s in (11, 12, 13)]
    averaged = [
        sum(exported[k][i].astype(np.float64) * counts[k] for k in range(3)) / sum(counts)
        for i in range(len(params))
    ]
    server_model = build_mlp_from_config(config, seed=0)
    set_model_parameters(server_model, averaged)           # float64 input is accepted and cast
    back = get_model_parameters(server_model)
    check("FedAvg-style weighted average can be imported (float64 -> float32)",
          all(np.allclose(a, b, atol=1e-6) for a, b in zip(averaged, back)))
    check("aggregated model has unchanged shapes", [tuple(p.shape) for p in back] == shapes)

    return results


def main(argv=None) -> int:
    """Command line entry point. Returns 0 when every check passed."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="python -m machine_learning.mlp_utils",
        description="FedShield MLP utilities: parameter export/import self-check.",
    )
    parser.add_argument("--self-check", action="store_true", help="run the export/import checks")
    parser.add_argument("--model-name", default=None, help="check a saved model (models/baseline/<name>.pt)")
    parser.add_argument("--input-dim", type=int, default=20, help="input size for a fresh model (default 20)")
    args = parser.parse_args(argv)
    if not args.self_check:
        parser.print_help()
        return 0
    try:
        results = run_self_check(args.input_dim, args.model_name)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1

    for row in results:
        detail = f"  ({row['detail']})" if row["detail"] else ""
        print(f"[{'PASS' if row['passed'] else 'FAIL'}] {row['check']}{detail}")
    failed = [r for r in results if not r["passed"]]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
    return 0 if not failed else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())