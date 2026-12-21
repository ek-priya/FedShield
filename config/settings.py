"""
FedShield - settings.py

Central place for:
  * folder and file paths (Windows-safe, built with pathlib)
  * database location
  * default training / model / federated configuration
  * the three default organizations

Values can be overridden through environment variables or a ".env" file
(see .env.example). Defaults work without any configuration.

Usage in other modules:
    from config.settings import MODEL_DIR, get_training_config
"""

import os
from pathlib import Path

from config import constants as C

# python-dotenv is optional at import time: if it is not installed yet,
# the program still works using defaults and real environment variables.
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


# ---------------------------------------------------------------------------
# Project root (the "FedShield" folder). Path(__file__) works on Windows,
# and pathlib automatically uses backslashes there.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


# ---------------------------------------------------------------------------
# Small helpers to read environment variables safely
# ---------------------------------------------------------------------------
def _env_str(name: str, default: str) -> str:
    """Read a string environment variable, or return the default."""
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable, or return the default if invalid."""
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    """Read a float environment variable, or return the default if invalid."""
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# General settings
# ---------------------------------------------------------------------------
APP_ENV = _env_str("FEDSHIELD_ENV", "development")
LOG_LEVEL = _env_str("FEDSHIELD_LOG_LEVEL", "INFO")
RANDOM_SEED = _env_int("FEDSHIELD_RANDOM_SEED", 42)

# ---------------------------------------------------------------------------
# Dataset directories
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CICIDS_RAW_DIR = RAW_DATA_DIR / "cicids2017"      # put CICIDS2017 CSV files here
SAMPLE_DATA_DIR = DATA_DIR / "sample"             # synthetic data
PROCESSED_DATA_DIR = DATA_DIR / "processed"       # cleaned / preprocessed data
CLIENT_DATA_DIR = DATA_DIR / "clients"            # private data of each client

SYNTHETIC_DATASET_PATH = SAMPLE_DATA_DIR / C.SYNTHETIC_DATASET_FILENAME
GLOBAL_TEST_PATH = PROCESSED_DATA_DIR / C.GLOBAL_TEST_FILENAME

# ---------------------------------------------------------------------------
# Model directories
# ---------------------------------------------------------------------------
MODEL_DIR = PROJECT_ROOT / "models"
BASELINE_MODEL_DIR = MODEL_DIR / "baseline"
GLOBAL_MODEL_DIR = MODEL_DIR / "global"
LOCAL_MODEL_DIR = MODEL_DIR / "local"
PREPROCESSOR_DIR = MODEL_DIR / "preprocessing"

SCALER_PATH = PREPROCESSOR_DIR / C.SCALER_FILENAME
FEATURE_NAMES_PATH = PREPROCESSOR_DIR / C.FEATURE_NAMES_FILENAME
RANDOM_FOREST_PATH = BASELINE_MODEL_DIR / C.RANDOM_FOREST_FILENAME
GLOBAL_MLP_PATH = GLOBAL_MODEL_DIR / C.GLOBAL_MLP_FILENAME

# ---------------------------------------------------------------------------
# Database, logs, reports
# ---------------------------------------------------------------------------
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_PATH = DATABASE_DIR / _env_str("FEDSHIELD_DB_NAME", "fedshield.db")

LOG_DIR = PROJECT_ROOT / "logs"
REPORT_DIR = PROJECT_ROOT / "reports"


# ---------------------------------------------------------------------------
# Per-client path helpers
# ---------------------------------------------------------------------------
def get_client_data_dir(client_id: str) -> Path:
    """Return the private data folder of one client (e.g. data/clients/college_a)."""
    return CLIENT_DATA_DIR / client_id


def get_client_model_dir(client_id: str) -> Path:
    """Return the local model folder of one client (e.g. models/local/college_a)."""
    return LOCAL_MODEL_DIR / client_id


def get_client_train_path(client_id: str) -> Path:
    """Return the path of a client's private training file."""
    return get_client_data_dir(client_id) / C.CLIENT_TRAIN_FILENAME


def get_client_test_path(client_id: str) -> Path:
    """Return the path of a client's private test file."""
    return get_client_data_dir(client_id) / C.CLIENT_TEST_FILENAME


def get_client_model_path(client_id: str) -> Path:
    """Return the file path of a client's local-only MLP."""
    return get_client_model_dir(client_id) / C.LOCAL_MLP_FILENAME


# ---------------------------------------------------------------------------
# Default configurations (functions return copies so callers can edit freely)
# ---------------------------------------------------------------------------
SYNTHETIC_ROWS = _env_int("FEDSHIELD_SYNTHETIC_ROWS", 6000)

_PREPROCESSING_CONFIG = {
    "task": C.DEFAULT_CLASSIFICATION_TASK,   # binary by default
    "test_size": 0.2,
    "random_seed": RANDOM_SEED,
    "label_column": C.LABEL_COLUMN,
}

_MODEL_CONFIG = {
    "hidden_dims": (128, 64, 32),
    "dropout": 0.2,
    # input_dim and num_classes are known only after preprocessing
}

_RANDOM_FOREST_CONFIG = {
    "n_estimators": 100,
    "max_depth": None,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

_TRAINING_CONFIG = {
    "batch_size": _env_int("FEDSHIELD_BATCH_SIZE", 64),
    "learning_rate": _env_float("FEDSHIELD_LEARNING_RATE", 0.001),
    "local_epochs": _env_int("FEDSHIELD_LOCAL_EPOCHS", 2),
    "random_seed": RANDOM_SEED,
}

_FEDERATED_CONFIG = {
    "strategy": C.STRATEGY_FEDAVG,
    "num_rounds": _env_int("FEDSHIELD_FL_ROUNDS", 5),
    "num_clients": C.NUM_CLIENTS,
    "client_ids": list(C.CLIENT_IDS),
    "partition": C.PARTITION_NON_IID,
    "server_address": _env_str("FEDSHIELD_SERVER_ADDRESS", "127.0.0.1:8080"),
}


def get_preprocessing_config() -> dict:
    """Return a copy of the default preprocessing configuration."""
    return dict(_PREPROCESSING_CONFIG)


def get_model_config() -> dict:
    """Return a copy of the default MLP architecture configuration."""
    return dict(_MODEL_CONFIG)


def get_random_forest_config() -> dict:
    """Return a copy of the default Random Forest configuration."""
    return dict(_RANDOM_FOREST_CONFIG)


def get_training_config() -> dict:
    """Return a copy of the default local training configuration."""
    return dict(_TRAINING_CONFIG)


def get_federated_config() -> dict:
    """Return a copy of the default federated learning configuration."""
    config = dict(_FEDERATED_CONFIG)
    config["client_ids"] = list(_FEDERATED_CONFIG["client_ids"])
    return config


# ---------------------------------------------------------------------------
# The three default organizations
# ---------------------------------------------------------------------------
DEFAULT_ORGANIZATIONS = [
    {
        "client_id": C.CLIENT_COLLEGE_A,
        "name": C.CLIENT_DISPLAY_NAMES[C.CLIENT_COLLEGE_A],
        "org_type": C.ORG_TYPE_COLLEGE,
        "description": "Engineering college participating in collaborative threat detection.",
    },
    {
        "client_id": C.CLIENT_COLLEGE_B,
        "name": C.CLIENT_DISPLAY_NAMES[C.CLIENT_COLLEGE_B],
        "org_type": C.ORG_TYPE_COLLEGE,
        "description": "Second college with a different network usage profile.",
    },
    {
        "client_id": C.CLIENT_ORG_C,
        "name": C.CLIENT_DISPLAY_NAMES[C.CLIENT_ORG_C],
        "org_type": C.ORG_TYPE_ENTERPRISE,
        "description": "Private organization contributing enterprise network traffic.",
    },
]


def get_default_organizations() -> list:
    """Return a copy of the three default organizations."""
    return [dict(org) for org in DEFAULT_ORGANIZATIONS]


# ---------------------------------------------------------------------------
# Folder creation
# ---------------------------------------------------------------------------
def ensure_directories() -> None:
    """Create every project folder that does not exist yet (safe to call repeatedly)."""
    folders = [
        DATA_DIR, RAW_DATA_DIR, CICIDS_RAW_DIR, SAMPLE_DATA_DIR,
        PROCESSED_DATA_DIR, CLIENT_DATA_DIR,
        MODEL_DIR, BASELINE_MODEL_DIR, GLOBAL_MODEL_DIR,
        LOCAL_MODEL_DIR, PREPROCESSOR_DIR,
        DATABASE_DIR, LOG_DIR, REPORT_DIR,
    ]
    for client_id in C.CLIENT_IDS:
        folders.append(get_client_data_dir(client_id))
        folders.append(get_client_model_dir(client_id))

    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)