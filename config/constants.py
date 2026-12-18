"""
FedShield - constants.py

Fixed names, identifiers, labels and table names used by ALL modules.
Nothing in this file depends on the file system or on other project files,
so it is safe to import from anywhere.

Rule: never type a client ID, label name or table name by hand elsewhere.
Import it from here instead.
"""

# ---------------------------------------------------------------------------
# Application information
# ---------------------------------------------------------------------------
APP_NAME = "FedShield"
APP_FULL_NAME = (
    "FedShield - Privacy-Preserving Collaborative Cyber Threat Detection "
    "Using Federated Learning"
)
APP_VERSION = "0.1.0"

# ---------------------------------------------------------------------------
# Federated clients (participating organizations)
# ---------------------------------------------------------------------------
CLIENT_COLLEGE_A = "college_a"
CLIENT_COLLEGE_B = "college_b"
CLIENT_ORG_C = "org_c"

# Order matters: this order is used for training, tables and charts.
CLIENT_IDS = [CLIENT_COLLEGE_A, CLIENT_COLLEGE_B, CLIENT_ORG_C]
NUM_CLIENTS = len(CLIENT_IDS)

# Human-readable names shown in the dashboard
CLIENT_DISPLAY_NAMES = {
    CLIENT_COLLEGE_A: "College A",
    CLIENT_COLLEGE_B: "College B",
    CLIENT_ORG_C: "Organization C",
}

# Organization types
ORG_TYPE_COLLEGE = "college"
ORG_TYPE_ENTERPRISE = "organization"

# ---------------------------------------------------------------------------
# Dataset information
# ---------------------------------------------------------------------------
DATASET_SOURCE_SYNTHETIC = "synthetic"
DATASET_SOURCE_CICIDS2017 = "cicids2017"
DATASET_SOURCES = [DATASET_SOURCE_SYNTHETIC, DATASET_SOURCE_CICIDS2017]

# Name of the label column (after stripping spaces from CICIDS2017 headers)
LABEL_COLUMN = "Label"

# File names (the folders come from settings.py)
SYNTHETIC_DATASET_FILENAME = "synthetic_traffic.csv"
CLIENT_TRAIN_FILENAME = "train.csv"
CLIENT_TEST_FILENAME = "test.csv"
GLOBAL_TEST_FILENAME = "global_test.csv"
SCALER_FILENAME = "scaler.joblib"
FEATURE_NAMES_FILENAME = "feature_names.json"

# Model file names
RANDOM_FOREST_FILENAME = "random_forest.joblib"
GLOBAL_MLP_FILENAME = "global_mlp.pt"
LOCAL_MLP_FILENAME = "local_mlp.pt"

# ---------------------------------------------------------------------------
# Classification labels
# ---------------------------------------------------------------------------
TASK_BINARY = "binary"
TASK_MULTICLASS = "multiclass"
DEFAULT_CLASSIFICATION_TASK = TASK_BINARY

LABEL_BENIGN = "Benign"
LABEL_ATTACK = "Attack"

# Binary task: index 0 = Benign, index 1 = Attack
BINARY_LABELS = [LABEL_BENIGN, LABEL_ATTACK]

# Multi-class task (grouped attack families)
MULTICLASS_LABELS = [
    "Benign",
    "DoS_DDoS",
    "PortScan",
    "Brute_Force",
    "Web_Attack",
    "Botnet",
    "Other_Attack",
]

# Maps a raw CICIDS2017 label to its attack family.
# Keys are lower-case with spaces stripped. Web-attack labels in the original
# CSVs contain a non-standard dash character, so data code must also match
# any label that starts with "web attack" (see get_attack_family below).
RAW_LABEL_TO_FAMILY = {
    "benign": "Benign",
    "dosHulk".lower(): "DoS_DDoS",
    "ddos": "DoS_DDoS",
    "dosgoldeneye": "DoS_DDoS",
    "dosslowloris": "DoS_DDoS",
    "dosslowhttptest": "DoS_DDoS",
    "portscan": "PortScan",
    "ftp-patator": "Brute_Force",
    "ssh-patator": "Brute_Force",
    "bot": "Botnet",
    "infiltration": "Other_Attack",
    "heartbleed": "Other_Attack",
}


def get_attack_family(raw_label: str) -> str:
    """Convert a raw CICIDS2017 label (e.g. 'DoS Hulk') to its attack family."""
    cleaned = str(raw_label).strip().lower()
    if cleaned.startswith("web attack"):
        return "Web_Attack"
    key = cleaned.replace(" ", "")
    # Unknown labels are treated as 'Other_Attack' so no row is silently lost.
    return RAW_LABEL_TO_FAMILY.get(key, "Other_Attack")


def get_class_labels(task: str = DEFAULT_CLASSIFICATION_TASK) -> list:
    """Return the ordered label names for the given task ('binary' or 'multiclass')."""
    if task == TASK_MULTICLASS:
        return list(MULTICLASS_LABELS)
    return list(BINARY_LABELS)


# ---------------------------------------------------------------------------
# Model types and training run types
# ---------------------------------------------------------------------------
MODEL_RANDOM_FOREST = "random_forest"
MODEL_MLP = "mlp"

RUN_TYPE_BASELINE = "baseline"      # centralized Random Forest
RUN_TYPE_LOCAL = "local"            # local-only MLP of one client
RUN_TYPE_FEDERATED = "federated"    # FedAvg global MLP

RUN_STATUS_PENDING = "pending"
RUN_STATUS_RUNNING = "running"
RUN_STATUS_COMPLETED = "completed"
RUN_STATUS_FAILED = "failed"

# ---------------------------------------------------------------------------
# Federated learning constants
# ---------------------------------------------------------------------------
STRATEGY_FEDAVG = "fedavg"
PARTITION_IID = "iid"
PARTITION_NON_IID = "non_iid"       # clients see different attack mixes

# Keys that every metrics dictionary must contain
METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "loss"]

# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
SEVERITY_LOW = "low"
SEVERITY_MEDIUM = "medium"
SEVERITY_HIGH = "high"
SEVERITY_CRITICAL = "critical"
SEVERITY_LEVELS = [SEVERITY_LOW, SEVERITY_MEDIUM, SEVERITY_HIGH, SEVERITY_CRITICAL]

ALERT_STATUS_NEW = "new"
ALERT_STATUS_ACKNOWLEDGED = "acknowledged"
ALERT_STATUS_RESOLVED = "resolved"

# Default severity for each attack family (used by the alert service)
FAMILY_SEVERITY = {
    "Benign": SEVERITY_LOW,
    "PortScan": SEVERITY_MEDIUM,
    "Brute_Force": SEVERITY_HIGH,
    "Web_Attack": SEVERITY_HIGH,
    "Botnet": SEVERITY_HIGH,
    "DoS_DDoS": SEVERITY_CRITICAL,
    "Other_Attack": SEVERITY_HIGH,
    "Attack": SEVERITY_HIGH,    # used when the task is binary
}

# ---------------------------------------------------------------------------
# Database table names
# ---------------------------------------------------------------------------
TABLE_ORGANIZATIONS = "organizations"
TABLE_DATASETS = "datasets"
TABLE_TRAINING_RUNS = "training_runs"
TABLE_ROUND_METRICS = "round_metrics"
TABLE_MODEL_REGISTRY = "model_registry"
TABLE_DETECTIONS = "detections"
TABLE_ALERTS = "alerts"

ALL_TABLES = [
    TABLE_ORGANIZATIONS,
    TABLE_DATASETS,
    TABLE_TRAINING_RUNS,
    TABLE_ROUND_METRICS,
    TABLE_MODEL_REGISTRY,
    TABLE_DETECTIONS,
    TABLE_ALERTS,
]

# ---------------------------------------------------------------------------
# Streamlit session-state keys (so every page uses identical names)
# ---------------------------------------------------------------------------
SESSION_SELECTED_DATASET = "selected_dataset"
SESSION_LAST_RUN_ID = "last_run_id"