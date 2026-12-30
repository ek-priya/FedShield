# FedShield – Project Specification

**Full title:** FedShield – Privacy-Preserving Collaborative Cyber Threat Detection Using Federated Learning
**Type:** Final-year B.Tech (CSE) major project
**Environment:** Windows 10/11, Python 3.11, Visual Studio Code

> This document is the single source of truth. Every module written in later phases MUST follow it.

---

## 1. Project Objective

Build one integrated application that lets several organizations jointly train a network
intrusion-detection model **without sharing raw network traffic data**. Only model
parameters (weights) leave each organization. The application includes data management,
preprocessing, baseline and neural models, federated training, threat detection,
alerting, analytics and a dashboard.

## 2. Problem Statement

Cyber-attack patterns are seen by many organizations, but each organization has only a
partial view. Training a strong detector needs pooled data, yet network logs contain
sensitive information (IP addresses, usage patterns), so organizations cannot legally or
ethically centralize them. Models trained on one organization's data alone generalize
poorly to attacks seen elsewhere.

## 3. Proposed Solution

Use **Federated Learning (FL)**. Each organization trains a local model on its own data.
A central server combines the local weights using **Federated Averaging (FedAvg)** into a
global model, sends it back, and repeats for several rounds. The result is a global
detector that has learned from all participants while raw data stays local.

Comparisons shown in the dashboard:
1. Centralized Random Forest baseline (pooled data – reference only).
2. Local-only MLP per organization.
3. Federated global MLP (FedAvg).

## 4. Technology Stack

| Purpose | Technology |
|---|---|
| Language | Python 3.11 |
| Dashboard | Streamlit |
| Data handling | Pandas, NumPy |
| Classical ML / metrics / preprocessing | Scikit-learn (Random Forest, StandardScaler, metrics) |
| Neural network | PyTorch (CPU) |
| Federated learning | Flower (`flwr`) + FedAvg |
| Charts | Plotly (dashboard), Matplotlib (saved report figures) |
| Database | SQLite via Python's built-in `sqlite3` |
| Model/scaler persistence | Joblib (sklearn objects), `torch.save` (MLP state_dict) |
| Testing | Pytest |
| Config | python-dotenv (optional `.env`) |
| Dataset | CICIDS2017 (primary) + synthetic sample generator (testing) |

## 5. System Architecture

Four layers, each in its own package. Dependencies point **downward only**.

```
┌──────────────────────────────────────────────┐
│ frontend/            (Streamlit UI)          │
├──────────────────────────────────────────────┤
│ backend/             (services, database,    │
│                       data, preprocessing,   │
│                       alerts, analytics)     │
├──────────────────────────────────────────────┤
│ federated_learning/  (clients, server,       │
│                       FedAvg orchestration)  │
├──────────────────────────────────────────────┤
│ machine_learning/    (RF, MLP, train/eval)   │
├──────────────────────────────────────────────┤
│ config/              (settings, constants)   │
└──────────────────────────────────────────────┘
```

Rules:
- `config` imports nothing from the project (except `settings` imports `constants`).
- `machine_learning` imports only `config`.
- `federated_learning` imports `config` and `machine_learning`.
- `backend` imports `config`, `machine_learning`, `federated_learning`.
- `frontend` imports only from `backend` (never directly from ML/FL internals) and `config`.

## 6. Folder Structure

```
FedShield/
├── PROJECT_SPEC.md
├── requirements.txt
├── .gitignore
├── .env.example
├── config/
│   ├── __init__.py
│   ├── settings.py            # paths + default configs
│   └── constants.py           # names, IDs, labels, table names
├── backend/                   # (later phases)
│   ├── database.py            # SQLite connection + schema creation
│   ├── organization_service.py
│   ├── dataset_service.py
│   ├── synthetic_data.py      # synthetic sample generator
│   ├── data_loader.py         # CICIDS2017 loading/cleaning
│   ├── preprocessing.py       # preprocessing pipeline
│   ├── partitioning.py        # splits data between 3 organizations
│   ├── training_service.py    # runs baseline / local / federated training
│   ├── detection_service.py   # threat detection on new traffic
│   ├── alert_service.py       # security alerts
│   └── analytics_service.py   # metrics and comparisons
├── machine_learning/          # (later phases)
│   ├── random_forest_model.py
│   ├── mlp_model.py
│   ├── trainer.py             # local PyTorch train/evaluate loops
│   └── metrics.py
├── federated_learning/        # (later phases)
│   ├── parameters.py          # get/set weights helpers
│   ├── client.py              # Flower NumPyClient
│   ├── server.py              # FedAvg strategy + orchestration
│   └── runner.py              # runs a full FL experiment
├── frontend/
│   ├── __init__.py
│   ├── app.py                 # Streamlit entry point (later)
│   ├── pages/                 # one file per dashboard page
│   └── components/            # reusable UI pieces
├── tests/                     # pytest files: test_<module>.py
├── data/
│   ├── raw/cicids2017/        # user places original CSVs here
│   ├── sample/                # synthetic data
│   ├── processed/             # cleaned + preprocessed arrays
│   └── clients/<client_id>/   # per-organization private data
├── models/
│   ├── baseline/              # Random Forest
│   ├── global/                # federated global MLP
│   ├── local/<client_id>/     # local-only MLPs
│   └── preprocessing/         # scaler, feature list
├── database/                  # fedshield.db
├── logs/
└── reports/                   # saved figures / exports
```

## 7. Data Flow Between Modules

```
CICIDS2017 CSVs  or  Synthetic generator
          │
          ▼
 data_loader  ──►  cleaned DataFrame
          │
          ▼
 preprocessing (fit on training data only) ──► X, y + saved scaler/features
          │
          ▼
 partitioning ──► 3 private datasets (college_a, college_b, org_c)
          │
   ┌──────┴──────────────────────────────┐
   ▼                                     ▼
 Random Forest (pooled, reference)   Federated Learning (3 clients + server)
   │                                     │
   └────────────► evaluation (metrics) ◄─┘
                         │
                         ▼
        SQLite (runs, metrics, alerts) ──► Streamlit dashboard
                         ▲
 detection_service (new traffic + global model) ──► alert_service
```

## 8. Three-Client Federated Learning Workflow

Participants: `college_a`, `college_b`, `org_c`.

1. **Setup:** global MLP is initialized on the server (same architecture as clients).
2. **Round r (repeated R times):**
   1. Server sends current global weights to each client.
   2. Each client loads weights into its local MLP and trains for `local_epochs` on its
      **own private data only**.
   3. Each client returns `(updated_weights, num_training_samples, metrics)`.
   4. Server aggregates with **FedAvg**:
      `w_global = Σ (n_k / n_total) · w_k`
   5. Server evaluates the new global model on the shared global test set.
   6. Round metrics are stored in SQLite.
3. **Finish:** final global weights are saved to `models/global/`.

Execution mode (decision): by default the three clients run **in one Python process**
using Flower's `NumPyClient` interface and Flower's `FedAvg` strategy logic, driven by
`federated_learning/runner.py`. This avoids Ray (poor Windows support) and works inside
Streamlit. A multi-process gRPC mode (server + 3 terminals) may be added later behind the
same `client.py`/`server.py` interfaces without changing other modules.

Only weights and sample counts are exchanged. Raw data never moves between clients.

## 9. MLP Model Interface

File: `machine_learning/mlp_model.py`

```python
class MLPClassifier(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple = (64, 32),
                 num_classes: int = 2, dropout: float = 0.2) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor:   # returns raw logits
        ...

def build_mlp(input_dim: int, num_classes: int = 2, hidden_dims: tuple = (64, 32),
              dropout: float = 0.2) -> MLPClassifier: ...
def save_mlp(model: MLPClassifier, path: Path, metadata: dict) -> None: ...
def load_mlp(path: Path) -> MLPClassifier: ...
```

File: `federated_learning/parameters.py`

```python
def get_model_parameters(model) -> list[np.ndarray]: ...        # state_dict order
def set_model_parameters(model, parameters: list[np.ndarray]) -> None: ...
```

Rules:
- Input is `float32` tensor of shape `(batch, input_dim)`; output is **logits** of shape
  `(batch, num_classes)`. No softmax inside the model.
- Loss is `CrossEntropyLoss`; predictions via `argmax`; probabilities via `softmax` outside the model.
- All clients and the server MUST build the model with identical `input_dim`,
  `hidden_dims`, `num_classes`.
- Weight order = `model.state_dict()` order. Never reorder.

## 10. Data Preprocessing Contract

File: `backend/preprocessing.py`

Input: raw/clean `pandas.DataFrame` with CICIDS2017 columns and a `Label` column.

Steps (fixed order):
1. Strip whitespace from column names.
2. Drop duplicate rows.
3. Replace `inf` / `-inf` with `NaN`, then drop rows containing `NaN`.
4. Map raw labels to the task labels (see `constants.py`; default **binary**: Benign/Attack).
5. Split train/test (stratified, `TEST_SIZE`, `RANDOM_SEED`).
6. Fit `StandardScaler` on **train only**; transform train and test.
7. Save scaler and ordered feature list to `models/preprocessing/`.

Output contract:
- `X`: `numpy.ndarray`, `float32`, shape `(n_samples, n_features)`
- `y`: `numpy.ndarray`, `int64`, shape `(n_samples,)`, values `0 … num_classes-1`
- `feature_names`: `list[str]` (same order as columns of `X`)
- Label index mapping comes from `constants.py` (`0 = Benign`, `1 = Attack` for binary).
- The **same fitted scaler** is used by every client, the Random Forest and detection
  (simplification for the project; documented limitation: scaler statistics are computed
  on the pooled training data in the simulation).
- The synthetic generator MUST produce a DataFrame with the same format as CICIDS2017
  (stripped columns, `Label` column), so the same pipeline handles both.

## 11. Database Design Overview

SQLite file: `database/fedshield.db` (created by `backend/database.py`).
Table names are defined in `constants.py`.

| Table | Purpose | Main columns |
|---|---|---|
| `organizations` | The participating organizations | id, client_id (unique), name, org_type, description, created_at |
| `datasets` | Registered datasets/partitions | id, name, source (`synthetic`/`cicids2017`), file_path, num_rows, num_features, organization_id (nullable), created_at |
| `training_runs` | One row per training experiment | id, run_type (`baseline`/`local`/`federated`), model_type, config_json, status, started_at, finished_at |
| `round_metrics` | Per-round, per-client or global metrics | id, run_id, round_number, client_id (nullable = global), accuracy, precision, recall, f1, loss, num_samples |
| `model_registry` | Saved model files | id, run_id, model_type, file_path, created_at |
| `detections` | Individual predictions on traffic | id, model_id, predicted_label, confidence, features_json, detected_at |
| `alerts` | Security alerts raised from detections | id, detection_id, severity, category, message, status, created_at |

All primary keys are `INTEGER PRIMARY KEY AUTOINCREMENT`. Foreign keys enabled
(`PRAGMA foreign_keys = ON`). Timestamps stored as ISO-8601 text (UTC).

## 12. Function and Module Naming Conventions

- Files/modules/functions/variables: `snake_case`. Classes: `PascalCase`. Constants: `UPPER_SNAKE_CASE`.
- Client IDs (exact strings): `college_a`, `college_b`, `org_c`.
- Service modules end in `_service.py`; test files are `tests/test_<module>.py`.
- Verb prefixes: `load_`, `save_`, `build_`, `train_`, `evaluate_`, `get_`, `set_`, `create_`, `list_`, `insert_`, `update_`.
- Every public function has type hints and a one-line docstring.
- Metric dictionaries always use the keys: `accuracy`, `precision`, `recall`, `f1`, `loss`.
- Every module obtains paths ONLY from `config.settings`, and names/labels ONLY from `config.constants`.
- Imports are absolute from the project root (e.g. `from config.settings import MODEL_DIR`).
  Run everything from the `FedShield/` root folder.

## 13. Important Integration Rules

1. One application, one architecture – do not create parallel structures.
2. No hard-coded paths, client IDs, label names or table names; import them from `config`.
3. Never modify a completed file unless a bug is found; if an interface must change,
   update this spec first.
4. Raw client data must never be passed between clients or to the server; only weights,
   sample counts and metrics.
5. All randomness uses `RANDOM_SEED` from settings (set for NumPy, PyTorch, sklearn).
6. Metrics are real computed values only – never hard-coded or fabricated.
7. The frontend calls `backend` service functions only; it contains no ML logic.
8. Backend/ML modules must not import Streamlit.
9. Services return plain Python types (dict, list, DataFrame) – not Streamlit objects.
10. Missing dependency modules are described by an interface (signature + docstring) in the
    phase that first needs them, and listed under "Dependencies" in that phase's output.
11. Every module ships with beginner-friendly comments and a pytest file when feasible.

## 14. Dependency and Compatibility Decisions

- **Python 3.11 (64-bit)** – supported by every pinned package.
- **NumPy 1.26.4** – Flower 1.9 requires `numpy<2`; PyTorch 2.3 and the other libraries work with it.
- **PyTorch 2.3.1 (CPU)** – the default PyPI wheel on Windows is CPU-only; no GPU is needed.
- **Flower 1.9.0 without `[simulation]` extra** – avoids Ray, which is unreliable on Windows.
  We only need the core API (`NumPyClient`, `FedAvg`).
- **protobuf** – left to pip's resolver: Flower needs `protobuf<5`, Streamlit allows `<6`; both accept 4.25.x.
- **Streamlit 1.36.0**, **Plotly 5.22.0**, **Matplotlib 3.9.0**, **Pandas 2.2.2**,
  **Scikit-learn 1.5.1**, **Joblib 1.4.2**, **Pytest 8.2.2**, **python-dotenv 1.0.1**.
- SQLite uses Python's built-in `sqlite3`; no ORM.
- Use a virtual environment (`.venv`). After install run `pip check` and report any conflict
  before continuing development.
- Versions are pinned for reproducibility; do not upgrade individual packages without
  re-checking compatibility and updating this section.

  ## 15. Phase 2 Addendum (data layer)
  
- `backend/dataset_manager.py` replaces the planned dataset_service / data_loader / partitioning modules.
- Synthetic generation is `scripts/generate_sample_data.py`; CICIDS2017 preparation is `scripts/prepare_dataset.py`.
- Dataset files hold `Label` as text (`BENIGN`/`ATTACK`, synthetic) or 0/1 (prepared CICIDS2017). After cleaning, `Label` is always int 0/1 (0 = Benign, 1 = Attack).
- Client files `data/clients/<id>/train.csv|test.csv` are CLEANED but UNSCALED. Scaling is applied at load time with the single shared preprocessor (`models/preprocessing/scaler.joblib`).
- `data/processed/global_test.csv` is the only pooled dataset written centrally (evaluation only). No pooled training file is saved.
- Identifier columns dropped: Flow ID, Source/Src IP, Destination/Dst IP, Source/Src Port, Timestamp, Unnamed: 0, SimillarHTTP.

## 16. Phase 3 Addendum (Random Forest baseline)

- Files: machine_learning/random_forest.py, evaluate_model.py, train_model.py, predict.py
  (replace the planned random_forest_model.py / trainer.py / metrics.py).
- random_forest.py and evaluate_model.py import only `config`. train_model.py and predict.py may also
  import backend.preprocessing and backend.dataset_manager (data layer; they never import ML code).
- The RF uses cleaned but UNSCALED features. Train/test split = backend.dataset_manager.split_dataset
  (same seed/test size/stratification as `dataset_manager build`), so the RF test set is built the same way
  as data/processed/global_test.csv.
- Artifacts (default model name `random_forest`):
  models/baseline/<name>.joblib, <name>_metadata.json, <name>_metrics.json;
  reports/<name>_confusion_matrix.png, reports/<name>_feature_importance.png.
- Model bundle (joblib dict): format_version, model_type, model, feature_names (ordered), class_names,
  label_column, hyperparameters, training_info.
- evaluate_model.evaluate_binary_classifier(y_true, y_pred, y_proba) is model-agnostic and will be reused
  for the MLP. Its result includes the spec keys accuracy, precision, recall, f1, loss.
- Prepared CICIDS2017 file: data/processed/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_prepared.csv

## 17. Phase 4 Addendum (PyTorch MLP)

- Files: machine_learning/mlp_model.py, mlp_utils.py, train_mlp.py, evaluate_mlp.py.
- MLPClassifier(input_dim, hidden_dims=(128, 64, 32), dropout=0.2): Linear+ReLU+Dropout blocks, ONE output logit.
  forward(x[batch, input_dim]) -> logits of shape (batch,). No sigmoid/softmax inside the model. No BatchNorm,
  so state_dict() contains only trainable parameters.
- Loss BCEWithLogitsLoss (optional pos_weight), optimizer Adam, P(ATTACK) = sigmoid(logit), default threshold 0.5.
  This replaces the CrossEntropyLoss / num_classes interface of section 9 (binary task only).
- Federated parameter exchange: mlp_utils.get_model_parameters(model) -> list[np.ndarray] (float32, order of
  model.named_parameters() == state_dict order); set_model_parameters(model, params) validates count, shape,
  dtype and finiteness BEFORE changing the model. These lists are Flower NDArrays.
- Local training: train_mlp.train_mlp(model, X, y, config) is used by both standalone training and (Phase 5)
  Flower clients. It returns num_samples and the per-epoch loss history.
- Artifacts (name must start with "mlp", default "mlp_baseline") in models/baseline/:
  <name>.pt (state_dict only), <name>_metadata.json, <name>_history.json, <name>_metrics.json,
  <name>_preprocessor.joblib, <name>_feature_names.json. Plots in reports/.
- The held-out test split is the same as for the Random Forest (same split function, seed and test size).

## 18. Phase 5 Addendum (Flower + FedAvg)

- Files: federated_learning/model_utils.py, strategy.py, client.py, server.py, training_manager.py.
- federated_learning may import backend.preprocessing and backend.dataset_manager (data layer only).
- Flower 1.9.0 core API, no Ray. training_manager launches 1 server + 3 client PROCESSES
  (python -m federated_learning.server / .client) on 127.0.0.1. Logs: logs/federated/<run_id>/.
- Server: FedAvg subclass (FedShieldFedAvg) that calls Flower's real FedAvg aggregation (weights = local
  training examples) and only RECORDS results. Server-side evaluation uses data/processed/global_test.csv.
- Clients read ONLY data/clients/<client_id>/train.csv, scale with the shared preprocessor, and keep 10% of
  those rows in memory as local validation. Only parameters, sample counts and scalar metrics are sent.
- Outputs: models/global/global_mlp.pt (+ _metadata.json), models/global/federated_history.json (written only
  on success), logs/federated/<run_id>/{run_config.json, history.json, server.log, client_<id>.log}.
- Only one dataset can be "prepared" at a time (dataset_manager build overwrites data/clients/*).

## 19. Phase 6 Addendum (integration)

- Files: scripts/run_federated_training.py, federated_learning/experiment_manager.py, federated_learning/evaluation.py.
  training_manager.py (Phase 5) is reused unchanged and is still the only code that starts Flower.
- Experiments: reports/experiments/<experiment_id>/{experiment.json, federated_history.json,
  final_global_evaluation.json, final_global_confusion_matrix.png, final_global_training_rounds.png}.
  experiment_id = exp_YYYYMMDD_HHMMSS_<4 hex>; the folder is created with exist_ok=False, so records are never overwritten.
- Per-experiment model: models/global/experiments/<experiment_id>/global_mlp.pt (+ _metadata.json).
  The newest successful model is optionally copied to models/global/global_mlp.pt ("promoted").
- Final evaluation set: data/processed/global_test.csv (held-out split created in Phase 2 before data was
  distributed; never used for local training or for fitting the preprocessor).
- experiment_manager.run_experiment() is the single entry point for the future Streamlit page; it returns the
  JSON-serializable experiment record and never raises on training failure (status == "failed").
- The deep data check reads client files inside the coordinator process. This is a one-laptop simulation
  convenience; only counts are kept. Disable it with --no-deep-check.

  ## 20. Phase 7 Addendum (SQLite)

- Files: backend/database.py, organization_manager.py, alert_manager.py (alerts + detections),
  experiment_store.py, tests/test_database.py. Schema version 1 (PRAGMA user_version).
- Tables: organizations, experiments, training_rounds, detections, alerts. This REPLACES the table list of section 11
  (datasets, training_runs, round_metrics, model_registry are not created). Table names for organizations/detections/alerts
  still come from constants.py.
- Alert severities LOW|MEDIUM|HIGH|CRITICAL and statuses OPEN|ACKNOWLEDGED|RESOLVED are stored upper-case; input is case-insensitive.
- Experiment statuses are lower-case (created|running|completed|failed), identical to experiment.json.
- experiment.json stays the source of truth; save_experiment() mirrors every state into SQLite (idempotent upsert).
- No traffic rows, client datasets or secrets are ever stored in SQLite.

## 21. Phase 8 Addendum (services)

- Frontend calls ONLY backend/*_service.py (and may catch backend.service_common.ServiceError). It never imports
  database, *_manager, machine_learning or federated_learning.
- Errors: InvalidInputError | NotFoundError | UnavailableError | BusyError | DatabaseServiceError | OperationFailedError,
  each with .code, .message (project/home paths redacted), .details, .to_dict().
- Model ids: random_forest:<name> | mlp:<name> | global_mlp | global_mlp:<experiment_id>.
- Dataset ids: synthetic | cicids2017 | <plain csv file name found in data/sample or data/processed>.
- Detection = offline analysis of supplied records. Rows are never stored; only label, confidence, org, experiment.
- Alert severity (alert_service): CRITICAL >= 0.99, HIGH >= 0.90, MEDIUM >= 0.75, else LOW, from the model's attack
  confidence only (configurable). Benign detections never raise alerts.

  ## 22. Phase 10 Addendum (main application)
  
- Entry point: `python -m streamlit run app.py` from the project root. app.py is the only file that calls st.set_page_config.
- Navigation: sidebar st.radio (key "fs_page") over a registry of 8 pages -> frontend.<module>.render_page(), imported lazily
  per page so one broken page cannot take down the others.
- Startup: ensure_directories(), database.ensure_database() (every rerun, cheap), organization_service.ensure_default_organizations()
  (once per session). Failure shows a redacted message and a Retry button; nothing is rendered until it succeeds.
- Programmatic navigation: set st.session_state["fs_goto"] = "<page label>" then st.rerun().
- Logs: logs/fedshield_app.log (rotating). Users never see tracebacks or local paths.