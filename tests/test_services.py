"""
FedShield - tests/test_services.py

Tests for the Phase 8 service layer. Run from the FedShield folder:
    python -m pytest tests/test_services.py -v

SAFETY: every test uses a temporary SQLite file and temporary model/dataset/experiment folders. A module
fixture fails the run if the real FedShield database changed. Real Random Forest and MLP models are trained
on tiny made-up data (seconds); the federated TRAINING run itself is replaced by a recording fake, because it
starts Flower processes. Numbers inside metric files written below are arbitrary TEST VALUES, not results.
"""

import io
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from backend import alert_manager as am  # noqa: E402
from backend import (alert_service, dashboard_service, dataset_service, database as db, detection_service,  # noqa: E402
                     experiment_store as es, federated_service, model_service, organization_manager as om,
                     organization_service)
from backend import service_common as sc  # noqa: E402
from config import settings  # noqa: E402
from machine_learning.train_model import PREPARED_CICIDS2017_FILENAME  # noqa: E402

FEATURES = ["f1", "f2", "f3", "f4"]
ATTACK_ROW = {name: 6.0 for name in FEATURES}
BENIGN_ROW = {name: 0.0 for name in FEATURES}
EXPERIMENT_ID = "exp_20260101_120000_ab12"


def make_traffic(n_benign: int, n_attack: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = np.vstack([rng.normal(0.0, 1.0, (n_benign, 4)), rng.normal(5.0, 1.0, (n_attack, 4))])
    frame = pd.DataFrame(values, columns=FEATURES)
    frame["Label"] = ["BENIGN"] * n_benign + ["ATTACK"] * n_attack
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def records(n_attack: int, n_benign: int) -> pd.DataFrame:
    return pd.DataFrame([ATTACK_ROW] * n_attack + [BENIGN_ROW] * n_benign)


def phase6_record(status="completed", rounds=True, error=None):
    record = {
        "experiment_id": EXPERIMENT_ID, "status": status, "created_at": "2026-01-01T12:00:00+00:00",
        "started_at": "2026-01-01T12:00:01+00:00", "completed_at": None,
        "dataset": {"selection": "synthetic", "source_name": "synthetic", "partition_strategy": "non_iid"},
        "requested_config": {"num_rounds": 3},
        "training_config": {"strategy": "fedavg", "num_rounds": 3, "local_epochs": 1, "batch_size": 64,
                            "learning_rate": 0.001, "random_seed": 42},
        "rounds_requested": 3, "rounds_completed": 0, "rounds_table": [], "model": None,
        "final_evaluation": None, "error": error,
    }
    if rounds:
        record["rounds_completed"] = 2
        record["rounds_table"] = [
            {"round": 0, "aggregated": None, "accuracy": 0.5, "precision": 0.4, "recall": 0.6, "f1": 0.48, "loss": 0.9},
            {"round": 1, "aggregated": True, "clients_fit": 3, "total_training_examples": 900,
             "accuracy": 0.7, "precision": 0.6, "recall": 0.7, "f1": 0.65, "loss": 0.6},
            {"round": 2, "aggregated": True, "clients_fit": 3, "total_training_examples": 900,
             "accuracy": 0.8, "precision": 0.7, "recall": 0.8, "f1": 0.75, "loss": 0.4},
        ]
    if status == "completed":
        record["completed_at"] = "2026-01-01T12:10:00+00:00"
        record["model"] = {"path": f"models/global/experiments/{EXPERIMENT_ID}/global_mlp.pt"}
        record["final_evaluation"] = {"threshold": 0.5, "summary": {"accuracy": 0.8},
                                      "metrics": {"accuracy": 0.8, "precision": 0.7, "recall": 0.8, "f1": 0.75,
                                                  "roc_auc": 0.9, "confusion_matrix": [[8, 2], [1, 9]]}}
    return record


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def real_database_untouched():
    real = Path(settings.DATABASE_PATH)

    def snapshot():
        return (True, real.stat().st_mtime_ns, real.stat().st_size) if real.exists() else (False, None, None)

    before = snapshot()
    yield
    assert snapshot() == before, "A test touched the real FedShield database!"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Temporary database + temporary data/model/experiment folders for EVERY test."""
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "db" / "test.db")
    monkeypatch.setattr(db, "_INITIALIZED", set())
    sample, processed, raw = tmp_path / "data" / "sample", tmp_path / "data" / "processed", tmp_path / "data" / "raw"
    for folder in (sample, processed, raw):
        folder.mkdir(parents=True)
    monkeypatch.setattr(dataset_service, "SYNTHETIC_PATH", sample / "synthetic_traffic.csv")
    monkeypatch.setattr(dataset_service, "CICIDS_PREPARED_PATH", processed / PREPARED_CICIDS2017_FILENAME)
    monkeypatch.setattr(dataset_service, "CICIDS_RAW_PATH", raw / PREPARED_CICIDS2017_FILENAME.replace("_prepared", ""))
    monkeypatch.setattr(dataset_service, "EXTRA_DATASET_DIRS", (sample, processed))
    monkeypatch.setattr(dataset_service, "SHARED_SCALER_PATH", tmp_path / "models" / "scaler.joblib")
    monkeypatch.setattr(dataset_service, "get_dataset_info", lambda: {"prepared": False})
    monkeypatch.setattr(dataset_service, "_SUMMARY_CACHE", {})
    monkeypatch.setattr(model_service, "BASELINE_MODEL_DIR", tmp_path / "models" / "baseline")
    monkeypatch.setattr(model_service, "GLOBAL_MODEL_DIR", tmp_path / "models" / "global")
    monkeypatch.setattr(model_service, "GLOBAL_MLP_PATH", tmp_path / "models" / "global" / "global_mlp.pt")
    monkeypatch.setattr(model_service, "SHARED_SCALER_PATH", tmp_path / "models" / "preprocessing" / "scaler.joblib")
    monkeypatch.setattr(federated_service, "EXPERIMENT_DIR", tmp_path / "reports" / "experiments")
    model_service.clear_model_cache()
    return tmp_path


@pytest.fixture
def orgs():
    organization_service.ensure_default_organizations()
    return om.get_all_organizations()


@pytest.fixture
def rf_model(isolated):
    from machine_learning.random_forest import save_random_forest_model, train_random_forest
    frame = make_traffic(150, 150, seed=1)
    y = (frame["Label"] == "ATTACK").astype(int).to_numpy()
    bundle = train_random_forest(frame[FEATURES], y, {"n_estimators": 15, "random_state": 0, "n_jobs": 1})
    save_random_forest_model(bundle, model_service.BASELINE_MODEL_DIR / "rf_test.joblib")
    return "random_forest:rf_test"


@pytest.fixture
def global_model(isolated):
    pytest.importorskip("torch")
    from backend.preprocessing import fit_preprocessor, save_preprocessor
    from machine_learning.mlp_model import build_mlp
    from machine_learning.mlp_utils import save_mlp_model
    frame = make_traffic(100, 100, seed=2)
    frame["Label"] = (frame["Label"] == "ATTACK").astype(int)
    preprocessor = fit_preprocessor(frame)
    save_preprocessor(preprocessor, model_service.SHARED_SCALER_PATH, isolated / "models" / "preprocessing" / "f.json")
    model = build_mlp(len(FEATURES), (8, 4), 0.0, seed=0)          # untrained: only the plumbing is tested
    save_mlp_model(model, model_service.GLOBAL_MLP_PATH, list(preprocessor["feature_names"]),
                   {"note": "test"}, {"dataset_name": "test"}, {"federated": {"run_id": "test"}})
    return "global_mlp"


# ---------------------------------------------------------------------------
# Error model and helpers
# ---------------------------------------------------------------------------
def test_error_translation_and_message_redaction():
    assert isinstance(sc.translate_exception(om.OrganizationNotFoundError("x")), sc.NotFoundError)
    assert isinstance(sc.translate_exception(om.OrganizationError("x")), sc.InvalidInputError)
    assert isinstance(sc.translate_exception(db.DatabaseIntegrityError("x")), sc.DatabaseServiceError)
    assert isinstance(sc.translate_exception(FileNotFoundError("x")), sc.UnavailableError)
    unexpected = sc.translate_exception(RuntimeError("secret internal detail"))
    assert isinstance(unexpected, sc.OperationFailedError) and "secret internal detail" not in unexpected.message
    shown = sc.public_message(f"missing file {settings.PROJECT_ROOT}\\models\\x.pt")
    assert "<project>" in shown and str(settings.PROJECT_ROOT) not in shown
    error = sc.NotFoundError("gone")
    assert error.to_dict() == {"error": "not_found", "message": "gone", "details": {}}


def test_database_failure_becomes_database_service_error(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("a file, not a folder")
    monkeypatch.setattr(db, "DATABASE_PATH", blocker / "sub" / "x.db")
    with pytest.raises(sc.DatabaseServiceError):
        organization_service.get_organization(1)


def test_backend_package_exposes_lazy_service_names():
    import backend
    assert backend.get_dashboard_summary is dashboard_service.get_dashboard_summary
    assert backend.ServiceError is sc.ServiceError
    with pytest.raises(AttributeError):
        backend.does_not_exist


# ---------------------------------------------------------------------------
# Organization service
# ---------------------------------------------------------------------------
def test_get_organizations_creates_the_three_defaults_once():
    first = organization_service.get_organizations()
    second = organization_service.get_organizations()
    assert [o["organization_name"] for o in first] == ["College A", "College B", "Organization C"]
    assert len(second) == 3


def test_get_organization_and_not_found(orgs):
    assert organization_service.get_organization("college_a")["organization_name"] == "College A"
    assert organization_service.get_organization(orgs[1]["id"])["organization_code"] == "college_b"
    with pytest.raises(sc.NotFoundError):
        organization_service.get_organization("nobody")


def test_add_update_activate_deactivate(orgs):
    added = organization_service.add_organization("lab_z", "Lab Z", "college", "A lab")
    assert added["is_active"] is True
    with pytest.raises(sc.InvalidInputError):
        organization_service.add_organization("LAB_Z", "Other", "college")
    assert organization_service.update_organization("lab_z", name="Lab Zed")["organization_name"] == "Lab Zed"
    assert organization_service.update_organization("lab_z", description=None)["description"] is None
    kept = organization_service.update_organization("lab_z", name="Lab Zed 2")
    assert kept["organization_name"] == "Lab Zed 2"
    assert organization_service.deactivate_organization("lab_z")["is_active"] is False
    assert "lab_z" not in [o["organization_code"] for o in organization_service.get_organizations(active_only=True)]
    assert organization_service.activate_organization("lab_z")["is_active"] is True


def test_organization_statistics(orgs):
    detection = am.create_detection("college_a", 1, 0.95, model_type="mlp")
    alert_service.create_alert_for_detection(detection["id"])
    stats = organization_service.get_organization_statistics("college_a")
    assert stats["detections"]["attack"] == 1 and stats["alerts"]["open"] == 1
    assert stats["is_federated_participant"] is True and stats["local_dataset"]["available"] is False
    extra = organization_service.add_organization("lab_z", "Lab Z", "college")
    assert organization_service.get_organization_statistics(extra["id"])["is_federated_participant"] is False


# ---------------------------------------------------------------------------
# Dataset service
# ---------------------------------------------------------------------------
def test_dataset_listing_marks_missing_files_and_synthetic(isolated):
    make_traffic(60, 20).to_csv(dataset_service.SYNTHETIC_PATH, index=False)
    listing = {d["dataset_id"]: d for d in dataset_service.get_available_datasets()}
    assert listing["synthetic"]["exists"] and listing["synthetic"]["is_synthetic"] and listing["synthetic"]["notice"]
    assert listing["cicids2017"]["exists"] is False
    assert PREPARED_CICIDS2017_FILENAME in listing["cicids2017"]["path"]
    assert "cicids2017_prepared.csv" not in json.dumps(listing)
    assert listing["cicids2017"]["command_to_create"]


def test_extra_csv_is_listed_but_client_style_files_are_not(isolated):
    folder = dataset_service.EXTRA_DATASET_DIRS[1]
    make_traffic(30, 10).to_csv(folder / "my_data.csv", index=False)
    make_traffic(30, 10).to_csv(folder / "global_test.csv", index=False)
    ids = [d["dataset_id"] for d in dataset_service.get_available_datasets()]
    assert "my_data.csv" in ids and "global_test.csv" not in ids


def test_validate_dataset_and_metadata_counts(isolated):
    make_traffic(100, 40).to_csv(dataset_service.SYNTHETIC_PATH, index=False)
    check = dataset_service.validate_dataset("synthetic")
    assert check["valid"] is True and check["errors"] == [] and check["is_synthetic"]
    assert any("SYNTHETIC" in w for w in check["warnings"])
    meta = dataset_service.get_dataset_metadata("synthetic")
    assert meta["rows"] == 140 and meta["num_features"] == 4 and meta["feature_names"] == FEATURES
    assert meta["class_distribution"]["benign"] == 100 and meta["class_distribution"]["attack"] == 40
    assert meta["missing_values"] == 0 and meta["label_column"] == "Label"


def test_dataset_metadata_reports_missing_and_infinite_values(isolated):
    frame = make_traffic(40, 20)
    frame.loc[0, "f1"] = np.nan
    frame.loc[1, "f2"] = np.inf
    frame.to_csv(dataset_service.EXTRA_DATASET_DIRS[0] / "bad_values.csv", index=False)
    meta = dataset_service.get_dataset_metadata("bad_values.csv")
    assert meta["missing_values"] >= 1 and meta["infinite_values"] >= 1 and meta["valid"] is True
    assert any("missing" in w for w in meta["warnings"]) and any("infinite" in w for w in meta["warnings"])


def test_dataset_without_label_column_returns_validation_errors(isolated):
    make_traffic(40, 20).drop(columns=["Label"]).to_csv(dataset_service.EXTRA_DATASET_DIRS[0] / "nolabel.csv", index=False)
    check = dataset_service.validate_dataset("nolabel.csv")
    assert check["valid"] is False and check["errors"]


def test_single_class_dataset_is_invalid(isolated):
    make_traffic(40, 0).to_csv(dataset_service.EXTRA_DATASET_DIRS[0] / "benign_only.csv", index=False)
    assert dataset_service.validate_dataset("benign_only.csv")["valid"] is False


def test_unknown_missing_and_unsafe_dataset_ids(isolated):
    with pytest.raises(sc.NotFoundError):
        dataset_service.validate_dataset("nope.csv")
    with pytest.raises(sc.NotFoundError):
        dataset_service.validate_dataset("synthetic")             # known id, file not created
    for bad in ("../secret.csv", "a/b.csv", "", None):
        with pytest.raises(sc.InvalidInputError):
            dataset_service.validate_dataset(bad)


def test_dataset_analysis_is_cached_until_forced(isolated, monkeypatch):
    make_traffic(40, 20).to_csv(dataset_service.SYNTHETIC_PATH, index=False)
    calls = []
    original = dataset_service.load_dataset
    monkeypatch.setattr(dataset_service, "load_dataset", lambda path: calls.append(1) or original(path))
    dataset_service.get_dataset_metadata("synthetic")
    dataset_service.get_dataset_metadata("synthetic")
    assert len(calls) == 1
    dataset_service.get_dataset_metadata("synthetic", refresh=True)
    assert len(calls) == 2


def test_organization_dataset_returns_counts_only(monkeypatch):
    info = {"prepared": True, "source_name": "synthetic", "strategy": "non_iid", "num_features": 4,
            "created_at": "2026-01-01", "clients": {"college_a": {
                "display_name": "College A", "train_rows": 100, "test_rows": 20,
                "train_classes": {"benign": 80, "attack": 20}, "test_classes": {"benign": 16, "attack": 4}}}}
    monkeypatch.setattr(dataset_service, "get_dataset_info", lambda: info)
    result = dataset_service.get_organization_dataset("college_a")
    assert result["available"] and result["train_rows"] == 100 and result["is_synthetic"]
    assert result["train_class_distribution"]["attack_percent"] == 20.0
    assert not any(isinstance(v, (list, pd.DataFrame)) for v in result.values())
    assert dataset_service.get_organization_dataset("college_b")["available"] is False
    with pytest.raises(sc.NotFoundError):
        dataset_service.get_organization_dataset("somebody")


def test_common_feature_info(isolated):
    assert dataset_service.get_common_feature_info()["available"] is False
    from backend.preprocessing import fit_preprocessor, save_preprocessor
    frame = make_traffic(60, 60)
    frame["Label"] = (frame["Label"] == "ATTACK").astype(int)
    save_preprocessor(fit_preprocessor(frame), dataset_service.SHARED_SCALER_PATH, isolated / "models" / "f.json")
    info = dataset_service.get_common_feature_info()
    assert info["available"] and info["num_features"] == 4 and info["feature_names"] == FEATURES


def test_prepare_client_datasets_requires_confirmation(isolated):
    with pytest.raises(sc.InvalidInputError):
        dataset_service.prepare_client_datasets("synthetic")


# ---------------------------------------------------------------------------
# Model service
# ---------------------------------------------------------------------------
def test_no_models_listed_on_empty_folders():
    assert model_service.get_available_models() == []


def test_random_forest_listing_info_and_cached_loading(rf_model):
    models = model_service.get_available_models()
    assert [m["model_id"] for m in models] == [rf_model]
    assert models[0]["available"] and models[0]["role"] == "conventional_baseline" and models[0]["is_federated"] is False
    info = model_service.get_model_info(rf_model)
    assert info["feature_count"] == 4 and info["feature_names"] == FEATURES and info["hyperparameters"]
    first = model_service.load_model(rf_model)
    assert model_service.load_model(rf_model) is first
    model_service.clear_model_cache()
    assert model_service.load_random_forest("rf_test") is not first


def test_missing_invalid_and_corrupted_models(isolated):
    with pytest.raises(sc.NotFoundError):
        model_service.load_model("random_forest:nope")
    for bad in ("banana", "random_forest:../x", "mlp:abc", None):
        with pytest.raises(sc.InvalidInputError):
            model_service.load_model(bad)
    model_service.BASELINE_MODEL_DIR.mkdir(parents=True)
    (model_service.BASELINE_MODEL_DIR / "broken.joblib").write_bytes(b"not a model" * 20)
    with pytest.raises(sc.UnavailableError):
        model_service.load_model("random_forest:broken")


def test_stored_metrics_are_read_from_file_not_invented(rf_model):
    assert model_service.get_model_metrics(rf_model)["available"] is False
    path = model_service.BASELINE_MODEL_DIR / "rf_test_metrics.json"
    path.write_text(json.dumps({"summary": {"accuracy": 0.5, "precision": None, "recall": 0.5, "f1": 0.5, "loss": 1.0}}))
    stored = model_service.get_model_metrics(rf_model)
    assert stored["available"] and stored["summary"]["accuracy"] == 0.5
    with pytest.raises(sc.NotFoundError):
        model_service.get_model_metrics("random_forest:nope")


def test_training_is_delegated_and_never_overwrites_silently(isolated, monkeypatch):
    make_traffic(60, 20).to_csv(dataset_service.SYNTHETIC_PATH, index=False)
    calls = []

    def fake_runner(dataset, **kwargs):
        calls.append((dataset, kwargs))
        return {"model_path": model_service.BASELINE_MODEL_DIR / "rf_new.joblib", "metrics": {"accuracy": 0.9},
                "hyperparameters": {"n_estimators": 5}, "warnings": []}

    monkeypatch.setattr(model_service, "_rf_training_runner", lambda: fake_runner)
    result = model_service.train_random_forest_baseline("synthetic", "rf_new", {"n_estimators": 5})
    assert result["model_id"] == "random_forest:rf_new" and len(calls) == 1
    assert calls[0][1]["model_name"] == "rf_new" and calls[0][1]["hyperparameters"] == {"n_estimators": 5}
    model_service.BASELINE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (model_service.BASELINE_MODEL_DIR / "rf_exists.joblib").write_bytes(b"x")
    with pytest.raises(sc.InvalidInputError):
        model_service.train_random_forest_baseline("synthetic", "rf_exists")
    with pytest.raises(sc.InvalidInputError):
        model_service.train_random_forest_baseline("synthetic", "bad name!")
    assert len(calls) == 1
    with pytest.raises(sc.InvalidInputError):
        model_service.evaluate_model("random_forest:rf_test", threshold=1.5)


def test_global_model_loads_and_mismatching_features_are_refused(global_model, isolated):
    loaded = model_service.load_model(global_model)
    assert loaded.kind == "global_mlp" and loaded.feature_names == FEATURES and loaded.model_type == "mlp"
    assert model_service.get_model_info(global_model)["is_federated"] is True
    from backend.preprocessing import fit_preprocessor, save_preprocessor
    other = make_traffic(60, 60).rename(columns={n: n.replace("f", "g") for n in FEATURES})
    other["Label"] = (other["Label"] == "ATTACK").astype(int)
    save_preprocessor(fit_preprocessor(other), model_service.SHARED_SCALER_PATH, isolated / "models" / "g.json")
    model_service.clear_model_cache()
    with pytest.raises(sc.UnavailableError):
        model_service.load_model(global_model)


# ---------------------------------------------------------------------------
# Alert service
# ---------------------------------------------------------------------------
def test_severity_rule_and_thresholds():
    assert alert_service.determine_severity(0.995) == "CRITICAL"
    assert alert_service.determine_severity(0.95) == "HIGH"
    assert alert_service.determine_severity(0.80) == "MEDIUM"
    assert alert_service.determine_severity(0.60) == "LOW"
    assert alert_service.determine_severity(0.95, {"critical": 0.9, "high": 0.8, "medium": 0.7}) == "CRITICAL"
    with pytest.raises(sc.InvalidInputError):
        alert_service.determine_severity(0.9, {"critical": 0.5, "high": 0.8})
    with pytest.raises(sc.InvalidInputError):
        alert_service.determine_severity(1.5)
    with pytest.raises(sc.InvalidInputError):
        alert_service.determine_severity(0.9, {"extreme": 0.9})
    rules = alert_service.get_severity_rules()
    assert len(rules["levels"]) == 4 and "BENIGN" in rules["alerts_for"]


def test_benign_or_low_confidence_or_missing_detections_raise_no_alert(orgs):
    benign = am.create_detection("college_a", 0, 0.99)
    weak = am.create_detection("college_a", 1, 0.55)
    with pytest.raises(sc.InvalidInputError):
        alert_service.create_alert_for_detection(benign["id"])
    with pytest.raises(sc.InvalidInputError):
        alert_service.create_alert_for_detection(weak["id"], min_confidence=0.8)
    with pytest.raises(sc.NotFoundError):
        alert_service.create_alert_for_detection(99999)
    assert alert_service.get_alerts() == []


def test_attack_detection_creates_alert_with_rule_severity(orgs):
    detection = am.create_detection("college_b", 1, 0.93, model_type="random_forest")
    alert = alert_service.create_alert_for_detection(detection["id"])
    assert alert["severity"] == "HIGH" and alert["status"] == "OPEN" and alert["detection_id"] == detection["id"]


def test_alert_filters_status_changes_and_counts(orgs):
    first = am.create_alert("college_a", "A", "high", "m")
    am.create_alert("college_a", "B", "low", "m")
    am.create_alert("org_c", "C", "high", "m")
    assert len(alert_service.get_alerts()) == 3
    assert len(alert_service.get_alerts(organization="college_a", severity="HIGH")) == 1
    assert len(alert_service.get_alerts(severity="high", status="open")) == 2
    assert len(alert_service.get_alerts(limit=1)) == 1
    assert len(alert_service.get_recent_alerts(2)) == 2
    with pytest.raises(sc.InvalidInputError):
        alert_service.get_alerts(severity="extreme")
    with pytest.raises(sc.InvalidInputError):
        alert_service.get_alerts(limit=0)
    with pytest.raises(sc.NotFoundError):
        alert_service.get_alerts(organization="nobody")

    assert alert_service.acknowledge_alert(first["id"])["status"] == "ACKNOWLEDGED"
    assert alert_service.resolve_alert(first["id"])["status"] == "RESOLVED"
    with pytest.raises(sc.InvalidInputError):
        alert_service.resolve_alert(first["id"])
    with pytest.raises(sc.NotFoundError):
        alert_service.acknowledge_alert(424242)
    counts = alert_service.get_alert_counts()
    assert counts["total"] == 3 and counts["open"] == 2 and counts["unresolved"] == 2
    assert counts["by_severity"]["HIGH"] == 2 and counts["by_status"]["RESOLVED"] == 1
    assert alert_service.get_alert(first["id"])["status"] == "RESOLVED"
    with pytest.raises(sc.NotFoundError):
        alert_service.get_alert(99999)


# ---------------------------------------------------------------------------
# Detection service (real Random Forest)
# ---------------------------------------------------------------------------
def test_attacks_are_detected_saved_and_alerted(orgs, rf_model):
    result = detection_service.run_threat_detection("college_a", rf_model, records(5, 5))
    assert result["counts"]["total_records"] == 10 and result["counts"]["attack"] == 5 and result["counts"]["benign"] == 5
    assert result["storage"]["saved_detections"] == 10 and result["storage"]["truncated"] is False
    created = result["alerts"]["created"]
    assert len(created) == 5 and all(a["status"] == "OPEN" for a in created)
    assert all(a["severity"] in db.ALERT_SEVERITIES for a in created)
    assert detection_service.get_detection_summary("college_a") == {"total": 10, "benign": 5, "attack": 5, "attack_percent": 50.0}
    assert alert_service.get_alert_counts("college_a")["open"] == 5
    assert result["model"]["model_type"] == "random_forest" and result["threshold"] is None
    assert "not live" in result["notice"].lower() or "does not capture live" in result["notice"].lower()


def test_benign_predictions_never_create_alerts(orgs, rf_model):
    result = detection_service.run_threat_detection("college_b", rf_model, records(0, 3))
    assert result["counts"]["attack"] == 0 and result["counts"]["benign"] == 3
    assert result["alerts"]["created"] == [] and alert_service.get_alerts() == []
    assert result["storage"]["saved_detections"] == 3


def test_single_record_detection(orgs, rf_model):
    attack = detection_service.detect_single_record("org_c", rf_model, ATTACK_ROW)
    assert attack["prediction"] == "ATTACK" and 50.0 <= attack["confidence_percent"] <= 100.0
    assert isinstance(attack["detection_id"], int) and attack["alert"] is not None
    benign = detection_service.detect_single_record("org_c", rf_model, BENIGN_ROW)
    assert benign["prediction"] == "BENIGN" and benign["alert"] is None
    with pytest.raises(sc.InvalidInputError):
        detection_service.detect_single_record("org_c", rf_model, {"f1": 1.0})
    with pytest.raises(sc.InvalidInputError):
        detection_service.detect_single_record("org_c", rf_model, [ATTACK_ROW, BENIGN_ROW])


def test_invalid_input_is_reported_clearly(orgs, rf_model):
    with pytest.raises(sc.InvalidInputError):
        detection_service.run_threat_detection("college_a", rf_model, pd.DataFrame([{"f1": 1.0, "f2": 2.0}]))
    with pytest.raises(sc.InvalidInputError):
        detection_service.run_threat_detection("college_a", rf_model, [])
    with pytest.raises(sc.InvalidInputError):
        detection_service.run_threat_detection("college_a", rf_model, "text")
    bad = pd.DataFrame([ATTACK_ROW] * 4 + [{"f1": "abc", "f2": 1, "f3": 1, "f4": 1}])
    partial = detection_service.run_threat_detection("college_a", rf_model, bad)
    assert partial["counts"]["invalid_records"] == 1 and partial["counts"]["classified_records"] == 4
    assert partial["invalid_rows"][0]["row"] == 5
    with pytest.raises(sc.InvalidInputError):
        detection_service.run_threat_detection("college_a", rf_model, pd.DataFrame([{n: "x" for n in FEATURES}]))
    with pytest.raises(sc.InvalidInputError):
        detection_service.run_threat_detection("college_a", rf_model, records(1, 0), threshold=2.0)


def test_unknown_organization_model_experiment_and_inactive_organization(orgs, rf_model):
    with pytest.raises(sc.NotFoundError):
        detection_service.run_threat_detection("nobody", rf_model, records(1, 0))
    with pytest.raises(sc.NotFoundError):
        detection_service.run_threat_detection("college_a", "random_forest:missing", records(1, 0))
    with pytest.raises(sc.NotFoundError):
        detection_service.run_threat_detection("college_a", rf_model, records(1, 0), experiment_id="exp_missing")
    organization_service.deactivate_organization("college_a")
    with pytest.raises(sc.InvalidInputError):
        detection_service.run_threat_detection("college_a", rf_model, records(1, 0))
    assert detection_service.get_detection_summary()["total"] == 0


def test_dry_run_saves_nothing_and_alerts_need_saving(orgs, rf_model):
    result = detection_service.run_threat_detection("college_a", rf_model, records(2, 2), save=False)
    assert result["storage"]["saved"] is False and result["alerts"]["created"] == []
    assert detection_service.get_detection_summary()["total"] == 0
    with pytest.raises(sc.InvalidInputError):
        detection_service.run_threat_detection("college_a", rf_model, records(1, 0), save=False, create_alerts=True)


def test_storage_and_alert_limits(orgs, rf_model):
    result = detection_service.run_threat_detection("college_a", rf_model, records(10, 0),
                                                    max_saved_detections=3, max_alerts=2)
    assert result["counts"]["attack"] == 10
    assert result["storage"]["saved_detections"] == 3 and result["storage"]["truncated"] is True
    assert len(result["alerts"]["created"]) == 2 and result["alerts"]["suppressed"] == 8
    assert detection_service.get_detection_summary()["total"] == 3


def test_detection_is_linked_to_an_experiment(orgs, rf_model):
    es.register_experiment("exp_test_0001", "synthetic")
    detection_service.run_threat_detection("college_a", rf_model, records(1, 1), experiment_id="exp_test_0001")
    assert {d["experiment_id"] for d in detection_service.get_recent_detections(5)} == {"exp_test_0001"}


def test_no_traffic_data_is_stored_or_returned(orgs, rf_model):
    result = detection_service.run_threat_detection("college_a", rf_model, records(2, 2))
    columns = {r["name"] for r in db.fetch_all("PRAGMA table_info(detections)")}
    assert columns == {"id", "organization_id", "experiment_id", "model_type", "predicted_class", "predicted_label",
                       "confidence", "detection_status", "detected_at"}
    for row in result["predictions_preview"]:
        assert set(row) == {"row", "prediction", "prediction_code", "confidence_percent", "status", "detection_id"}
    assert "6.0" not in json.dumps(result["predictions_preview"])


def test_global_mlp_detection_runs_end_to_end(orgs, global_model):
    result = detection_service.run_threat_detection("college_b", global_model, records(3, 3))
    counts = result["counts"]
    assert counts["classified_records"] == 6 and counts["attack"] + counts["benign"] == 6
    assert result["model"]["model_type"] == "mlp" and result["threshold"] == 0.5
    assert all(0.0 <= r["confidence_percent"] <= 100.0 for r in result["predictions_preview"])
    assert detection_service.get_detection_summary("college_b")["total"] == 6


def test_load_uploaded_traffic(monkeypatch):
    frame = detection_service.load_uploaded_traffic(io.BytesIO(b" f1 ,f2\n1,2\n3,4\n"))
    assert list(frame.columns) == ["f1", "f2"] and len(frame) == 2
    with pytest.raises(sc.InvalidInputError):
        detection_service.load_uploaded_traffic(io.BytesIO(b""))
    monkeypatch.setattr(detection_service, "MAX_DETECTION_ROWS", 3)
    with pytest.raises(sc.InvalidInputError):
        detection_service.load_uploaded_traffic(io.BytesIO(b"f1\n1\n2\n3\n4\n5\n"))


# ---------------------------------------------------------------------------
# Federated service
# ---------------------------------------------------------------------------
def seed_experiment(status="completed", rounds=True, error=None):
    es.sync_experiment_record(phase6_record(status, rounds, error))
    folder = federated_service.EXPERIMENT_DIR / EXPERIMENT_ID
    folder.mkdir(parents=True, exist_ok=True)
    record = phase6_record(status, rounds, error)
    record["client_table"] = [{"round": 1, "client_id": "college_a", "num_examples": 300}]
    (folder / "experiment.json").write_text(json.dumps(record), encoding="utf-8")


def test_experiment_history_details_rounds_and_final_evaluation():
    assert federated_service.get_experiment_history() == []
    seed_experiment()
    history = federated_service.get_experiment_history()
    assert len(history) == 1 and history[0]["status"] == "completed" and history[0]["final_metrics"]["accuracy"] == 0.8
    details = federated_service.get_experiment_details(EXPERIMENT_ID)
    assert [r["round_number"] for r in details["rounds"]] == [0, 1, 2]
    assert details["client_table"][0]["client_id"] == "college_a"
    assert details["final_evaluation"]["metrics"]["confusion_matrix"] == [[8, 2], [1, 9]]
    assert federated_service.get_experiment_final_evaluation(EXPERIMENT_ID)["available"] is True
    assert federated_service.get_latest_experiment()["experiment_id"] == EXPERIMENT_ID
    status = federated_service.get_experiment_status(EXPERIMENT_ID)
    assert status["finished"] is True and status["possibly_interrupted"] is False
    path = federated_service.get_global_model_path(EXPERIMENT_ID)
    assert path["path"].endswith("global_mlp.pt") and path["exists"] is False


def test_failed_and_unfinished_experiments_are_reported_clearly():
    seed_experiment("failed", rounds=False, error="clients did not connect")
    summary = federated_service.get_experiment_history(status="failed")[0]
    assert summary["error"] == "clients did not connect" and summary["final_metrics"] is None
    assert federated_service.get_experiment_final_evaluation(EXPERIMENT_ID)["available"] is False
    es.sync_experiment_record(phase6_record("running", rounds=False))
    status = federated_service.get_experiment_status(EXPERIMENT_ID)
    assert status["finished"] is False and status["possibly_interrupted"] is True


def test_unknown_or_unsafe_experiment_ids():
    with pytest.raises(sc.NotFoundError):
        federated_service.get_experiment_details("exp_missing")
    with pytest.raises(sc.InvalidInputError):
        federated_service.get_experiment_details("../etc")
    with pytest.raises(sc.InvalidInputError):
        federated_service.get_experiment_history(status="finished")


def completed_fake_record():
    return {"experiment_id": EXPERIMENT_ID, "status": "completed", "rounds_requested": 3, "rounds_completed": 3,
            "duration_seconds": 12.5, "dataset": {"selection": "synthetic", "source_name": "synthetic",
                                                 "partition_strategy": "non_iid"},
            "final_evaluation": {"metrics": {"accuracy": 0.8, "precision": 0.7, "recall": 0.8, "f1": 0.75, "roc_auc": 0.9}},
            "model": {"path": "models/global/experiments/x/global_mlp.pt"}, "warnings": [], "error": None}


def test_start_training_validates_then_delegates(monkeypatch):
    calls = []

    def fake_runner(**kwargs):
        calls.append(kwargs)
        return completed_fake_record()

    monkeypatch.setattr(federated_service, "_experiment_runner", lambda: fake_runner)
    for bad in ({"rounds": 0}, {"dataset": "other"}, {"learning_rate": -1}, {"strategy": "weird"},
                {"prepare": True, "dataset": "synthetic"}, {"threshold": 5}):
        with pytest.raises(sc.InvalidInputError):
            federated_service.start_federated_training(**bad)
    assert calls == []

    result = federated_service.start_federated_training(dataset="synthetic", rounds=3, local_epochs=1, seed=7)
    assert result["success"] is True and result["experiment_id"] == EXPERIMENT_ID
    assert result["final_metrics"]["f1"] == 0.75 and result["rounds_completed"] == 3
    assert calls[0]["num_rounds"] == 3 and calls[0]["random_seed"] == 7 and calls[0]["show_progress"] is False
    assert federated_service.is_training_running() is False


def test_start_training_reports_failure_busy_and_missing_dependency(monkeypatch):
    failed = dict(completed_fake_record(), status="failed", error="Preflight checks failed.", final_evaluation=None)
    monkeypatch.setattr(federated_service, "_experiment_runner", lambda: (lambda **kw: failed))
    result = federated_service.start_federated_training()
    assert result["success"] is False and result["status"] == "failed" and "Preflight" in result["error"]
    assert result["final_metrics"] is None

    assert federated_service._TRAINING_LOCK.acquire(blocking=False)
    try:
        with pytest.raises(sc.BusyError):
            federated_service.start_federated_training()
    finally:
        federated_service._TRAINING_LOCK.release()

    def missing():
        raise ImportError("No module named flwr")

    monkeypatch.setattr(federated_service, "_experiment_runner", missing)
    with pytest.raises(sc.UnavailableError):
        federated_service.start_federated_training()


# ---------------------------------------------------------------------------
# Dashboard service
# ---------------------------------------------------------------------------
def test_dashboard_with_empty_database_returns_zeros_not_samples():
    summary = dashboard_service.get_dashboard_summary()
    assert summary["is_empty"] is True
    assert summary["organizations"]["total"] == 0 and summary["organizations"]["active"] == 0
    assert summary["experiments"]["total"] == 0 and summary["experiments"]["latest"] is None
    assert summary["detections"] == {"total": 0, "benign": 0, "attack": 0, "attack_percent": 0.0}
    assert summary["alerts"]["open"] == 0 and summary["alerts"]["recent"] == []
    assert all(v == 0 for v in summary["alerts"]["by_severity"].values())
    assert summary["latest_experiment_metrics"]["available"] is False
    assert summary["latest_global_model"]["available"] is False
    assert summary["datasets"]["available_count"] == 0 and summary["datasets"]["prepared"]["prepared"] is False
    assert dashboard_service.get_dashboard_summary()["notes"]


def test_dashboard_with_records(orgs):
    seed_experiment()
    attack = am.create_detection("college_a", 1, 0.97, model_type="mlp")
    am.create_detection("college_a", 0, 0.90)
    alert_service.create_alert_for_detection(attack["id"])
    summary = dashboard_service.get_dashboard_summary()
    assert summary["is_empty"] is False
    assert summary["organizations"]["total"] == 3 and summary["organizations"]["active"] == 3
    assert summary["experiments"]["total"] == 1 and summary["experiments"]["completed"] == 1
    assert summary["experiments"]["latest"]["experiment_id"] == EXPERIMENT_ID
    assert summary["latest_experiment_metrics"]["final_metrics"]["accuracy"] == 0.8
    assert len(summary["latest_experiment_metrics"]["rounds"]) == 3
    assert summary["detections"]["total"] == 2 and summary["detections"]["attack"] == 1
    assert summary["alerts"]["open"] == 1 and summary["alerts"]["by_severity"]["HIGH"] == 1
    assert len(summary["alerts"]["recent"]) == 1
    assert summary["latest_global_model"]["available"] is False       # the model file does not exist in this test


def test_dashboard_isolates_a_failing_section(monkeypatch):
    def broken():
        raise sc.DatabaseServiceError("database is locked")

    monkeypatch.setattr(dashboard_service, "get_detection_overview", broken)
    summary = dashboard_service.get_dashboard_summary()
    assert summary["detections"]["available"] is False and summary["detections"]["error"]["error"] == "database_error"
    assert summary["organizations"]["total"] == 0