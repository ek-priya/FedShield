"""
FedShield - tests/test_database.py

Tests for the Phase 7 database layer. Run from the FedShield folder:
    python -m pytest tests/test_database.py -v

SAFETY: an autouse fixture points the database layer at a temporary file for EVERY test, and a
module-level fixture checks that the real project database (config.settings.DATABASE_PATH) was
neither created nor modified. Numbers used for metrics below are arbitrary TEST VALUES that exercise
the code; they are not results of any model.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from backend import alert_manager as am  # noqa: E402
from backend import database as db  # noqa: E402
from backend import experiment_store as es  # noqa: E402
from backend import organization_manager as om  # noqa: E402
from config import constants as C  # noqa: E402
from config import settings  # noqa: E402

EXPERIMENT_ID = "exp_test_0001"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def real_database_untouched():
    """Fail the module if the user's real database was created or changed."""
    real = Path(settings.DATABASE_PATH)

    def snapshot():
        return (True, real.stat().st_mtime_ns, real.stat().st_size) if real.exists() else (False, None, None)

    before = snapshot()
    yield
    assert snapshot() == before, "A test touched the real FedShield database!"


@pytest.fixture(autouse=True)
def temp_database(tmp_path, monkeypatch):
    """Every test uses its own empty database file in a temporary folder."""
    path = tmp_path / "db" / "test_fedshield.db"
    monkeypatch.setattr(db, "DATABASE_PATH", path)
    monkeypatch.setattr(db, "_INITIALIZED", set())
    assert path != Path(settings.DATABASE_PATH)
    return path


@pytest.fixture
def orgs():
    """The three default organizations."""
    return om.initialize_default_organizations()["organizations"]


@pytest.fixture
def experiment():
    return es.register_experiment(EXPERIMENT_ID, "synthetic", total_rounds=3)


def phase6_record(status="running", rounds=False, final=False, error=None):
    """A record shaped like the Phase 6 experiment.json (test values only)."""
    record = {
        "experiment_id": "exp_20260101_120000_ab12", "status": status,
        "created_at": "2026-01-01T12:00:00+00:00", "started_at": "2026-01-01T12:00:01+00:00",
        "completed_at": None, "dataset": {"selection": "synthetic", "source_name": "synthetic"},
        "requested_config": {"num_rounds": 3},
        "training_config": {"strategy": "fedavg", "num_rounds": 3, "local_epochs": 1, "batch_size": 64,
                            "learning_rate": 0.001, "random_seed": 42},
        "rounds_requested": 3, "rounds_completed": 0, "rounds_table": [],
        "model": None, "final_evaluation": None, "error": error,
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
    if final:
        record["model"] = {"path": "models/global/experiments/x/global_mlp.pt"}
        record["final_evaluation"] = {"metrics": {"accuracy": 0.8, "precision": 0.7, "recall": 0.8,
                                                  "f1": 0.75, "roc_auc": 0.9}}
        record["completed_at"] = "2026-01-01T12:10:00+00:00"
    return record


# ---------------------------------------------------------------------------
# 1-2. Initialization and automatic table creation
# ---------------------------------------------------------------------------
def test_initialize_database_creates_file_and_schema(temp_database):
    assert not temp_database.exists()
    assert db.initialize_database() == temp_database
    assert temp_database.exists()
    tables = {r["name"] for r in db.fetch_all("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert set(db.DATABASE_TABLES) <= tables
    assert db.fetch_scalar("PRAGMA user_version") == db.SCHEMA_VERSION


def test_initialize_twice_keeps_data():
    db.initialize_database()
    om.add_organization("lab_x", "Lab X", "college")
    db.initialize_database()
    assert len(om.get_all_organizations()) == 1


def test_tables_are_created_automatically(temp_database):
    assert not temp_database.exists()
    assert om.get_all_organizations() == []          # no explicit initialize call
    assert temp_database.exists()
    assert db.get_table_counts() == {t: 0 for t in db.DATABASE_TABLES}


def test_foreign_keys_are_enabled():
    with db.transaction() as conn:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    conn = db.get_connection()
    try:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        conn.close()


def test_database_passes_sqlite_checks(orgs):
    info = db.check_database()
    assert info["integrity"] == ["ok"] and info["foreign_key_violations"] == 0


# ---------------------------------------------------------------------------
# 3-4. Organizations
# ---------------------------------------------------------------------------
def test_add_and_retrieve_organization():
    org = om.add_organization("Lab_X", "Lab   X", "college", " A test lab ")
    assert org["organization_code"] == "lab_x" and org["organization_name"] == "Lab X"
    assert org["description"] == "A test lab" and org["is_active"] is True
    assert om.get_organization_by_id(org["id"])["organization_name"] == "Lab X"
    assert om.get_organization_by_code("LAB_X")["id"] == org["id"]
    assert om.get_organization("lab_x")["id"] == org["id"]
    assert om.get_organization("missing") is None and om.get_organization(99999) is None


def test_duplicate_code_and_name_are_rejected():
    om.add_organization("lab_x", "Lab X", "college")
    with pytest.raises(om.OrganizationError):
        om.add_organization("LAB_X", "Another Name", "college")
    with pytest.raises(om.OrganizationError):
        om.add_organization("lab_y", "lab x", "organization")
    assert len(om.get_all_organizations()) == 1


def test_invalid_organization_data_is_rejected():
    with pytest.raises(om.OrganizationError):
        om.add_organization("bad code!", "Name", "college")
    with pytest.raises(om.OrganizationError):
        om.add_organization("good_code", "   ", "college")
    with pytest.raises(om.OrganizationError):
        om.add_organization("good_code", "Name", "bank")


def test_default_organizations_are_created_once():
    first = om.initialize_default_organizations()
    second = om.initialize_default_organizations()
    assert first["created"] == ["college_a", "college_b", "org_c"] and first["existing"] == []
    assert second["created"] == [] and second["existing"] == ["college_a", "college_b", "org_c"]
    names = [o["organization_name"] for o in om.get_all_organizations()]
    assert names == ["College A", "College B", "Organization C"]


def test_update_activate_and_deactivate_organization(orgs):
    updated = om.update_organization("college_a", name="College Alpha", description="Renamed")
    assert updated["organization_name"] == "College Alpha" and updated["description"] == "Renamed"
    assert om.update_organization("college_a", description=None)["description"] is None
    with pytest.raises(om.OrganizationError):
        om.update_organization("college_a", name="College B")           # name taken
    with pytest.raises(om.OrganizationError):
        om.update_organization("college_a")                             # nothing to update
    with pytest.raises(om.OrganizationNotFoundError):
        om.update_organization("nobody", name="X")

    assert om.deactivate_organization("org_c")["is_active"] is False
    assert [o["organization_code"] for o in om.get_all_organizations(active_only=True)] == ["college_a", "college_b"]
    assert om.activate_organization("org_c")["is_active"] is True


def test_sql_injection_text_is_stored_literally():
    nasty = "x'); DROP TABLE organizations; --"
    org = om.add_organization("inj_test", nasty, "college")
    assert org["organization_name"] == nasty
    assert len(om.get_all_organizations()) == 1


# ---------------------------------------------------------------------------
# 5-6. Experiments and training rounds
# ---------------------------------------------------------------------------
def test_register_and_retrieve_experiment():
    row = es.register_experiment(EXPERIMENT_ID, "synthetic", total_rounds=3, local_epochs=2, batch_size=64,
                                 learning_rate=0.001, random_seed=42, status="running", started_at=db.utc_now())
    assert row["status"] == "running" and row["total_rounds"] == 3 and row["learning_rate"] == 0.001
    assert row["model_name"] == C.MODEL_MLP and row["aggregation_strategy"] == C.STRATEGY_FEDAVG
    assert es.get_experiment_record(EXPERIMENT_ID)["id"] == row["id"]
    assert es.get_experiment_record("exp_missing") is None
    assert [r["experiment_id"] for r in es.list_experiment_records(status="running")] == [EXPERIMENT_ID]
    with pytest.raises(es.ExperimentStoreError):
        es.register_experiment(EXPERIMENT_ID, "synthetic")               # duplicate id


def test_experiment_lifecycle_completed():
    es.register_experiment(EXPERIMENT_ID, "cicids2017", total_rounds=2, status="running")
    done = es.complete_experiment_record(
        EXPERIMENT_ID, {"accuracy": 0.9, "precision": 0.8, "recall": 0.7, "f1": 0.75, "roc_auc": 0.95},
        "models/global/x.pt", rounds_completed=2)
    assert done["status"] == "completed" and done["completed_at"] is not None
    assert done["final_f1_score"] == 0.75 and done["global_model_path"] == "models/global/x.pt"
    with pytest.raises(es.ExperimentStoreError):
        es.complete_experiment_record(EXPERIMENT_ID)                     # already finished


def test_experiment_lifecycle_failed():
    es.register_experiment(EXPERIMENT_ID, "synthetic", status="running")
    failed = es.fail_experiment_record(EXPERIMENT_ID, "clients did not connect")
    assert failed["status"] == "failed" and failed["error_message"] == "clients did not connect"
    assert failed["final_accuracy"] is None
    with pytest.raises(es.ExperimentNotFoundError):
        es.fail_experiment_record("exp_missing", "x")


def test_invalid_experiment_values_are_rejected(experiment):
    with pytest.raises(es.ExperimentStoreError):
        es.update_experiment_record(EXPERIMENT_ID, status="finished")
    with pytest.raises(es.ExperimentStoreError):
        es.update_experiment_record(EXPERIMENT_ID, final_accuracy=1.5)
    with pytest.raises(es.ExperimentStoreError):
        es.update_experiment_record(EXPERIMENT_ID, total_rounds=0)
    with pytest.raises(es.ExperimentStoreError):
        es.update_experiment_record(EXPERIMENT_ID, not_a_column=1)
    assert es.update_experiment_record(EXPERIMENT_ID, final_accuracy=float("nan"))["final_accuracy"] is None


def test_insert_and_read_training_rounds(experiment):
    es.save_training_round(EXPERIMENT_ID, 2, accuracy=0.8, loss=0.4, precision=0.7, recall=0.8, f1=0.75,
                           aggregated=True, num_clients_fit=3, total_training_examples=900)
    es.save_training_round(EXPERIMENT_ID, 1, accuracy=0.7, loss=0.6, aggregated=True)
    rows = es.get_training_rounds(EXPERIMENT_ID)
    assert [r["round_number"] for r in rows] == [1, 2]
    assert rows[1]["global_accuracy"] == 0.8 and rows[1]["global_f1_score"] == 0.75 and rows[1]["aggregated"] is True
    assert es.get_training_rounds("exp_missing") == []


def test_duplicate_round_is_prevented(experiment):
    es.save_training_round(EXPERIMENT_ID, 1, accuracy=0.7)
    with pytest.raises(es.ExperimentStoreError):
        es.save_training_round(EXPERIMENT_ID, 1, accuracy=0.9)
    assert len(es.get_training_rounds(EXPERIMENT_ID)) == 1
    with pytest.raises(db.DatabaseIntegrityError):                       # the database itself also refuses
        db.execute_query("INSERT INTO training_rounds (experiment_id, round_number, created_at) VALUES (?, 1, ?)",
                         (EXPERIMENT_ID, db.utc_now()))


def test_round_for_unknown_experiment_or_bad_values_is_rejected(experiment):
    with pytest.raises(es.ExperimentNotFoundError):
        es.save_training_round("exp_missing", 1, accuracy=0.5)
    with pytest.raises(es.ExperimentStoreError):
        es.save_training_round(EXPERIMENT_ID, -1)
    with pytest.raises(es.ExperimentStoreError):
        es.save_training_round(EXPERIMENT_ID, 1, accuracy=2.0)
    with pytest.raises(es.ExperimentStoreError):
        es.save_training_round(EXPERIMENT_ID, 1, loss=-0.5)


# ---------------------------------------------------------------------------
# Phase 6 bridge
# ---------------------------------------------------------------------------
def test_sync_inserts_then_updates_without_duplicates():
    es.sync_experiment_record(phase6_record("created"))
    row = es.get_experiment_record("exp_20260101_120000_ab12")
    assert row["status"] == "created" and row["dataset_name"] == "synthetic" and row["total_rounds"] == 3

    es.sync_experiment_record(phase6_record("running", rounds=True))
    es.sync_experiment_record(phase6_record("running", rounds=True))     # same data again: no duplicates
    assert len(es.list_experiment_records()) == 1
    rounds = es.get_training_rounds("exp_20260101_120000_ab12")
    assert [r["round_number"] for r in rounds] == [0, 1, 2]
    assert rounds[0]["aggregated"] is None and rounds[2]["num_clients_fit"] == 3

    es.sync_experiment_record(phase6_record("completed", rounds=True, final=True))
    row = es.get_experiment_record("exp_20260101_120000_ab12")
    assert row["status"] == "completed" and row["final_accuracy"] == 0.8 and row["final_roc_auc"] == 0.9
    assert row["global_model_path"].endswith("global_mlp.pt") and row["rounds_completed"] == 2


def test_sync_failed_record_has_no_final_metrics_and_keeps_error():
    es.sync_experiment_record(phase6_record("failed", rounds=True, error="Flower server stopped"))
    row = es.get_experiment_record("exp_20260101_120000_ab12")
    assert row["status"] == "failed" and row["error_message"] == "Flower server stopped"
    assert row["final_accuracy"] is None


def test_sync_rejects_invalid_record_and_saves_nothing():
    bad = phase6_record("running", rounds=True)
    bad["rounds_table"][1]["accuracy"] = 7.0
    with pytest.raises(es.ExperimentStoreError):
        es.sync_experiment_record(bad)
    assert es.list_experiment_records() == []


def test_phase6_experiment_manager_writes_to_database(tmp_path, monkeypatch):
    try:
        from federated_learning import experiment_manager as em
    except Exception as exc:                                             # Flower/PyTorch not importable here
        pytest.skip(f"Phase 6 modules cannot be imported in this environment: {exc}")
    monkeypatch.setattr(em, "EXPERIMENT_DIR", tmp_path / "experiments")

    record = em.create_experiment("synthetic", {"num_rounds": 3})
    row = es.get_experiment_record(record["experiment_id"])
    assert row is not None and row["status"] == "created"

    em.update_experiment(record, status=em.STATUS_RUNNING, started_at=db.utc_now(), rounds_requested=3,
                         training_config={"strategy": "fedavg", "local_epochs": 1, "batch_size": 64,
                                          "learning_rate": 0.001, "random_seed": 42})
    row = es.get_experiment_record(record["experiment_id"])
    assert row["status"] == "running" and row["total_rounds"] == 3 and row["local_epochs"] == 1

    em.fail_experiment(record, "test failure")
    row = es.get_experiment_record(record["experiment_id"])
    assert row["status"] == "failed" and row["error_message"] == "test failure"


# ---------------------------------------------------------------------------
# 9. Detections
# ---------------------------------------------------------------------------
def test_create_and_read_detection(orgs, experiment):
    attack = am.create_detection("college_a", 1, 0.945, experiment_id=EXPERIMENT_ID, model_type="mlp")
    assert attack["predicted_label"] == "ATTACK" and attack["detection_status"] == "THREAT_DETECTED"
    assert attack["confidence"] == 0.945 and attack["organization_code"] == "college_a"
    assert attack["experiment_id"] == EXPERIMENT_ID
    benign = am.create_detection(orgs[1]["id"], 0, 0.99)
    assert benign["predicted_label"] == "BENIGN" and benign["detection_status"] == "NORMAL"
    assert benign["experiment_id"] is None
    assert [d["id"] for d in am.get_recent_detections(5)] == [benign["id"], attack["id"]]
    assert [d["id"] for d in am.get_recent_detections(5, "college_a")] == [attack["id"]]
    assert am.get_detection(99999) is None


def test_detection_validation(orgs):
    with pytest.raises(am.DetectionError):
        am.create_detection("college_a", 2, 0.9)
    with pytest.raises(am.DetectionError):
        am.create_detection("college_a", 1, 1.5)
    with pytest.raises(am.DetectionError):
        am.create_detection("college_a", 1, float("nan"))
    with pytest.raises(am.DetectionError):
        am.create_detection("college_a", 1, 0.9, experiment_id="exp_missing")
    with pytest.raises(om.OrganizationNotFoundError):
        am.create_detection("no_such_org", 1, 0.9)


def test_detection_from_prediction_dict_stores_no_traffic_data(orgs):
    prediction = {"prediction": "ATTACK", "prediction_code": 1, "confidence_percent": 94.5,
                  "model_type": "random_forest", "ignored_columns": ["Flow ID"]}
    saved = am.create_detection_from_prediction("org_c", prediction)
    assert saved["predicted_class"] == 1 and abs(saved["confidence"] - 0.945) < 1e-9
    assert saved["model_type"] == "random_forest"
    with pytest.raises(am.DetectionError):
        am.create_detection_from_prediction("org_c", {"prediction": "INVALID INPUT", "prediction_code": None})
    columns = {r["name"] for r in db.fetch_all("PRAGMA table_info(detections)")}
    assert columns == {"id", "organization_id", "experiment_id", "model_type", "predicted_class",
                       "predicted_label", "confidence", "detection_status", "detected_at"}


# ---------------------------------------------------------------------------
# 10-11. Alerts
# ---------------------------------------------------------------------------
def test_create_and_filter_alerts(orgs):
    first = am.create_alert("college_a", "PORT_SCAN", "high", "Suspicious scan")
    second = am.create_alert(orgs[1]["id"], "DDOS", "CRITICAL", "Flood detected")
    third = am.create_alert("college_a", "NOTICE", "LOW", "Minor event")
    assert first["status"] == "OPEN" and first["severity"] == "HIGH" and first["resolved_at"] is None
    assert first["organization_code"] == "college_a"

    assert [a["id"] for a in am.get_all_alerts()] == [third["id"], second["id"], first["id"]]
    assert [a["id"] for a in am.get_alerts_by_organization("college_a")] == [third["id"], first["id"]]
    assert [a["id"] for a in am.get_alerts_by_severity("critical")] == [second["id"]]
    assert [a["id"] for a in am.get_alerts_by_status("open")] == [third["id"], second["id"], first["id"]]
    assert [a["id"] for a in am.get_recent_alerts(2)] == [third["id"], second["id"]]
    assert am.get_alerts_by_organization("org_c") == []
    assert am.get_alert(99999) is None
    with pytest.raises(om.OrganizationNotFoundError):
        am.get_alerts_by_organization("nobody")


def test_alert_acknowledgement_and_resolution(orgs):
    alert = am.create_alert("college_a", "DDOS", "HIGH", "Flood")
    assert am.count_open_alerts() == 1

    acknowledged = am.acknowledge_alert(alert["id"])
    assert acknowledged["status"] == "ACKNOWLEDGED" and acknowledged["acknowledged_at"] is not None
    assert am.count_open_alerts() == 0 and am.count_open_alerts(include_acknowledged=True) == 1
    with pytest.raises(am.AlertError):
        am.acknowledge_alert(alert["id"])                                # already acknowledged

    resolved = am.resolve_alert(alert["id"])
    assert resolved["status"] == "RESOLVED" and resolved["resolved_at"] is not None
    assert am.count_open_alerts(include_acknowledged=True) == 0
    with pytest.raises(am.AlertError):
        am.resolve_alert(alert["id"])                                    # already resolved
    with pytest.raises(am.AlertError):
        am.acknowledge_alert(alert["id"])


def test_resolve_open_alert_directly_and_missing_ids(orgs):
    alert = am.create_alert("college_b", "NOTICE", "LOW", "x")
    assert am.resolve_alert(alert["id"])["status"] == "RESOLVED"
    with pytest.raises(am.AlertNotFoundError):
        am.acknowledge_alert(424242)
    with pytest.raises(am.AlertNotFoundError):
        am.resolve_alert(424242)
    with pytest.raises(am.AlertError):
        am.acknowledge_alert(0)


def test_count_and_summary_per_organization(orgs):
    am.create_alert("college_a", "A", "HIGH", "m")
    am.create_alert("college_a", "B", "LOW", "m")
    am.create_alert("org_c", "C", "HIGH", "m")
    assert am.count_open_alerts() == 3 and am.count_open_alerts("college_a") == 2
    summary = am.get_alert_summary()
    assert summary["total"] == 3 and summary["by_severity"]["HIGH"] == 2 and summary["by_status"]["RESOLVED"] == 0
    assert am.get_alert_summary("college_b")["total"] == 0


def test_alert_linked_to_detection(orgs):
    attack = am.create_detection("college_a", 1, 0.9, model_type="mlp")
    benign = am.create_detection("college_a", 0, 0.9)
    alert = am.create_alert_for_detection(attack["id"])
    assert alert["detection_id"] == attack["id"] and alert["severity"] == "HIGH" and "mlp" in alert["message"]
    with pytest.raises(am.AlertError):
        am.create_alert_for_detection(benign["id"])                      # BENIGN cannot raise an alert
    with pytest.raises(am.AlertError):
        am.create_alert("college_b", "X", "LOW", "wrong org", detection_id=attack["id"])
    with pytest.raises(am.DetectionNotFoundError):
        am.create_alert("college_a", "X", "LOW", "no such detection", detection_id=999)


# ---------------------------------------------------------------------------
# 12. Foreign keys and constraints
# ---------------------------------------------------------------------------
def test_foreign_keys_block_orphan_rows(orgs):
    with pytest.raises(db.DatabaseIntegrityError):
        db.execute_query("INSERT INTO alerts (organization_id, alert_type, severity, message, status, created_at) "
                         "VALUES (?, 'T', 'LOW', 'm', 'OPEN', ?)", (9999, db.utc_now()))
    with pytest.raises(db.DatabaseIntegrityError):
        db.execute_query("INSERT INTO detections (organization_id, predicted_class, predicted_label, confidence, "
                         "detection_status, detected_at) VALUES (?, 1, 'ATTACK', 0.9, 'THREAT_DETECTED', ?)",
                         (9999, db.utc_now()))
    with pytest.raises(db.DatabaseIntegrityError):
        db.execute_query("INSERT INTO training_rounds (experiment_id, round_number, created_at) VALUES ('nope', 1, ?)",
                         (db.utc_now(),))


def test_organization_with_history_cannot_be_deleted(orgs):
    am.create_alert("college_a", "A", "LOW", "m")
    with pytest.raises(db.DatabaseIntegrityError):
        db.execute_query("DELETE FROM organizations WHERE organization_code = ?", ("college_a",))
    assert om.get_organization("college_a") is not None


def test_deleting_an_experiment_cascades_to_rounds_and_clears_detection_link(orgs, experiment):
    es.save_training_round(EXPERIMENT_ID, 1, accuracy=0.7)
    detection = am.create_detection("college_a", 1, 0.9, experiment_id=EXPERIMENT_ID)
    db.execute_query("DELETE FROM experiments WHERE experiment_id = ?", (EXPERIMENT_ID,))
    assert es.get_training_rounds(EXPERIMENT_ID) == []
    assert am.get_detection(detection["id"])["experiment_id"] is None


def test_check_constraints_reject_bad_rows_in_raw_sql(orgs):
    with pytest.raises(db.DatabaseIntegrityError):
        db.execute_query("INSERT INTO alerts (organization_id, alert_type, severity, message, status, created_at) "
                         "VALUES (1, 'T', 'EXTREME', 'm', 'OPEN', ?)", (db.utc_now(),))
    with pytest.raises(db.DatabaseIntegrityError):
        db.execute_query("INSERT INTO alerts (organization_id, alert_type, severity, message, status, created_at) "
                         "VALUES (1, 'T', 'LOW', 'm', 'CLOSED', ?)", (db.utc_now(),))
    with pytest.raises(db.DatabaseIntegrityError):                       # RESOLVED needs resolved_at
        db.execute_query("INSERT INTO alerts (organization_id, alert_type, severity, message, status, created_at) "
                         "VALUES (1, 'T', 'LOW', 'm', 'RESOLVED', ?)", (db.utc_now(),))
    with pytest.raises(db.DatabaseIntegrityError):                       # class and label must agree
        db.execute_query("INSERT INTO detections (organization_id, predicted_class, predicted_label, confidence, "
                         "detection_status, detected_at) VALUES (1, 0, 'ATTACK', 0.9, 'NORMAL', ?)", (db.utc_now(),))


# ---------------------------------------------------------------------------
# 13. Invalid severity / status through the manager API
# ---------------------------------------------------------------------------
def test_invalid_severity_and_status_values(orgs):
    for bad in ("EXTREME", "", None, 5):
        with pytest.raises(am.AlertError):
            am.create_alert("college_a", "T", bad, "m")
    with pytest.raises(am.AlertError):
        am.get_alerts_by_status("CLOSED")
    with pytest.raises(am.AlertError):
        am.get_alerts_by_severity("urgent")
    with pytest.raises(am.AlertError):
        am.create_alert("college_a", "", "LOW", "m")
    with pytest.raises(am.AlertError):
        am.create_alert("college_a", "T", "LOW", "x" * 501)
    with pytest.raises(am.AlertError):
        am.get_all_alerts(limit=0)
    assert am.normalize_alert_status("new") == "OPEN"                    # alias of constants.ALERT_STATUS_NEW
    assert am.get_all_alerts() == []                                     # nothing was saved by the failures


# ---------------------------------------------------------------------------
# 14. Database error handling and transactions
# ---------------------------------------------------------------------------
def test_bad_sql_and_bad_parameters_raise_database_error():
    with pytest.raises(db.DatabaseError):
        db.fetch_all("SELEKT * FROM organizations")
    with pytest.raises(db.DatabaseError):
        db.execute_query("INSERT INTO organizations (organization_code) VALUES (?)", ())
    with pytest.raises(db.DatabaseError):
        db.fetch_one("")
    assert db.fetch_one("SELECT * FROM organizations WHERE id = ?", (1,)) is None


def test_unwritable_location_raises_database_error(tmp_path):
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("this is a file, not a folder")
    with pytest.raises(db.DatabaseError):
        db.initialize_database(blocker / "sub" / "x.db")


def test_corrupted_database_file_raises_database_error(tmp_path):
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"this is definitely not a sqlite database " * 100)
    with pytest.raises(db.DatabaseError):
        db.initialize_database(broken)


def test_newer_schema_version_is_refused(tmp_path):
    path = tmp_path / "future.db"
    db.initialize_database(path)
    conn = db.get_connection(path, initialize=False)
    try:
        conn.execute(f"PRAGMA user_version = {db.SCHEMA_VERSION + 5}")
    finally:
        conn.close()
    with pytest.raises(db.DatabaseError):
        db.initialize_database(path)


def test_transaction_rolls_back_on_error():
    with pytest.raises(RuntimeError):
        with db.transaction() as conn:
            db.execute_query("INSERT INTO organizations (organization_code, organization_name, organization_type, "
                             "created_at) VALUES ('tmp_org', 'Temp Org', 'college', ?)", (db.utc_now(),), conn=conn)
            raise RuntimeError("something went wrong half-way")
    assert om.get_all_organizations() == []


def test_transaction_commits_related_changes_together(orgs):
    with db.transaction() as conn:
        om.add_organization("lab_y", "Lab Y", "college") if False else None   # (manager opens its own transaction)
        db.execute_query("INSERT INTO organizations (organization_code, organization_name, organization_type, "
                         "created_at) VALUES ('tmp_a', 'Temp A', 'college', ?)", (db.utc_now(),), conn=conn)
        db.execute_query("INSERT INTO organizations (organization_code, organization_name, organization_type, "
                         "created_at) VALUES ('tmp_b', 'Temp B', 'college', ?)", (db.utc_now(),), conn=conn)
    codes = [o["organization_code"] for o in om.get_all_organizations()]
    assert codes[-2:] == ["tmp_a", "tmp_b"]


def test_tests_use_the_temporary_database(temp_database):
    assert db.get_database_path() == temp_database
    om.add_organization("lab_x", "Lab X", "college")
    assert temp_database.exists()
    assert db.get_database_path(temp_database.parent / "other.db") != temp_database