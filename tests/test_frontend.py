"""
FedShield - tests/test_frontend.py

Frontend checks. Run from the FedShield folder:
    python -m pytest tests/test_frontend.py -v

Pages are executed with Streamlit's AppTest against a TEMPORARY empty database and temporary model/dataset/
experiment folders. A module fixture fails the run if the real FedShield database changed. The federated
training start is replaced by a recording fake (the real one launches Flower processes); everything else
is real backend code. File upload widgets cannot be driven by AppTest, so invalid uploads are tested at
service level.
"""

import importlib
import io
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from backend import (alert_manager as am, alert_service, dataset_service, database as db,  # noqa: E402
                     detection_service, federated_service, model_service, organization_service)
from backend import service_common as sc  # noqa: E402
from config import settings  # noqa: E402
from frontend import ui  # noqa: E402
from machine_learning.train_model import PREPARED_CICIDS2017_FILENAME  # noqa: E402

PAGES = ["dashboard", "organizations", "datasets", "conventional_ml", "federated_learning",
         "threat_detection", "alerts", "analytics"]


def run_page(name: str) -> AppTest:
    return AppTest.from_string(f"from frontend import {name}\n{name}.render_page()", default_timeout=60).run()


@pytest.fixture(scope="module", autouse=True)
def real_database_untouched():
    real = Path(settings.DATABASE_PATH)

    def snapshot():
        return (True, real.stat().st_mtime_ns, real.stat().st_size) if real.exists() else (False, None, None)

    before = snapshot()
    yield
    assert snapshot() == before, "A frontend test touched the real FedShield database!"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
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
    monkeypatch.setattr(federated_service, "EXPERIMENT_DIR", tmp_path / "reports" / "experiments")
    model_service.clear_model_cache()


# --- structure --------------------------------------------------------------
@pytest.mark.parametrize("name", PAGES)
def test_every_page_exposes_render_page(name):
    module = importlib.import_module(f"frontend.{name}")
    assert callable(module.render_page) and module.PAGE_TITLE and module.PAGE_ICON


def test_pages_use_only_backend_services():
    forbidden = re.compile(r"^\s*(from|import)\s+(sqlite3|torch|flwr|sklearn|machine_learning|federated_learning)\b"
                           r"|^\s*from\s+backend\.(database|dataset_manager|preprocessing|\w+_manager|experiment_store)\b"
                           r"|SELECT\s+.+\s+FROM", re.MULTILINE | re.IGNORECASE)
    for name in PAGES + ["ui"]:
        source = (PROJECT_ROOT / "frontend" / f"{name}.py").read_text(encoding="utf-8")
        assert not forbidden.search(source), f"frontend/{name}.py reaches below the service layer"
        assert "cicids2017_prepared.csv" not in source


def test_css_exists_with_project_palette():
    css = (PROJECT_ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")
    for colour in ("#0B1120", "#111827", "#1E293B", "#38BDF8", "#818CF8", "#22C55E", "#F59E0B", "#EF4444"):
        assert colour in css


# --- empty database ---------------------------------------------------------
@pytest.mark.parametrize("name", PAGES)
def test_pages_render_with_an_empty_database(name):
    at = run_page(name)
    assert not at.exception, [e.value for e in at.exception]


def test_dashboard_shows_zeros_not_sample_numbers():
    at = run_page("dashboard")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Open alerts"] == "0" and metrics["Total detections"] == "0"
    assert metrics["Completed experiments"] == "0" and metrics["Total organizations"] == "0"


def test_threat_detection_without_models_shows_empty_state():
    at = run_page("threat_detection")
    assert not at.exception
    assert any("No trained models available" in m.value for m in at.markdown)


# --- actions -------------------------------------------------------------
def test_alert_acknowledge_and_resolve_buttons():
    organization_service.ensure_default_organizations()
    alert = am.create_alert("college_a", "TEST", "HIGH", "test alert")
    at = AppTest.from_string("from frontend import alerts\nalerts.render_page()", default_timeout=60).run()
    assert not at.exception
    at.button(key="alerts_ack").click().run()
    assert not at.exception
    assert alert_service.get_alert(alert["id"])["status"] == "ACKNOWLEDGED"
    at.button(key="alerts_resolve").click().run()
    assert alert_service.get_alert(alert["id"])["status"] == "RESOLVED"


def test_federated_start_reports_validation_errors(monkeypatch):
    def refuse(**kwargs):
        raise sc.InvalidInputError("'rounds' must be at least 1")

    monkeypatch.setattr(federated_service, "start_federated_training", refuse)
    at = run_page("federated_learning")
    at.button(key="fed_start").click().run()
    assert not at.exception
    assert any("rounds" in e.value for e in at.error)


def test_federated_start_calls_backend_once_and_shows_confirmed_completion(monkeypatch):
    calls = []

    def fake_start(**kwargs):
        calls.append(kwargs)
        return {"success": True, "experiment_id": "exp_20260101_120000_ab12", "status": "completed",
                "rounds_requested": 2, "rounds_completed": 2, "duration_seconds": 3.0, "warnings": [],
                "final_metrics": {"accuracy": 0.8, "precision": 0.7, "recall": 0.8, "f1": 0.75, "roc_auc": 0.9}}

    monkeypatch.setattr(federated_service, "start_federated_training", fake_start)
    at = run_page("federated_learning")
    assert calls == []                                  # nothing starts on page load
    at.number_input(key="fed_rounds").set_value(2)
    at.button(key="fed_start").click().run()
    assert len(calls) == 1 and calls[0]["rounds"] == 2 and calls[0]["dataset"] == "current"
    assert any("completed" in s.value for s in at.success)
    at.run()                                            # a plain rerun must not start training again
    assert len(calls) == 1


def test_federated_failure_is_not_reported_as_success(monkeypatch):
    monkeypatch.setattr(federated_service, "start_federated_training",
                        lambda **kw: {"success": False, "experiment_id": None, "status": "failed",
                                      "error": "Preflight checks failed."})
    at = run_page("federated_learning")
    at.button(key="fed_start").click().run()
    assert not at.exception and not at.success
    assert any("did not complete" in e.value for e in at.error)


# --- helpers and services -----------------------------------------------------
def test_invalid_upload_is_handled_without_exception():
    assert ui.call(detection_service.load_uploaded_traffic, io.BytesIO(b""), show=False) is None
    ok, value = ui.attempt(detection_service.load_uploaded_traffic, io.BytesIO(b""), show=False)
    assert ok is False and value is None


def test_ui_call_handles_service_and_unexpected_errors():
    def service_error():
        raise sc.NotFoundError("gone")

    def unexpected():
        raise RuntimeError("secret internal detail")

    assert ui.call(service_error, default="fallback", show=False) == "fallback"
    assert ui.call(unexpected, default=None, show=False) is None
    assert ui.call(lambda: 5, show=False) == 5


def test_chart_helpers_accept_both_round_key_styles():
    dashboard_style = [{"round": 0, "accuracy": 0.5, "loss": 0.9}, {"round": 1, "accuracy": 0.7, "loss": 0.6}]
    experiment_style = [{"round_number": 1, "global_accuracy": 0.7, "global_loss": 0.6, "global_f1_score": 0.6}]
    for rounds in (dashboard_style, experiment_style, [], None):
        frame = ui.rounds_frame(rounds)
        assert list(frame.columns)[:3] == ["round", "accuracy", "loss"]
    assert ui.rounds_frame(dashboard_style)["accuracy"].tolist() == [0.5, 0.7]
    assert ui.confusion_matrix_figure([[8, 2], [1, 9]]).data[0].z is not None
    assert ui.fmt_pct(None) == "n/a" and ui.fmt_pct(0.5) == "50.00%" and ui.fmt_time(None) == "-"