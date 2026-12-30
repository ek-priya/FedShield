"""
FedShield - tests/test_app.py

Integration tests for app.py using Streamlit's AppTest. Run from the FedShield folder:
    python -m pytest tests/test_app.py -v

SAFETY: a temporary SQLite file and temporary data/model/experiment folders are used in every test, and a module
fixture fails the run if the real FedShield database changed. These tests execute app.py in-process; they do NOT
start a real Streamlit server or a browser (see the manual launch check in the answer).
"""

import py_compile
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from backend import (alert_manager as am, dataset_service, database as db, federated_service,  # noqa: E402
                     model_service, organization_manager as om)
from config import settings  # noqa: E402
from machine_learning.train_model import PREPARED_CICIDS2017_FILENAME  # noqa: E402

APP_FILE = PROJECT_ROOT / "app.py"
LABELS = ["Dashboard", "Organizations", "Dataset Management", "Conventional ML", "Federated Learning",
          "Threat Detection", "Alerts", "Analytics"]


def run_app() -> AppTest:
    return AppTest.from_file(str(APP_FILE), default_timeout=90).run()


@pytest.fixture(scope="module", autouse=True)
def real_database_untouched():
    real = Path(settings.DATABASE_PATH)

    def snapshot():
        return (True, real.stat().st_mtime_ns, real.stat().st_size) if real.exists() else (False, None, None)

    before = snapshot()
    yield
    assert snapshot() == before, "An app test touched the real FedShield database!"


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


# --- static checks ----------------------------------------------------------
def test_app_py_compiles():
    py_compile.compile(str(APP_FILE), doraise=True)


def test_set_page_config_is_called_only_in_app_py():
    app_source = APP_FILE.read_text(encoding="utf-8")
    first_streamlit_command = re.search(r"^st\.\w+\(", app_source, re.MULTILINE)
    assert first_streamlit_command and first_streamlit_command.group(0) == "st.set_page_config("
    for file in (PROJECT_ROOT / "frontend").glob("*.py"):
        assert "set_page_config" not in file.read_text(encoding="utf-8"), file.name
    assert "cicids2017_prepared.csv" not in app_source


def test_streamlit_theme_file_exists():
    config = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'base = "dark"' in config and "#38BDF8" in config


# --- startup and navigation -------------------------------------------------
def test_app_starts_initializes_database_and_default_organizations():
    at = run_app()
    assert not at.exception, [e.value for e in at.exception]
    assert [o["organization_name"] for o in om.get_all_organizations()] == ["College A", "College B", "Organization C"]
    radio = at.sidebar.radio(key="fs_page")
    assert list(radio.options) == LABELS and radio.value == "Dashboard"
    assert any("FedShield" in c.value for c in at.caption)           # footer


def test_rerun_does_not_duplicate_organizations_or_erase_records():
    run_app()
    om.add_organization("lab_x", "Lab X", "college")
    alert = am.create_alert("college_a", "TEST", "LOW", "kept")
    at = run_app()
    at.run()
    assert not at.exception
    assert len(om.get_all_organizations()) == 4
    assert am.get_alert(alert["id"])["message"] == "kept"


@pytest.mark.parametrize("label", LABELS)
def test_every_page_renders_on_an_empty_database(label):
    at = run_app()
    at.sidebar.radio(key="fs_page").set_value(label).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["fs_page"] == label


def test_selected_page_survives_a_rerun():
    at = run_app()
    at.sidebar.radio(key="fs_page").set_value("Alerts").run()
    at.run()
    assert at.session_state["fs_page"] == "Alerts" and not at.exception


def test_programmatic_navigation_with_fs_goto():
    at = run_app()
    at.session_state["fs_goto"] = "Analytics"
    at.run()
    assert at.session_state["fs_page"] == "Analytics" and not at.exception


def test_invalid_stored_page_falls_back_to_dashboard():
    at = AppTest.from_file(str(APP_FILE), default_timeout=90)
    at.session_state["fs_page"] = "No such page"
    at.run()

    assert not at.exception
    assert at.session_state["fs_page"] == "Dashboard"

# --- error handling ---------------------------------------------------------
def test_database_failure_stops_the_app_with_a_redacted_message(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("a file, not a folder")
    monkeypatch.setattr(db, "DATABASE_PATH", blocker / "sub" / "x.db")
    at = run_app()
    assert not at.exception
    assert any("could not start" in e.value for e in at.error)
    assert not any(str(tmp_path) in e.value for e in at.error)       # no local paths on screen
    assert len(at.sidebar.radio) == 0                                # navigation and pages are not rendered
    assert at.button(key="fs_retry") is not None


def test_a_failing_page_shows_a_generic_message_not_a_traceback(monkeypatch):
    from frontend import alerts

    def broken():
        raise RuntimeError("secret internal detail C:\\Users\\someone\\x")

    monkeypatch.setattr(alerts, "render_page", broken)
    at = run_app()
    at.sidebar.radio(key="fs_page").set_value("Alerts").run()
    assert not at.exception
    shown = " ".join(e.value for e in at.error)
    assert "Something went wrong" in shown and "secret internal detail" not in shown and "Users" not in shown
    at.sidebar.radio(key="fs_page").set_value("Dashboard").run()     # other pages still work
    assert not at.exception and not at.error


def test_a_page_that_raises_a_service_error_shows_its_message(monkeypatch):
    from backend import service_common as sc
    from frontend import analytics

    def refuse():
        raise sc.NotFoundError("The requested record was not found.")

    monkeypatch.setattr(analytics, "render_page", refuse)
    at = run_app()
    at.sidebar.radio(key="fs_page").set_value("Analytics").run()
    assert not at.exception and any("requested record" in w.value for w in at.warning)


def test_page_import_failure_is_isolated(monkeypatch):
    import importlib

    real_import_module = importlib.import_module

    def fail_alerts_import(name, package=None):
        if name == "frontend.alerts":
            raise ImportError("Simulated page import failure")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fail_alerts_import)

    at = run_app()

    at.sidebar.radio(key="fs_page").set_value("Alerts").run()

    assert not at.exception
    assert any(
    "The 'Alerts' page could not be loaded" in element.value
    for element in at.error
)

    at.sidebar.radio(key="fs_page").set_value("Dashboard").run()

    assert not at.exception