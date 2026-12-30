"""
FedShield - app.py

Main Streamlit application.  Start it from the project root with:

    python -m streamlit run app.py

What this file does (and nothing more):
  1. st.set_page_config()  - must be the first Streamlit command, so it is the first thing executed.
  2. Logging               - rotating log file, so technical details go to logs/ and not to the screen.
  3. Initialization        - folders, SQLite database, the three default organizations (all idempotent).
  4. Sidebar navigation    - ONE mechanism: an st.radio whose value lives in st.session_state["fs_page"].
  5. Page rendering        - each page is a module in frontend/ with a render_page() function, imported lazily.
  6. Error handling        - backend errors show their (path-free) message; anything else shows a generic message.
  7. Footer and branding.

All business logic stays in backend/ (services) and the pages in frontend/.

Scope reminder: FedShield analyses historical/offline traffic records with binary classification
(0 = BENIGN, 1 = ATTACK). It does not capture live packets, monitor networks in real time or predict future
attacks, and federated learning alone is not a complete privacy guarantee.

Session-state keys owned by this file:
  fs_page        the selected page label (the sidebar radio's key)
  fs_goto        optional: set to a page label and call st.rerun() to navigate from code
  fs_orgs_ready  True once the default organizations were checked in this session
"""

import importlib
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:          # normally already true; makes the app start from any folder
    sys.path.insert(0, str(PROJECT_ROOT))

APP_NAME = "FedShield"
TAGLINE = "Privacy-Preserving Collaborative Cyber Threat Detection"
FULL_TITLE = "Privacy-Preserving Collaborative Cyber Threat Detection Using Federated Learning"
PAGE_ICON = "🛡️"

# Must be the FIRST Streamlit command of the script. Page modules never call it.
st.set_page_config(page_title=APP_NAME, page_icon=PAGE_ICON, layout="wide", initial_sidebar_state="expanded",
                   menu_items={"About": f"{APP_NAME} - {FULL_TITLE}. A final-year B.Tech CSE project."})

# label shown in the sidebar -> module with render_page()
PAGES = {
    "Dashboard": "frontend.dashboard",
    "Organizations": "frontend.organizations",
    "Dataset Management": "frontend.datasets",
    "Conventional ML": "frontend.conventional_ml",
    "Federated Learning": "frontend.federated_learning",
    "Threat Detection": "frontend.threat_detection",
    "Alerts": "frontend.alerts",
    "Analytics": "frontend.analytics",
}
DEFAULT_PAGE = "Dashboard"
FEDERATED_PAGE = "Federated Learning"
GENERIC_ERROR = "Something went wrong while showing this page. The technical details were written to the application log."

logger = logging.getLogger("fedshield.app")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def configure_logging() -> None:
    """Send log records to logs/fedshield_app.log (once per process). Technical details never reach the screen."""
    root = logging.getLogger()
    if any(getattr(handler, "_fedshield", False) for handler in root.handlers):
        return
    try:
        from config.settings import LOG_DIR, LOG_LEVEL
        level = getattr(logging, str(LOG_LEVEL).upper(), logging.INFO)
    except Exception:  # noqa: BLE001 - logging must never stop the app from starting
        LOG_DIR, level = PROJECT_ROOT / "logs", logging.INFO
    root.setLevel(level)
    if os.environ.get("PYTEST_CURRENT_TEST"):          # tests do not write into the real logs folder
        return
    try:
        Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(Path(LOG_DIR) / "fedshield_app.log", maxBytes=1_000_000, backupCount=3,
                                      encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler._fedshield = True
        root.addHandler(handler)
    except OSError:
        pass                                           # no log file is better than no application


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------
def initialize_application() -> tuple:
    """Prepare folders, database and default organizations. Returns (ok, message).

    Safe to call on every rerun: ensure_database() is a cheap check after the first call, and the default
    organizations are checked once per session. Nothing is recreated or overwritten, and no model is trained.
    """
    try:
        from config.settings import ensure_directories
        from backend import database, organization_service

        ensure_directories()
        database.ensure_database()
        if not st.session_state.get("fs_orgs_ready"):
            organization_service.ensure_default_organizations()
            st.session_state["fs_orgs_ready"] = True
        return True, ""
    except Exception as exc:  # noqa: BLE001 - reported to the user in a redacted form, logged in full
        logger.exception("Application initialization failed")
        try:
            from backend.service_common import translate_exception
            return False, translate_exception(exc).message          # folder paths are replaced by <project>
        except Exception:  # noqa: BLE001
            return False, "The application could not be initialized. See the application log for details."


def show_startup_failure(message: str) -> None:
    """Explain a failed start-up and offer a retry. The rest of the application is not rendered."""
    st.error(f"{APP_NAME} could not start: {message}")
    st.caption("Check that the project folder is writable and that the database file is not locked by another program, "
               "then try again.")
    if st.button("Retry", key="fs_retry", type="primary"):
        st.session_state.pop("fs_orgs_ready", None)
        st.rerun()


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Create the session keys owned by app.py and apply a pending programmatic navigation request."""
    goto = st.session_state.pop("fs_goto", None)
    if goto in PAGES:
        st.session_state["fs_page"] = goto           # allowed: the radio is created later in this same run
    if st.session_state.get("fs_page") not in PAGES:
        st.session_state["fs_page"] = DEFAULT_PAGE


def _training_running() -> bool:
    try:
        from backend import federated_service
        return bool(federated_service.is_training_running())
    except Exception:  # noqa: BLE001 - a status indicator must never break the page
        return False


def render_sidebar() -> str:
    """Draw the sidebar and return the selected page label."""
    with st.sidebar:
        st.markdown(f"## {PAGE_ICON} {APP_NAME}")
        st.caption(TAGLINE)
        st.radio("Navigation", list(PAGES), key="fs_page", label_visibility="collapsed")
        selected = st.session_state["fs_page"]

        st.divider()
        if _training_running():
            st.info("Federated training is running. Stay on the Federated Learning page until it finishes.")
        else:
            st.caption("Federated training: idle")
        st.caption("Offline analysis of stored traffic records. No live monitoring.")
        try:
            from config.constants import APP_VERSION
            st.caption(f"Version {APP_VERSION}")
        except Exception:  # noqa: BLE001
            pass
    return selected


# ---------------------------------------------------------------------------
# Page rendering
# ---------------------------------------------------------------------------
def render_page(label: str) -> None:
    """Import the selected page module and run its render_page(), with application-level error handling."""
    module_name = PAGES[label]
    try:
        render = importlib.import_module(module_name).render_page
    except Exception:  # noqa: BLE001 - one broken page must not stop the others
        logger.exception("Page '%s' (%s) could not be loaded", label, module_name)
        st.error(f"The '{label}' page could not be loaded. The other pages still work. "
                 "Check the application log and that all packages are installed (pip install -r requirements.txt).")
        return

    try:
        render()
    except Exception as exc:  # noqa: BLE001
        from backend import ServiceError
        if isinstance(exc, ServiceError):
            from frontend import ui
            ui.show_service_error(exc)
        else:
            logger.exception("Page '%s' failed while rendering", label)
            st.error(GENERIC_ERROR)


def render_footer() -> None:
    """Consistent footer on every page."""
    st.divider()
    st.caption(f"{APP_NAME} | {FULL_TITLE}")
    st.caption("Final-year B.Tech CSE project. Binary classification (0 = BENIGN, 1 = ATTACK) on historical records. "
               "Federated learning keeps raw data local, but model updates can still leak information: it is not a "
               "complete privacy guarantee.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """One Streamlit run of the application."""
    configure_logging()
    try:
        from frontend import ui
        ui.load_css()                                  # sidebar and error screens get the theme even if a page fails
    except Exception:  # noqa: BLE001
        logger.exception("Could not load the frontend styling")

    ok, message = initialize_application()
    if not ok:
        show_startup_failure(message)
        st.stop()

    init_session_state()
    selected = render_sidebar()
    render_page(selected)
    render_footer()


main()