"""
FedShield - backend/database.py

SQLite database layer (built-in sqlite3, no extra packages, works on Windows).

What is here
------------
* The schema (5 tables) and its constants (allowed statuses, severities, ...).
* get_connection(), initialize_database(), create_tables()
* execute_query(), fetch_one(), fetch_all(), fetch_scalar()
* transaction(): several related statements succeed or fail together.
* A small command line:  python -m backend.database --init | --status

Rules followed
--------------
* Every query is parameterized ("?" placeholders). Values are never pasted into SQL text.
  (The few places that build SQL text use fixed column/table names written in this project.)
* Foreign keys are switched ON for every connection.
* Connections are always closed. Nothing is kept open between calls.
* The database file and its folder are created automatically.
* Timestamps are UTC ISO-8601 text with microseconds (utc_now()).
* NOTHING that looks like network traffic is stored: no feature rows, no IP addresses, no
  CICIDS2017 records. Only organizations, experiment settings/metrics, detection labels with a
  confidence value, and alerts.

Callers can pass db_path to use another file (the tests do). Without it, DATABASE_PATH from
config/settings.py is used. Pass conn=<connection from transaction()> to run several
statements inside one transaction.
"""

import argparse
import logging
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional

from config import constants as C
from config.settings import DATABASE_PATH

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
BUSY_TIMEOUT_SECONDS = 30.0

# ---------------------------------------------------------------------------
# Table names (three come from constants.py, two are new in Phase 7)
# ---------------------------------------------------------------------------
TABLE_ORGANIZATIONS = C.TABLE_ORGANIZATIONS
TABLE_EXPERIMENTS = "experiments"
TABLE_TRAINING_ROUNDS = "training_rounds"
TABLE_DETECTIONS = C.TABLE_DETECTIONS
TABLE_ALERTS = C.TABLE_ALERTS
DATABASE_TABLES = (
    TABLE_ORGANIZATIONS, TABLE_EXPERIMENTS, TABLE_TRAINING_ROUNDS, TABLE_DETECTIONS, TABLE_ALERTS,
)

# ---------------------------------------------------------------------------
# Allowed values (the schema enforces them with CHECK constraints)
# ---------------------------------------------------------------------------
ORGANIZATION_TYPES = (C.ORG_TYPE_COLLEGE, C.ORG_TYPE_ENTERPRISE)

EXPERIMENT_STATUS_CREATED = "created"       # same words as the Phase 6 experiment.json
EXPERIMENT_STATUSES = (
    EXPERIMENT_STATUS_CREATED, C.RUN_STATUS_RUNNING, C.RUN_STATUS_COMPLETED, C.RUN_STATUS_FAILED,
)

# Binary task: 0 = BENIGN, 1 = ATTACK (same convention as every earlier phase).
CLASS_LABELS = {0: C.BINARY_LABELS[0].upper(), 1: C.BINARY_LABELS[1].upper()}
DETECTION_STATUS_NORMAL = "NORMAL"
DETECTION_STATUS_THREAT = "THREAT_DETECTED"
DETECTION_STATUSES = (DETECTION_STATUS_NORMAL, DETECTION_STATUS_THREAT)

SEVERITY_LOW, SEVERITY_MEDIUM, SEVERITY_HIGH, SEVERITY_CRITICAL = "LOW", "MEDIUM", "HIGH", "CRITICAL"
ALERT_SEVERITIES = (SEVERITY_LOW, SEVERITY_MEDIUM, SEVERITY_HIGH, SEVERITY_CRITICAL)
ALERT_STATUS_OPEN, ALERT_STATUS_ACKNOWLEDGED, ALERT_STATUS_RESOLVED = "OPEN", "ACKNOWLEDGED", "RESOLVED"
ALERT_STATUSES = (ALERT_STATUS_OPEN, ALERT_STATUS_ACKNOWLEDGED, ALERT_STATUS_RESOLVED)

# Paths already initialised in this process (avoids re-running CREATE TABLE on every call).
_INITIALIZED: set = set()


class DatabaseError(RuntimeError):
    """Raised for any database problem (message explains what happened)."""


class DatabaseIntegrityError(DatabaseError):
    """Raised when a constraint is violated (foreign key, UNIQUE, CHECK, NOT NULL)."""


class ExecuteResult(NamedTuple):
    """Result of execute_query(): rows changed and the id of the last inserted row."""
    rowcount: int
    lastrowid: Optional[int]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    """Return the current UTC time as ISO-8601 text (always with microseconds)."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def get_database_path(db_path=None) -> Path:
    """Return db_path, or the configured project database path (read at call time)."""
    return Path(db_path) if db_path is not None else Path(DATABASE_PATH)


def _path_key(path: Path) -> str:
    return str(path.resolve())


def _wrap_error(exc: sqlite3.Error, action: str) -> DatabaseError:
    """Convert a sqlite3 exception into a DatabaseError (or DatabaseIntegrityError)."""
    if isinstance(exc, sqlite3.IntegrityError):
        return DatabaseIntegrityError(f"{action}: a database constraint was violated ({exc}).")
    return DatabaseError(f"{action}: {exc}")


def _params(params) -> Any:
    """Normalise query parameters (tuple/list or dict)."""
    if params is None:
        return ()
    return params if isinstance(params, dict) else tuple(params)


def _sql_values(values) -> str:
    """Render ('a', 'b') for CHECK constraints. Only used with this module's own constants."""
    return "(" + ", ".join(f"'{value}'" for value in values) + ")"


def _metric_column(name: str) -> str:
    """A REAL column that must be between 0 and 1 when it is not NULL."""
    return f"{name} REAL CHECK ({name} BETWEEN 0 AND 1)"


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
def _schema_statements() -> list:
    """Return every CREATE statement (all idempotent: IF NOT EXISTS)."""
    return [
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_ORGANIZATIONS} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            organization_code TEXT NOT NULL UNIQUE COLLATE NOCASE,
            organization_name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            organization_type TEXT NOT NULL CHECK (organization_type IN {_sql_values(ORGANIZATION_TYPES)}),
            description TEXT,
            created_at TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
        )""",
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_EXPERIMENTS} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id TEXT NOT NULL UNIQUE,
            dataset_name TEXT NOT NULL,
            model_name TEXT NOT NULL,
            aggregation_strategy TEXT NOT NULL,
            total_rounds INTEGER CHECK (total_rounds >= 1),
            rounds_completed INTEGER NOT NULL DEFAULT 0 CHECK (rounds_completed >= 0),
            local_epochs INTEGER CHECK (local_epochs >= 1),
            batch_size INTEGER CHECK (batch_size >= 1),
            learning_rate REAL CHECK (learning_rate > 0),
            random_seed INTEGER,
            started_at TEXT,
            completed_at TEXT,
            status TEXT NOT NULL DEFAULT '{EXPERIMENT_STATUS_CREATED}'
                CHECK (status IN {_sql_values(EXPERIMENT_STATUSES)}),
            {_metric_column('final_accuracy')},
            {_metric_column('final_precision')},
            {_metric_column('final_recall')},
            {_metric_column('final_f1_score')},
            {_metric_column('final_roc_auc')},
            global_model_path TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL
        )""",
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_TRAINING_ROUNDS} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id TEXT NOT NULL
                REFERENCES {TABLE_EXPERIMENTS} (experiment_id) ON DELETE CASCADE,
            round_number INTEGER NOT NULL CHECK (round_number >= 0),
            aggregated INTEGER CHECK (aggregated IN (0, 1)),
            num_clients_fit INTEGER CHECK (num_clients_fit >= 0),
            total_training_examples INTEGER CHECK (total_training_examples >= 0),
            {_metric_column('global_accuracy')},
            global_loss REAL CHECK (global_loss >= 0),
            {_metric_column('global_precision')},
            {_metric_column('global_recall')},
            {_metric_column('global_f1_score')},
            created_at TEXT NOT NULL,
            UNIQUE (experiment_id, round_number)
        )""",
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_DETECTIONS} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            organization_id INTEGER NOT NULL
                REFERENCES {TABLE_ORGANIZATIONS} (id) ON DELETE RESTRICT,
            experiment_id TEXT
                REFERENCES {TABLE_EXPERIMENTS} (experiment_id) ON DELETE SET NULL,
            model_type TEXT,
            predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
            predicted_label TEXT NOT NULL CHECK (predicted_label IN {_sql_values(CLASS_LABELS.values())}),
            confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
            detection_status TEXT NOT NULL CHECK (detection_status IN {_sql_values(DETECTION_STATUSES)}),
            detected_at TEXT NOT NULL,
            CHECK ((predicted_class = 0 AND predicted_label = '{CLASS_LABELS[0]}')
                OR (predicted_class = 1 AND predicted_label = '{CLASS_LABELS[1]}'))
        )""",
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_ALERTS} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            organization_id INTEGER NOT NULL
                REFERENCES {TABLE_ORGANIZATIONS} (id) ON DELETE RESTRICT,
            detection_id INTEGER
                REFERENCES {TABLE_DETECTIONS} (id) ON DELETE SET NULL,
            alert_type TEXT NOT NULL,
            severity TEXT NOT NULL CHECK (severity IN {_sql_values(ALERT_SEVERITIES)}),
            message TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT '{ALERT_STATUS_OPEN}' CHECK (status IN {_sql_values(ALERT_STATUSES)}),
            created_at TEXT NOT NULL,
            acknowledged_at TEXT,
            resolved_at TEXT,
            CHECK ((status = '{ALERT_STATUS_RESOLVED}') = (resolved_at IS NOT NULL))
        )""",
        f"CREATE INDEX IF NOT EXISTS idx_experiments_status ON {TABLE_EXPERIMENTS} (status)",
        f"CREATE INDEX IF NOT EXISTS idx_detections_organization ON {TABLE_DETECTIONS} (organization_id)",
        f"CREATE INDEX IF NOT EXISTS idx_detections_experiment ON {TABLE_DETECTIONS} (experiment_id)",
        f"CREATE INDEX IF NOT EXISTS idx_alerts_organization ON {TABLE_ALERTS} (organization_id)",
        f"CREATE INDEX IF NOT EXISTS idx_alerts_status ON {TABLE_ALERTS} (status)",
        f"CREATE INDEX IF NOT EXISTS idx_alerts_severity ON {TABLE_ALERTS} (severity)",
        f"CREATE INDEX IF NOT EXISTS idx_alerts_created ON {TABLE_ALERTS} (created_at)",
    ]


# ---------------------------------------------------------------------------
# Connections and transactions
# ---------------------------------------------------------------------------
def _open_connection(path: Path) -> sqlite3.Connection:
    """Open a connection: dictionary-like rows, foreign keys ON, manual transaction control."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DatabaseError(f"Cannot create the database folder '{path.parent}': {exc}") from exc
    conn = None
    try:
        # isolation_level=None = autocommit; transactions are started explicitly (see _atomic).
        conn = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn
    except sqlite3.Error as exc:
        if conn is not None:
            conn.close()
        raise _wrap_error(exc, f"Cannot open the database '{path}'") from exc


@contextmanager
def _atomic(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """BEGIN ... COMMIT (ROLLBACK on any error). Joins an already running transaction."""
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE")       # takes the write lock now, so we never fail half-way
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise


def create_tables(conn: sqlite3.Connection) -> None:
    """Create every table and index that does not exist yet (safe to call repeatedly)."""
    try:
        with _atomic(conn):
            for statement in _schema_statements():
                conn.execute(statement)
    except sqlite3.Error as exc:
        raise _wrap_error(exc, "Could not create the database tables") from exc


def initialize_database(db_path=None) -> Path:
    """Create the database file and all tables if needed. Returns the database path."""
    path = get_database_path(db_path)
    conn = _open_connection(path)
    try:
        current = conn.execute("PRAGMA user_version").fetchone()[0]
        if current > SCHEMA_VERSION:
            raise DatabaseError(
                f"The database '{path}' was created by a newer FedShield (schema {current}, "
                f"this code supports up to {SCHEMA_VERSION})."
            )
        create_tables(conn)
        if current < SCHEMA_VERSION:
            conn.execute(f"PRAGMA user_version = {int(SCHEMA_VERSION)}")
    except sqlite3.Error as exc:
        raise _wrap_error(exc, f"Could not initialize the database '{path}'") from exc
    finally:
        conn.close()
    _INITIALIZED.add(_path_key(path))
    return path


def ensure_database(db_path=None) -> Path:
    """Initialise the database once per process (and again if the file was deleted)."""
    path = get_database_path(db_path)
    if _path_key(path) in _INITIALIZED and path.exists():
        return path
    return initialize_database(path)


def get_connection(db_path=None, initialize: bool = True) -> sqlite3.Connection:
    """Return an open connection (foreign keys ON). THE CALLER MUST CLOSE IT.

    Prefer transaction() or the fetch_/execute_ helpers, which close connections for you.
    """
    path = ensure_database(db_path) if initialize else get_database_path(db_path)
    return _open_connection(path)


@contextmanager
def transaction(db_path=None) -> Iterator[sqlite3.Connection]:
    """Context manager: commit when the block ends normally, roll back on any exception.

        with transaction() as conn:
            execute_query("INSERT ...", (...), conn=conn)
            execute_query("UPDATE ...", (...), conn=conn)
    """
    path = ensure_database(db_path)
    conn = _open_connection(path)
    try:
        with _atomic(conn):
            yield conn
    except sqlite3.Error as exc:
        raise _wrap_error(exc, "Database operation failed") from exc
    finally:
        conn.close()


@contextmanager
def _read_connection(db_path=None) -> Iterator[sqlite3.Connection]:
    path = ensure_database(db_path)
    conn = _open_connection(path)
    try:
        yield conn
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------
def _run(conn: sqlite3.Connection, sql: str, params) -> ExecuteResult:
    if not isinstance(sql, str) or not sql.strip():
        raise DatabaseError("The SQL text must be a non-empty string.")
    try:
        cursor = conn.execute(sql, _params(params))
        return ExecuteResult(cursor.rowcount, cursor.lastrowid)
    except sqlite3.Error as exc:
        raise _wrap_error(exc, "Query failed") from exc


def _fetch(conn: sqlite3.Connection, sql: str, params, one: bool):
    if not isinstance(sql, str) or not sql.strip():
        raise DatabaseError("The SQL text must be a non-empty string.")
    try:
        cursor = conn.execute(sql, _params(params))
        if one:
            row = cursor.fetchone()
            return None if row is None else dict(row)
        return [dict(row) for row in cursor.fetchall()]
    except sqlite3.Error as exc:
        raise _wrap_error(exc, "Query failed") from exc


def execute_query(sql: str, params=(), *, conn: Optional[sqlite3.Connection] = None, db_path=None) -> ExecuteResult:
    """Run one INSERT/UPDATE/DELETE. With conn it joins that transaction; otherwise it commits itself."""
    if conn is not None:
        return _run(conn, sql, params)
    with transaction(db_path) as own:
        return _run(own, sql, params)


def fetch_one(sql: str, params=(), *, conn: Optional[sqlite3.Connection] = None, db_path=None) -> Optional[dict]:
    """Return the first row as a dictionary, or None when there is no row."""
    if conn is not None:
        return _fetch(conn, sql, params, one=True)
    with _read_connection(db_path) as own:
        return _fetch(own, sql, params, one=True)


def fetch_all(sql: str, params=(), *, conn: Optional[sqlite3.Connection] = None, db_path=None) -> list:
    """Return all rows as a list of dictionaries (empty list when there are none)."""
    if conn is not None:
        return _fetch(conn, sql, params, one=False)
    with _read_connection(db_path) as own:
        return _fetch(own, sql, params, one=False)


def fetch_scalar(sql: str, params=(), *, conn: Optional[sqlite3.Connection] = None, db_path=None) -> Any:
    """Return the first column of the first row (for example a COUNT), or None."""
    row = fetch_one(sql, params, conn=conn, db_path=db_path)
    return None if row is None else next(iter(row.values()))


# ---------------------------------------------------------------------------
# Status / diagnostics
# ---------------------------------------------------------------------------
def get_table_counts(db_path=None) -> dict:
    """Return {table_name: number_of_rows} for every FedShield table."""
    return {table: int(fetch_scalar(f"SELECT COUNT(*) FROM {table}", db_path=db_path) or 0)
            for table in DATABASE_TABLES}


def check_database(db_path=None) -> dict:
    """Run SQLite's own integrity and foreign-key checks and return a status dictionary."""
    integrity = fetch_all("PRAGMA integrity_check", db_path=db_path)
    violations = fetch_all("PRAGMA foreign_key_check", db_path=db_path)
    return {
        "path": str(get_database_path(db_path)),
        "schema_version": fetch_scalar("PRAGMA user_version", db_path=db_path),
        "integrity": [next(iter(r.values())) for r in integrity],
        "foreign_key_violations": len(violations),
        "tables": get_table_counts(db_path),
    }


def main(argv=None) -> int:
    """Command line: --init creates the database (and the 3 default organizations); --status shows it."""
    parser = argparse.ArgumentParser(prog="python -m backend.database", description="FedShield SQLite database.")
    parser.add_argument("--init", action="store_true", help="create the database, tables and default organizations")
    parser.add_argument("--no-seed", action="store_true", help="with --init: do not add the default organizations")
    parser.add_argument("--status", action="store_true", help="show tables, row counts and integrity checks")
    parser.add_argument("--db-path", default=None, help="use another database file (default: project database)")
    args = parser.parse_args(argv)
    if not (args.init or args.status):
        parser.print_help()
        return 0
    try:
        if args.init:
            path = initialize_database(args.db_path)
            print(f"Database ready: {path}")
            if not args.no_seed:
                from backend.organization_manager import initialize_default_organizations  # lazy: avoids a cycle
                result = initialize_default_organizations(db_path=args.db_path)
                print(f"Default organizations - created: {result['created'] or 'none'}; "
                      f"already present: {result['existing'] or 'none'}")
        info = check_database(args.db_path)
        print(f"Database      : {info['path']}")
        print(f"Schema version: {info['schema_version']}")
        print(f"Integrity     : {', '.join(info['integrity'])}")
        print(f"FK violations : {info['foreign_key_violations']}")
        for table, count in info["tables"].items():
            print(f"  {table:<18}{count:>8} row(s)")
        return 0
    except (DatabaseError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())