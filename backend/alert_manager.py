"""
FedShield - backend/alert_manager.py

Database operations for DETECTIONS and ALERTS.

Detections: one row per classified traffic record: organization, label (0 = BENIGN, 1 = ATTACK),
confidence (0-1) and optional experiment/model type. The traffic record itself is NEVER stored.
Alerts    : security alerts for an organization, optionally linked to a detection.

Alert lifecycle: OPEN -> ACKNOWLEDGED -> RESOLVED (an OPEN alert may also go straight to RESOLVED).
"Open alerts" means status OPEN (use include_acknowledged=True to count unresolved ones).

Nothing here invents data: alerts and detections exist only when a caller creates them from a real
model prediction (see create_detection_from_prediction).
"""

import math
from numbers import Integral, Real
from typing import Optional

from backend.database import (
    ALERT_SEVERITIES,
    ALERT_STATUS_ACKNOWLEDGED,
    ALERT_STATUS_OPEN,
    ALERT_STATUS_RESOLVED,
    ALERT_STATUSES,
    CLASS_LABELS,
    DETECTION_STATUS_NORMAL,
    DETECTION_STATUS_THREAT,
    SEVERITY_HIGH,
    DatabaseIntegrityError,
    execute_query,
    fetch_all,
    fetch_one,
    fetch_scalar,
    transaction,
    utc_now,
)
from backend.organization_manager import require_organization

_STATUS_ALIASES = {"NEW": ALERT_STATUS_OPEN}       # constants.ALERT_STATUS_NEW = "new"

_ALERT_SELECT = (
    "SELECT a.*, o.organization_code, o.organization_name "
    "FROM alerts a JOIN organizations o ON o.id = a.organization_id"
)
_DETECTION_SELECT = (
    "SELECT d.*, o.organization_code, o.organization_name "
    "FROM detections d JOIN organizations o ON o.id = d.organization_id"
)


class AlertManagerError(ValueError):
    """Base class for alert/detection errors."""


class AlertError(AlertManagerError):
    """Invalid alert data or an invalid alert state change."""


class AlertNotFoundError(AlertError):
    """The alert ID does not exist."""


class DetectionError(AlertManagerError):
    """Invalid detection data."""


class DetectionNotFoundError(DetectionError):
    """The detection ID does not exist."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def normalize_severity(severity) -> str:
    """Return LOW / MEDIUM / HIGH / CRITICAL (input is case-insensitive) or raise AlertError."""
    value = severity.strip().upper() if isinstance(severity, str) else ""
    if value not in ALERT_SEVERITIES:
        raise AlertError(f"Invalid severity {severity!r}. Allowed: {list(ALERT_SEVERITIES)}")
    return value


def normalize_alert_status(status) -> str:
    """Return OPEN / ACKNOWLEDGED / RESOLVED (case-insensitive; 'new' = OPEN) or raise AlertError."""
    value = status.strip().upper() if isinstance(status, str) else ""
    value = _STATUS_ALIASES.get(value, value)
    if value not in ALERT_STATUSES:
        raise AlertError(f"Invalid alert status {status!r}. Allowed: {list(ALERT_STATUSES)}")
    return value


def _check_id(value, name: str, error=AlertError) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise error(f"{name} must be a positive integer (got {value!r}).")
    return int(value)


def _clean_text(value, name: str, max_length: int, error=AlertError) -> str:
    if not isinstance(value, str):
        raise error(f"{name} must be text.")
    text = " ".join(value.split())
    if not 1 <= len(text) <= max_length:
        raise error(f"{name} must have 1 to {max_length} characters.")
    return text


def _limit_clause(limit) -> tuple:
    if limit is None:
        return "", ()
    if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1:
        raise AlertError(f"limit must be a positive integer or None (got {limit!r}).")
    return " LIMIT ?", (int(limit),)


# ===========================================================================
# DETECTIONS
# ===========================================================================
def create_detection(organization, predicted_class, confidence, experiment_id: Optional[str] = None,
                     model_type: Optional[str] = None, *, db_path=None) -> dict:
    """Store one detection result.

    organization    : organization ID or code
    predicted_class : 0 (BENIGN) or 1 (ATTACK)
    confidence      : model confidence in the PREDICTED class, as a fraction between 0 and 1
    experiment_id   : optional Phase 6 experiment that produced the model
    model_type      : optional text such as 'random_forest' or 'mlp'
    The label and status are derived from predicted_class. No traffic data is accepted or stored.
    """
    if isinstance(predicted_class, bool) or not isinstance(predicted_class, Integral) or int(predicted_class) not in (0, 1):
        raise DetectionError(f"predicted_class must be 0 (BENIGN) or 1 (ATTACK) (got {predicted_class!r}).")
    if (isinstance(confidence, bool) or not isinstance(confidence, Real)
            or not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0):
        raise DetectionError(f"confidence must be a number between 0 and 1 (got {confidence!r}).")
    if model_type is not None:
        model_type = _clean_text(model_type, "model_type", 50, DetectionError)
    if experiment_id is not None:
        experiment_id = _clean_text(experiment_id, "experiment_id", 64, DetectionError)

    code = int(predicted_class)
    status = DETECTION_STATUS_THREAT if code == 1 else DETECTION_STATUS_NORMAL
    try:
        with transaction(db_path) as conn:
            org = require_organization(organization, conn=conn)
            if experiment_id is not None and not fetch_one(
                "SELECT id FROM experiments WHERE experiment_id = ?", (experiment_id,), conn=conn
            ):
                raise DetectionError(f"Experiment '{experiment_id}' does not exist in the database.")
            result = execute_query(
                "INSERT INTO detections (organization_id, experiment_id, model_type, predicted_class, "
                "predicted_label, confidence, detection_status, detected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (org["id"], experiment_id, model_type, code, CLASS_LABELS[code], float(confidence), status, utc_now()),
                conn=conn,
            )
            return fetch_one(f"{_DETECTION_SELECT} WHERE d.id = ?", (result.lastrowid,), conn=conn)
    except DatabaseIntegrityError as exc:
        raise DetectionError(f"The detection could not be saved: {exc}") from exc


def create_detection_from_prediction(organization, prediction: dict, experiment_id: Optional[str] = None,
                                     model_type: Optional[str] = None, *, db_path=None) -> dict:
    """Store the result of machine_learning.predict.predict_traffic() (a dict).

    Only prediction_code and confidence_percent are used. No other key (and no traffic data) is copied.
    """
    if not isinstance(prediction, dict):
        raise DetectionError("prediction must be the dictionary returned by predict_traffic().")
    code, percent = prediction.get("prediction_code"), prediction.get("confidence_percent")
    if code is None or percent is None:
        raise DetectionError("The prediction has no valid prediction_code/confidence_percent "
                             "(was the record classified successfully?).")
    if isinstance(percent, bool) or not isinstance(percent, Real):
        raise DetectionError("confidence_percent must be a number.")
    return create_detection(organization, code, float(percent) / 100.0, experiment_id,
                            model_type or prediction.get("model_type"), db_path=db_path)


def get_detection(detection_id: int, *, db_path=None) -> Optional[dict]:
    """Return one detection (with organization code/name) or None."""
    return fetch_one(f"{_DETECTION_SELECT} WHERE d.id = ?", (_check_id(detection_id, "detection_id", DetectionError),),
                     db_path=db_path)


def get_recent_detections(limit: int = 10, organization=None, *, db_path=None) -> list:
    """Return the newest detections first, optionally for one organization."""
    clause, extra = _limit_clause(limit)
    where, params = "", ()
    if organization is not None:
        org = require_organization(organization, db_path=db_path)
        where, params = " WHERE d.organization_id = ?", (org["id"],)
    return fetch_all(f"{_DETECTION_SELECT}{where} ORDER BY d.detected_at DESC, d.id DESC{clause}",
                     (*params, *extra), db_path=db_path)


# ===========================================================================
# ALERTS
# ===========================================================================
def _fetch_alert(conn, alert_id: int) -> Optional[dict]:
    return fetch_one(f"{_ALERT_SELECT} WHERE a.id = ?", (alert_id,), conn=conn)


def create_alert(organization, alert_type: str, severity: str, message: str,
                 detection_id: Optional[int] = None, *, db_path=None) -> dict:
    """Create an OPEN alert for an organization and return it.

    A linked detection must exist and belong to the same organization.
    """
    kind = _clean_text(alert_type, "alert_type", 50)
    level = normalize_severity(severity)
    text = _clean_text(message, "message", 500)
    if detection_id is not None:
        detection_id = _check_id(detection_id, "detection_id")
    try:
        with transaction(db_path) as conn:
            org = require_organization(organization, conn=conn)
            if detection_id is not None:
                detection = fetch_one("SELECT organization_id FROM detections WHERE id = ?", (detection_id,), conn=conn)
                if detection is None:
                    raise DetectionNotFoundError(f"Detection {detection_id} does not exist.")
                if detection["organization_id"] != org["id"]:
                    raise AlertError("The detection belongs to a different organization.")
            result = execute_query(
                "INSERT INTO alerts (organization_id, detection_id, alert_type, severity, message, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (org["id"], detection_id, kind, level, text, ALERT_STATUS_OPEN, utc_now()), conn=conn,
            )
            return _fetch_alert(conn, result.lastrowid)
    except DatabaseIntegrityError as exc:
        raise AlertError(f"The alert could not be saved: {exc}") from exc


def create_alert_for_detection(detection_id: int, severity: str = SEVERITY_HIGH,
                               alert_type: str = "THREAT_DETECTED", message: Optional[str] = None,
                               *, db_path=None) -> dict:
    """Create an alert for an ATTACK detection. BENIGN detections cannot raise alerts."""
    detection = get_detection(detection_id, db_path=db_path)
    if detection is None:
        raise DetectionNotFoundError(f"Detection {detection_id} does not exist.")
    if detection["predicted_class"] != 1:
        raise AlertError("Only ATTACK detections can raise an alert.")
    text = message or (f"Malicious traffic detected by {detection['model_type'] or 'the model'} "
                       f"with {100 * detection['confidence']:.1f}% confidence.")
    return create_alert(detection["organization_id"], alert_type, severity, text, detection["id"], db_path=db_path)


def get_alert(alert_id: int, *, db_path=None) -> Optional[dict]:
    """Return one alert (with organization code/name) or None."""
    return fetch_one(f"{_ALERT_SELECT} WHERE a.id = ?", (_check_id(alert_id, "alert_id"),), db_path=db_path)


def _query_alerts(where: str, params: tuple, limit, db_path) -> list:
    clause, extra = _limit_clause(limit)
    return fetch_all(f"{_ALERT_SELECT}{where} ORDER BY a.created_at DESC, a.id DESC{clause}",
                     (*params, *extra), db_path=db_path)


def get_all_alerts(limit: Optional[int] = None, *, db_path=None) -> list:
    """Return all alerts, newest first."""
    return _query_alerts("", (), limit, db_path)


def get_alerts_by_organization(organization, limit: Optional[int] = None, *, db_path=None) -> list:
    """Return the alerts of one organization (ID or code), newest first."""
    org = require_organization(organization, db_path=db_path)
    return _query_alerts(" WHERE a.organization_id = ?", (org["id"],), limit, db_path)


def get_alerts_by_severity(severity: str, limit: Optional[int] = None, *, db_path=None) -> list:
    """Return the alerts with a given severity, newest first."""
    return _query_alerts(" WHERE a.severity = ?", (normalize_severity(severity),), limit, db_path)


def get_alerts_by_status(status: str, limit: Optional[int] = None, *, db_path=None) -> list:
    """Return the alerts with a given status, newest first."""
    return _query_alerts(" WHERE a.status = ?", (normalize_alert_status(status),), limit, db_path)


def get_recent_alerts(limit: int = 10, organization=None, *, db_path=None) -> list:
    """Return the newest alerts, optionally for one organization."""
    if organization is None:
        return get_all_alerts(limit, db_path=db_path)
    return get_alerts_by_organization(organization, limit, db_path=db_path)


def _change_status(alert_id: int, new_status: str, allowed_from: tuple, timestamp_column: str, db_path) -> dict:
    """Atomic status change; explains clearly why a change is refused."""
    alert_id = _check_id(alert_id, "alert_id")
    marks = ", ".join("?" for _ in allowed_from)
    with transaction(db_path) as conn:
        result = execute_query(
            f"UPDATE alerts SET status = ?, {timestamp_column} = ? WHERE id = ? AND status IN ({marks})",
            (new_status, utc_now(), alert_id, *allowed_from), conn=conn,   # timestamp_column is a fixed name
        )
        if result.rowcount == 0:
            current = fetch_one("SELECT status FROM alerts WHERE id = ?", (alert_id,), conn=conn)
            if current is None:
                raise AlertNotFoundError(f"Alert {alert_id} does not exist.")
            raise AlertError(f"Alert {alert_id} is {current['status']}; it cannot become {new_status} "
                             f"(allowed only from {list(allowed_from)}).")
        return _fetch_alert(conn, alert_id)


def acknowledge_alert(alert_id: int, *, db_path=None) -> dict:
    """OPEN -> ACKNOWLEDGED. Raises AlertNotFoundError / AlertError otherwise."""
    return _change_status(alert_id, ALERT_STATUS_ACKNOWLEDGED, (ALERT_STATUS_OPEN,), "acknowledged_at", db_path)


def resolve_alert(alert_id: int, *, db_path=None) -> dict:
    """OPEN or ACKNOWLEDGED -> RESOLVED (sets resolved_at)."""
    return _change_status(alert_id, ALERT_STATUS_RESOLVED, (ALERT_STATUS_OPEN, ALERT_STATUS_ACKNOWLEDGED),
                          "resolved_at", db_path)


def count_open_alerts(organization=None, include_acknowledged: bool = False, *, db_path=None) -> int:
    """Count OPEN alerts (plus ACKNOWLEDGED ones when include_acknowledged=True)."""
    statuses = (ALERT_STATUS_OPEN, ALERT_STATUS_ACKNOWLEDGED) if include_acknowledged else (ALERT_STATUS_OPEN,)
    sql = f"SELECT COUNT(*) FROM alerts WHERE status IN ({', '.join('?' for _ in statuses)})"
    params = list(statuses)
    if organization is not None:
        sql += " AND organization_id = ?"
        params.append(require_organization(organization, db_path=db_path)["id"])
    return int(fetch_scalar(sql, params, db_path=db_path) or 0)


def get_alert_summary(organization=None, *, db_path=None) -> dict:
    """Return {'total', 'open', 'by_status', 'by_severity'} (all counts present, zero when empty)."""
    sql = "SELECT status, severity, COUNT(*) AS n FROM alerts"
    params: tuple = ()
    if organization is not None:
        sql += " WHERE organization_id = ?"
        params = (require_organization(organization, db_path=db_path)["id"],)
    by_status = {s: 0 for s in ALERT_STATUSES}
    by_severity = {s: 0 for s in ALERT_SEVERITIES}
    for row in fetch_all(sql + " GROUP BY status, severity", params, db_path=db_path):
        by_status[row["status"]] += row["n"]
        by_severity[row["severity"]] += row["n"]
    return {"total": sum(by_status.values()), "open": by_status[ALERT_STATUS_OPEN],
            "by_status": by_status, "by_severity": by_severity}

def get_detection_summary(organization=None, *, db_path=None) -> dict:
    """Return {'total', 'benign', 'attack', 'attack_percent'} for all detections (or one organization)."""
    sql, params = "SELECT predicted_class, COUNT(*) AS n FROM detections", ()
    if organization is not None:
        org = require_organization(organization, db_path=db_path)
        sql, params = sql + " WHERE organization_id = ?", (org["id"],)
    counts = {0: 0, 1: 0}
    for row in fetch_all(sql + " GROUP BY predicted_class", params, db_path=db_path):
        counts[row["predicted_class"]] = row["n"]
    total = counts[0] + counts[1]
    return {"total": total, "benign": counts[0], "attack": counts[1],
            "attack_percent": round(100.0 * counts[1] / total, 2) if total else 0.0}


def create_detections_bulk(organization, items, experiment_id: Optional[str] = None,
                           model_type: Optional[str] = None, *, db_path=None) -> list:
    """Store many detections in ONE transaction. items = [(predicted_class, confidence), ...].

    Returns the new detection IDs in the same order. Nothing is saved if any item is invalid.
    Only label code and confidence are stored (never traffic data).
    """
    if not isinstance(items, (list, tuple)) or not items:
        raise DetectionError("items must be a non-empty list of (predicted_class, confidence) pairs.")
    clean = []
    for position, item in enumerate(items):
        try:
            code, confidence = item
        except (TypeError, ValueError):
            raise DetectionError(f"Item {position} must be a (predicted_class, confidence) pair.") from None
        if isinstance(code, bool) or not isinstance(code, Integral) or int(code) not in (0, 1):
            raise DetectionError(f"Item {position}: predicted_class must be 0 or 1 (got {code!r}).")
        if (isinstance(confidence, bool) or not isinstance(confidence, Real)
                or not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0):
            raise DetectionError(f"Item {position}: confidence must be between 0 and 1 (got {confidence!r}).")
        clean.append((int(code), float(confidence)))
    if model_type is not None:
        model_type = _clean_text(model_type, "model_type", 50, DetectionError)
    if experiment_id is not None:
        experiment_id = _clean_text(experiment_id, "experiment_id", 64, DetectionError)
    try:
        with transaction(db_path) as conn:
            org = require_organization(organization, conn=conn)
            if experiment_id is not None and not fetch_one(
                "SELECT id FROM experiments WHERE experiment_id = ?", (experiment_id,), conn=conn
            ):
                raise DetectionError(f"Experiment '{experiment_id}' does not exist in the database.")
            ids = []
            for code, confidence in clean:
                result = execute_query(
                    "INSERT INTO detections (organization_id, experiment_id, model_type, predicted_class, "
                    "predicted_label, confidence, detection_status, detected_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (org["id"], experiment_id, model_type, code, CLASS_LABELS[code], confidence,
                     DETECTION_STATUS_THREAT if code == 1 else DETECTION_STATUS_NORMAL, utc_now()),
                    conn=conn,
                )
                ids.append(result.lastrowid)
            return ids
    except DatabaseIntegrityError as exc:
        raise DetectionError(f"The detections could not be saved: {exc}") from exc