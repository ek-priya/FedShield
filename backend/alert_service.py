"""
FedShield - backend/alert_service.py

Alert service: severity rule + the retrieval/status operations of Phase 7 alert_manager.

SEVERITY RULE (transparent, configurable)
  An alert exists only for an ATTACK detection. Its severity comes from the model's confidence that the record
  is an attack (a probability between 0 and 1):
        confidence >= 0.99 -> CRITICAL      confidence >= 0.90 -> HIGH
        confidence >= 0.75 -> MEDIUM        otherwise           -> LOW
  Thresholds can be changed per call. Limitation: the classifier is binary, so it cannot tell the attack TYPE or
  the damage. Severity expresses how sure the model is, not how harmful the attack is. Confidence values of
  a Random Forest are vote shares, not calibrated probabilities.

Functions (raise ServiceError subclasses):
  determine_severity(attack_confidence, thresholds=None) -> "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
  get_severity_rules(thresholds=None) -> dict
  create_alert_for_detection(detection_id, thresholds=None, min_confidence=0.5, message=None) -> alert dict
  get_alerts(organization=None, severity=None, status=None, limit=None) -> list[dict]
  get_alert(alert_id) -> dict            get_recent_alerts(limit=10, organization=None) -> list[dict]
  acknowledge_alert(alert_id) / resolve_alert(alert_id) -> alert dict
  get_alert_counts(organization=None) -> {"total","open","unresolved","by_status","by_severity"}
Alert dict keys: id, organization_id, organization_code, organization_name, detection_id, alert_type, severity,
message, status, created_at, acknowledged_at, resolved_at.
"""

from typing import Optional

from backend import alert_manager as am
from backend.service_common import InvalidInputError, NotFoundError, guarded, require_int, require_number

DEFAULT_SEVERITY_THRESHOLDS = {"critical": 0.99, "high": 0.90, "medium": 0.75}
DEFAULT_MIN_ALERT_CONFIDENCE = 0.5


def resolve_thresholds(thresholds: Optional[dict] = None) -> dict:
    """Merge custom thresholds over the defaults and validate (critical > high > medium, all in (0, 1])."""
    merged = dict(DEFAULT_SEVERITY_THRESHOLDS)
    if thresholds:
        unknown = sorted(set(thresholds) - set(merged))
        if unknown:
            raise InvalidInputError(f"Unknown severity threshold(s) {unknown}. Allowed: {sorted(merged)}")
        merged.update(thresholds)
    clean = {key: require_number(value, f"threshold '{key}'", low=0.0, high=1.0, low_open=True)
             for key, value in merged.items()}
    if not clean["critical"] > clean["high"] > clean["medium"]:
        raise InvalidInputError("Severity thresholds must satisfy critical > high > medium.")
    return clean


def determine_severity(attack_confidence: float, thresholds: Optional[dict] = None) -> str:
    """Map the model's attack confidence (0-1) to a severity level using the documented rule."""
    confidence = require_number(attack_confidence, "attack_confidence", low=0.0, high=1.0)
    limits = resolve_thresholds(thresholds)
    if confidence >= limits["critical"]:
        return "CRITICAL"    
    if confidence >= limits["high"]:
        return "HIGH"
    if confidence >= limits["medium"]:
        return "MEDIUM"
    return "LOW"


def get_severity_rules(thresholds: Optional[dict] = None) -> dict:
    """Describe the severity rule so the UI can display it."""
    limits = resolve_thresholds(thresholds)
    return {
        "basis": "The model's confidence that the record is an ATTACK (0-1).",
        "levels": [
            {"severity": "CRITICAL", "condition": f"confidence >= {limits['critical']:.2f}"},
            {"severity": "HIGH", "condition": f"{limits['high']:.2f} <= confidence < {limits['critical']:.2f}"},
            {"severity": "MEDIUM", "condition": f"{limits['medium']:.2f} <= confidence < {limits['high']:.2f}"},
            {"severity": "LOW", "condition": f"confidence < {limits['medium']:.2f}"},
        ],
        "thresholds": limits,
        "default_min_alert_confidence": DEFAULT_MIN_ALERT_CONFIDENCE,
        "alerts_for": "ATTACK detections only. BENIGN detections never raise alerts.",
        "limitation": ("The classifier is binary: severity reflects model confidence, not the type or impact of the "
                       "attack. Random Forest confidence is a vote share, not a calibrated probability."),
    }


@guarded
def create_alert_for_detection(detection_id: int, thresholds: Optional[dict] = None,
                               min_confidence: float = DEFAULT_MIN_ALERT_CONFIDENCE,
                               message: Optional[str] = None) -> dict:
    """Create an OPEN alert for a stored ATTACK detection, with severity from the documented rule."""
    minimum = require_number(min_confidence, "min_confidence", low=0.0, high=1.0)
    detection = am.get_detection(detection_id)
    if detection is None:
        raise NotFoundError(f"Detection {detection_id} does not exist.")
    if detection["predicted_class"] != 1:
        raise InvalidInputError(f"Detection {detection_id} is BENIGN; no alert is raised for benign traffic.")
    confidence = detection["confidence"]
    if confidence < minimum:
        raise InvalidInputError(f"Detection {detection_id} has confidence {confidence:.2f}, below the alert "
                                f"minimum {minimum:.2f}.")
    severity = determine_severity(confidence, thresholds)
    text = message or (f"Malicious traffic detected (model: {detection['model_type'] or 'unknown'}, attack "
                       f"confidence {100 * confidence:.1f}%, severity {severity} by the confidence rule).")
    return am.create_alert_for_detection(detection["id"], severity=severity, alert_type="THREAT_DETECTED",
                                         message=text)


@guarded
def get_alert(alert_id: int) -> dict:
    """Return one alert (NotFoundError if it does not exist)."""
    alert = am.get_alert(alert_id)
    if alert is None:
        raise NotFoundError(f"Alert {alert_id} does not exist.")
    return alert


@guarded
def get_alerts(organization=None, severity: Optional[str] = None, status: Optional[str] = None,
               limit: Optional[int] = None) -> list:
    """Return alerts (newest first). Filters can be combined: organization (id or code), severity, status."""
    if limit is not None:
        limit = require_int(limit, "limit", 1)
    level = am.normalize_severity(severity) if severity is not None else None
    state = am.normalize_alert_status(status) if status is not None else None
    if organization is not None:
        rows = am.get_alerts_by_organization(organization)
    elif level is not None:
        rows = am.get_alerts_by_severity(level)
    elif state is not None:
        rows = am.get_alerts_by_status(state)
    else:
        rows = am.get_all_alerts()
    if level is not None:
        rows = [r for r in rows if r["severity"] == level]
    if state is not None:
        rows = [r for r in rows if r["status"] == state]
    return rows[:limit] if limit else rows


@guarded
def get_recent_alerts(limit: int = 10, organization=None) -> list:
    """Return the newest alerts, optionally for one organization."""
    return am.get_recent_alerts(require_int(limit, "limit", 1), organization)


@guarded
def acknowledge_alert(alert_id: int) -> dict:
    """OPEN -> ACKNOWLEDGED."""
    return am.acknowledge_alert(alert_id)


@guarded
def resolve_alert(alert_id: int) -> dict:
    """OPEN or ACKNOWLEDGED -> RESOLVED."""
    return am.resolve_alert(alert_id)


@guarded
def get_alert_counts(organization=None) -> dict:
    """Return {'total', 'open', 'unresolved', 'by_status', 'by_severity'} (zeros when there are no alerts)."""
    summary = am.get_alert_summary(organization)
    summary["unresolved"] = summary["by_status"]["OPEN"] + summary["by_status"]["ACKNOWLEDGED"]
    return summary