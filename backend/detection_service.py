"""
FedShield - backend/detection_service.py

Threat detection service (NEW in Phase 8; it did not exist before).

WHAT IT DOES: offline analysis of traffic RECORDS you supply (a dict, a list of dicts, a DataFrame or an uploaded CSV).
It is NOT live packet monitoring and does not predict future attacks.

Flow: validate -> load model (model_service) -> check required features/values (Phase 3 prepare_prediction_input)
      -> predict (Random Forest on raw features; MLP after the matching preprocessor) -> count
      -> save detections (label + confidence only) -> create alerts for ATTACK detections (alert_service).

PRIVACY / SIZE LIMITS
  * Rows are never stored. A detection row holds organization, label, confidence, model type, experiment id.
  * At most max_saved_detections (default 500) detections are stored per run: attacks first (highest confidence
    first), then benign. The result reports the true counts and whether storage was truncated.
  * At most max_alerts (default 10) alerts per run, highest confidence first; the rest are counted as suppressed.
  * The result shows row NUMBERS, labels and confidence; never feature values.

Functions (raise ServiceError subclasses):
  run_threat_detection(organization, model_id, data, *, experiment_id=None, threshold=0.5, skip_invalid=True,
                       save=True, create_alerts=None, alert_thresholds=None, alert_min_confidence=0.5,
                       max_saved_detections=500, max_alerts=10, preview_rows=50) -> dict
  detect_single_record(organization, model_id, record, **options) -> dict
  load_uploaded_traffic(file) -> DataFrame            (CSV path or an uploaded file object)
  get_recent_detections(limit=20, organization=None) -> list[dict]
  get_detection_summary(organization=None) -> {"total","benign","attack","attack_percent"}
threshold applies to MLP models only. create_alerts defaults to the value of save.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from backend import alert_manager as am
from backend import alert_service, model_service, organization_service
from backend import experiment_store as es
from backend import organization_manager as om
from backend.dataset_manager import read_csv_file
from backend.preprocessing import clean_column_names, transform_dataset
from backend.service_common import (InvalidInputError, NotFoundError, guarded, require_int, require_number,
                                    to_jsonable, utc_now_iso)
from machine_learning.predict import (LABEL_INVALID, STATUS_ATTACK, STATUS_BENIGN, STATUS_INVALID,
                                      prepare_prediction_input)
from machine_learning.random_forest import CLASS_NAMES, predict_random_forest

MAX_DETECTION_ROWS = 200_000
MAX_SAVE_LIMIT = 5_000
DEFAULT_MAX_SAVED_DETECTIONS = 500
DEFAULT_MAX_ALERTS = 10
DEFAULT_PREVIEW_ROWS = 50
NOTICE = ("Offline analysis of the supplied records. FedShield does not capture live traffic and does not predict "
          "future attacks.")


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------
def _to_frame(data) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        frame = data
    elif isinstance(data, dict):
        frame = pd.DataFrame([data])
    elif isinstance(data, (list, tuple)) and data and all(isinstance(r, dict) for r in data):
        frame = pd.DataFrame(list(data))
    else:
        raise InvalidInputError("Traffic data must be a DataFrame, a dict (one record) or a non-empty list of dicts.")
    if frame.empty:
        raise InvalidInputError("The traffic data is empty.")
    if len(frame) > MAX_DETECTION_ROWS:
        raise InvalidInputError(f"At most {MAX_DETECTION_ROWS:,} records can be analysed at once "
                                f"(got {len(frame):,}). Split the file.")
    return clean_column_names(frame)


@guarded
def load_uploaded_traffic(file) -> pd.DataFrame:
    """Read an uploaded CSV (file path or file-like object) into a DataFrame with cleaned column names."""
    limit = MAX_DETECTION_ROWS + 1
    try:
        if isinstance(file, (str, Path)):
            frame = read_csv_file(file, nrows=limit)
        else:
            try:
                frame = pd.read_csv(file, encoding="utf-8-sig", low_memory=False, nrows=limit)
            except UnicodeDecodeError:
                file.seek(0)
                frame = pd.read_csv(file, encoding="latin-1", low_memory=False, nrows=limit)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise InvalidInputError(f"The CSV could not be read: {exc}") from exc
    if frame.empty:
        raise InvalidInputError("The CSV file contains no records.")
    if len(frame) > MAX_DETECTION_ROWS:
        raise InvalidInputError(f"The file has more than {MAX_DETECTION_ROWS:,} records. Split it into smaller files.")
    return clean_column_names(frame)


def _classify(loaded, frame: pd.DataFrame, skip_invalid: bool, threshold: float) -> tuple:
    """Return (prepared_input_dict, codes, attack_probability, confidence), arrays have one entry per input row."""
    prepared = prepare_prediction_input(frame, loaded.feature_names, skip_invalid=skip_invalid)
    positions = prepared["valid_positions"]
    if len(positions) == 0:
        raise InvalidInputError(f"None of the {prepared['num_rows']} record(s) could be classified: they contain "
                                "missing, non-numeric or infinite values in the required features.")
    X = prepared["X"]                              # valid rows only, columns in training order
    if loaded.kind == model_service.KIND_RF:
        codes_valid, probability_valid = predict_random_forest(loaded.model, X)
    else:
        from machine_learning.mlp_model import predict_probabilities     # imports PyTorch only when needed
        scaled, _ = transform_dataset(X, loaded.preprocessor)           # fitted preprocessor, nothing re-fitted
        probability_valid = predict_probabilities(loaded.model, scaled)
        codes_valid = (probability_valid >= threshold).astype(np.int64)

    n = prepared["num_rows"]
    codes = np.full(n, -1, dtype=np.int64)
    probability = np.full(n, np.nan)
    codes[positions], probability[positions] = codes_valid, probability_valid
    confidence = np.full(n, np.nan)
    ok = codes >= 0
    confidence[ok] = np.clip(np.where(codes[ok] == 1, probability[ok], 1.0 - probability[ok]), 0.0, 1.0)
    return prepared, codes, probability, confidence


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------
@guarded
def run_threat_detection(
    organization, model_id: str, data, *, experiment_id: Optional[str] = None, threshold: float = 0.5,
    skip_invalid: bool = True, save: bool = True, create_alerts: Optional[bool] = None,
    alert_thresholds: Optional[dict] = None, alert_min_confidence: float = alert_service.DEFAULT_MIN_ALERT_CONFIDENCE,
    max_saved_detections: int = DEFAULT_MAX_SAVED_DETECTIONS, max_alerts: int = DEFAULT_MAX_ALERTS,
    preview_rows: int = DEFAULT_PREVIEW_ROWS,
) -> dict:
    """Classify records for one organization and (optionally) store detections and alerts. See module docstring."""
    create_alerts = save if create_alerts is None else bool(create_alerts)
    if create_alerts and not save:
        raise InvalidInputError("Alerts can only be created when save=True (alerts link to stored detections).")
    thr = require_number(threshold, "threshold", low=0.0, high=1.0, low_open=True, high_open=True)
    max_saved = require_int(max_saved_detections, "max_saved_detections", 1, MAX_SAVE_LIMIT)
    max_alert_count = require_int(max_alerts, "max_alerts", 0, 1000)
    preview_count = require_int(preview_rows, "preview_rows", 0, 1000)
    min_confidence = require_number(alert_min_confidence, "alert_min_confidence", low=0.0, high=1.0)
    alert_service.resolve_thresholds(alert_thresholds)                  # validate early

    organization_service.ensure_default_organizations()
    org = om.require_organization(organization)
    if not org["is_active"]:
        raise InvalidInputError(f"Organization '{org['organization_name']}' is inactive. Activate it first.")
    if experiment_id is not None and es.get_experiment_record(experiment_id) is None:
        raise NotFoundError(f"Experiment '{experiment_id}' does not exist in the database.")

    loaded = model_service.load_model(model_id)
    if experiment_id is None and loaded.experiment_id and es.get_experiment_record(loaded.experiment_id):
        experiment_id = loaded.experiment_id                            # global_mlp:<experiment_id>

    frame = _to_frame(data)
    prepared, codes, _, confidence = _classify(loaded, frame, skip_invalid, thr)
    n = len(codes)
    attack_total, benign_total = int((codes == 1).sum()), int((codes == 0).sum())

    attack_positions = np.flatnonzero(codes == 1)
    attack_positions = attack_positions[np.argsort(-confidence[attack_positions], kind="stable")]
    eligible = [int(i) for i in attack_positions if confidence[i] >= min_confidence]

    detection_ids, truncated, created_alerts = {}, False, []
    if save:
        selected = np.concatenate([attack_positions, np.flatnonzero(codes == 0)])[:max_saved]
        truncated = (attack_total + benign_total) > len(selected)
        ids = am.create_detections_bulk(
            org["id"], [(int(codes[i]), float(confidence[i])) for i in selected],
            experiment_id=experiment_id, model_type=loaded.model_type)
        detection_ids = {int(i): d for i, d in zip(selected, ids)}
    if create_alerts:
        for position in [p for p in eligible if p in detection_ids][:max_alert_count]:
            created_alerts.append(alert_service.create_alert_for_detection(
                detection_ids[position], alert_thresholds, min_confidence))

    preview = []
    for i in range(min(n, preview_count)):
        if codes[i] < 0:
            label, status, code, percent = LABEL_INVALID, STATUS_INVALID, None, None
        else:
            label, code = CLASS_NAMES[int(codes[i])], int(codes[i])
            status, percent = (STATUS_ATTACK if code == 1 else STATUS_BENIGN), round(float(confidence[i]) * 100, 2)
        preview.append({"row": i + 1, "prediction": label, "prediction_code": code, "confidence_percent": percent,
                        "status": status, "detection_id": detection_ids.get(i)})

    classified = attack_total + benign_total
    return to_jsonable({
        "success": True, "analysis_type": "offline_record_analysis", "notice": NOTICE, "detected_at": utc_now_iso(),
        "organization": {"id": org["id"], "code": org["organization_code"], "name": org["organization_name"]},
        "model": {"model_id": loaded.model_id, "model_type": loaded.model_type, "role": model_service._ROLES[loaded.kind]},
        "experiment_id": experiment_id,
        "threshold": thr if loaded.kind != model_service.KIND_RF else None,
        "counts": {"total_records": n, "classified_records": classified, "invalid_records": prepared["num_invalid"],
                   "benign": benign_total, "attack": attack_total,
                   "attack_percent": round(100.0 * attack_total / classified, 2) if classified else 0.0},
        "invalid_rows": prepared["invalid_rows"], "ignored_columns": prepared["ignored_columns"],
        "storage": {"saved": bool(save), "saved_detections": len(detection_ids), "truncated": truncated,
                    "max_saved_detections": max_saved},
        "alerts": {"enabled": create_alerts, "created": created_alerts, "eligible_attack_detections": len(eligible),
                   "suppressed": max(len(eligible) - len(created_alerts), 0) if create_alerts else 0,
                   "max_alerts": max_alert_count, "severity_basis": "attack confidence (see alert_service.get_severity_rules)"},
        "predictions_preview": preview, "preview_truncated": n > preview_count,
    })


@guarded
def detect_single_record(organization, model_id: str, record, **options) -> dict:
    """Classify ONE record. Returns the prediction, confidence, detection id and the alert (if one was raised).

    options are the keyword options of run_threat_detection (skip_invalid is forced to False so that an invalid
    record raises InvalidInputError instead of being silently skipped).
    """
    frame = _to_frame(record)
    if len(frame) != 1:
        raise InvalidInputError(f"detect_single_record() classifies exactly one record (got {len(frame)}).")
    options["skip_invalid"], options["preview_rows"] = False, 1
    run = run_threat_detection(organization, model_id, frame, **options)
    row = run["predictions_preview"][0]
    alert = run["alerts"]["created"][0] if run["alerts"]["created"] else None
    return {"prediction": row["prediction"], "prediction_code": row["prediction_code"],
            "confidence_percent": row["confidence_percent"], "status": row["status"],
            "detection_id": row["detection_id"], "alert": alert, "organization": run["organization"],
            "model": run["model"], "experiment_id": run["experiment_id"], "notice": NOTICE}


@guarded
def get_recent_detections(limit: int = 20, organization=None) -> list:
    """Return the newest stored detections (labels and confidence only)."""
    return am.get_recent_detections(require_int(limit, "limit", 1), organization)


@guarded
def get_detection_summary(organization=None) -> dict:
    """Return {'total', 'benign', 'attack', 'attack_percent'} of stored detections."""
    return am.get_detection_summary(organization)