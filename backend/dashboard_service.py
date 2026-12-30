"""
FedShield - backend/dashboard_service.py

Summary data for the dashboard. Everything is read from the database, the file system listing or stored
results; nothing is computed from sample numbers. An empty project returns zeros, empty lists and
"available": False, never made-up values.

Functions (raise ServiceError subclasses; get_dashboard_summary() reports a failing SECTION inside that section
as {"available": False, "error": {...}} so one problem does not blank the whole page):
  get_dashboard_summary() -> dict
  get_organization_overview() / get_dataset_overview() / get_experiment_overview(recent_limit=5)
  get_latest_experiment_metrics(experiment_id=None) / get_latest_global_model_info()
  get_detection_overview() / get_alert_overview(recent_limit=5)
"""

import logging

from backend import alert_manager as am
from backend import alert_service, dataset_service, federated_service, model_service
from backend import experiment_store as es
from backend import organization_manager as om
from backend.service_common import NotFoundError, ServiceError, guarded, to_jsonable, utc_now_iso
from config import constants as C

logger = logging.getLogger(__name__)


@guarded
def get_organization_overview() -> dict:
    """Total, active and inactive organizations (does not create organizations)."""
    items = om.get_all_organizations()
    active = [o for o in items if o["is_active"]]
    return {"total": len(items), "active": len(active), "inactive": len(items) - len(active),
            "items": [{"id": o["id"], "code": o["organization_code"], "name": o["organization_name"],
                       "type": o["organization_type"], "is_active": o["is_active"]} for o in items]}


@guarded
def get_dataset_overview() -> dict:
    """Datasets found on disk plus the state of the prepared client datasets."""
    items = dataset_service.get_available_datasets()
    return {"available_count": sum(1 for d in items if d["exists"]),
            "items": [{"dataset_id": d["dataset_id"], "name": d["name"], "kind": d["kind"],
                       "is_synthetic": d["is_synthetic"], "exists": d["exists"],
                       "is_prepared_for_federated": d["is_prepared_for_federated"]} for d in items],
            "prepared": dataset_service.get_prepared_dataset_info()}


@guarded
def get_experiment_overview(recent_limit: int = 5) -> dict:
    """Experiment counts by status, the latest experiment and the most recent ones."""
    rows = es.list_experiment_records()
    counts = {status: sum(1 for r in rows if r["status"] == status)
              for status in ("created", C.RUN_STATUS_RUNNING, C.RUN_STATUS_COMPLETED, C.RUN_STATUS_FAILED)}
    summaries = federated_service.get_experiment_history(limit=max(int(recent_limit), 1))
    return {"total": len(rows), "completed": counts[C.RUN_STATUS_COMPLETED], "failed": counts[C.RUN_STATUS_FAILED],
            "running": counts[C.RUN_STATUS_RUNNING], "created": counts["created"],
            "latest": summaries[0] if summaries else None, "recent": summaries}


@guarded
def get_latest_experiment_metrics(experiment_id=None) -> dict:
    """Final metrics and the per-round series (for charts) of an experiment (default: latest completed)."""
    if experiment_id is None:
        row = next(iter(es.list_experiment_records(status=C.RUN_STATUS_COMPLETED, limit=1)), None)
    else:
        row = es.get_experiment_record(experiment_id)
    if row is None:
        return {"available": False, "reason": "No completed federated experiment yet."}
    summary = federated_service.get_experiment_history(limit=None)
    entry = next((s for s in summary if s["experiment_id"] == row["experiment_id"]), None)
    series = [{"round": r["round_number"], "accuracy": r["global_accuracy"], "loss": r["global_loss"],
               "precision": r["global_precision"], "recall": r["global_recall"], "f1": r["global_f1_score"],
               "aggregated": r["aggregated"]} for r in es.get_training_rounds(row["experiment_id"])]
    return to_jsonable({"available": row["status"] == C.RUN_STATUS_COMPLETED, "experiment_id": row["experiment_id"],
                        "status": row["status"], "final_metrics": entry["final_metrics"] if entry else None,
                        "rounds": series})


@guarded
def get_latest_global_model_info() -> dict:
    """Information about the newest completed experiment's global model and the promoted global model."""
    row = next(iter(es.list_experiment_records(status=C.RUN_STATUS_COMPLETED, limit=1)), None)
    result = {"available": False, "experiment_id": row["experiment_id"] if row else None, "model": None,
              "promoted_model_available": False}
    if row:
        try:
            result["model"] = model_service.get_model_info(f"global_mlp:{row['experiment_id']}")
            result["available"] = True
        except NotFoundError:
            result["reason"] = "The latest completed experiment's model file was not found on disk."
    else:
        result["reason"] = "No completed federated experiment yet."
    try:
        model_service.get_model_info("global_mlp")
        result["promoted_model_available"] = True
    except NotFoundError:
        pass
    return result


@guarded
def get_detection_overview() -> dict:
    """Total / benign / attack detections stored in the database."""
    return am.get_detection_summary()


@guarded
def get_alert_overview(recent_limit: int = 5) -> dict:
    """Open alert count, alerts grouped by severity and status, and the most recent alerts."""
    counts = alert_service.get_alert_counts()
    return {**counts, "recent": alert_service.get_recent_alerts(max(int(recent_limit), 1))}


def _section(name: str, function) -> dict:
    try:
        return function()
    except ServiceError as exc:
        logger.warning("Dashboard section '%s' failed: %s", name, exc.message)
        return {"available": False, "error": exc.to_dict()}


@guarded
def get_dashboard_summary() -> dict:
    """Return all dashboard data in one dictionary (see the module docstring)."""
    organizations = _section("organizations", get_organization_overview)
    datasets = _section("datasets", get_dataset_overview)
    experiments = _section("experiments", get_experiment_overview)
    detections = _section("detections", get_detection_overview)
    alerts = _section("alerts", get_alert_overview)
    return to_jsonable({
        "generated_at": utc_now_iso(),
        "is_empty": (organizations.get("total", 0) == 0 and experiments.get("total", 0) == 0
                     and detections.get("total", 0) == 0 and alerts.get("total", 0) == 0),
        "organizations": organizations, "datasets": datasets, "experiments": experiments,
        "latest_experiment_metrics": _section("latest_experiment_metrics", get_latest_experiment_metrics),
        "latest_global_model": _section("latest_global_model", get_latest_global_model_info),
        "detections": detections, "alerts": alerts,
        "notes": ["Detections are offline analyses of supplied records, not live monitoring.",
                  "Values come from stored results only; empty sections mean nothing has been run yet."],
    })