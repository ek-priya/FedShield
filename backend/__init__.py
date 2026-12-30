"""
Backend package: database, data handling, preprocessing and the SERVICE LAYER used by the frontend.

The frontend should use the flat names below (or import the service modules). They are loaded lazily, so
`import backend` stays fast and `python -m backend.database` keeps working.

    from backend import get_dashboard_summary, run_threat_detection
    from backend import alert_service            # also fine
    from backend import ServiceError             # the one error type the UI catches
"""

import importlib

SERVICE_API_VERSION = "1.0"

_EXPORTS = {
    "service_common": ["ServiceError", "InvalidInputError", "NotFoundError", "UnavailableError", "BusyError",
                       "DatabaseServiceError", "OperationFailedError"],
    "organization_service": ["ensure_default_organizations", "get_organizations", "get_organization",
                             "add_organization", "update_organization", "activate_organization",
                             "deactivate_organization", "get_organization_statistics"],
    "dataset_service": ["get_available_datasets", "get_dataset_metadata", "validate_dataset",
                        "get_organization_dataset", "get_prepared_dataset_info", "get_common_feature_info",
                        "prepare_client_datasets"],
    "model_service": ["get_available_models", "get_model_info", "get_model_metrics", "load_model",
                      "load_random_forest", "load_global_mlp", "train_random_forest_baseline", "evaluate_model",
                      "clear_model_cache"],
    "federated_service": ["start_federated_training", "get_experiment_history", "get_experiment_details",
                          "get_experiment_status", "get_experiment_rounds", "get_experiment_final_evaluation",
                          "get_global_model_path", "get_latest_experiment", "get_federated_readiness",
                          "import_existing_experiments", "is_training_running"],
    "detection_service": ["run_threat_detection", "detect_single_record", "load_uploaded_traffic",
                          "get_recent_detections", "get_detection_summary"],
    "alert_service": ["get_alerts", "get_alert", "get_recent_alerts", "acknowledge_alert", "resolve_alert",
                      "get_alert_counts", "create_alert_for_detection", "determine_severity", "get_severity_rules"],
    "dashboard_service": ["get_dashboard_summary", "get_organization_overview", "get_dataset_overview",
                          "get_experiment_overview", "get_latest_experiment_metrics", "get_latest_global_model_info",
                          "get_detection_overview", "get_alert_overview"],
}
_LOOKUP = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = sorted(_LOOKUP) + ["SERVICE_API_VERSION"]


def __getattr__(name: str):
    module = _LOOKUP.get(name)
    if module is None:
        raise AttributeError(f"module 'backend' has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)


def __dir__():
    return sorted(set(globals()) | set(__all__))