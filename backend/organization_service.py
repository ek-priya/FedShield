"""
FedShield - backend/organization_service.py

Organization service: wraps backend.organization_manager (all SQL stays there) and adds statistics.

Functions (all raise ServiceError subclasses):
  ensure_default_organizations() -> {"created": [codes], "existing": [codes]}
  get_organizations(active_only=False, include_statistics=False) -> list[dict]      (seeds the 3 defaults if missing)
  get_organization(identifier) -> dict                      identifier = integer id or code ("college_a")
  add_organization(code, name, org_type, description=None) -> dict     org_type: "college" | "organization"
  update_organization(identifier, *, name=None, org_type=None, description=KEEP) -> dict
  activate_organization(identifier) / deactivate_organization(identifier) -> dict
  get_organization_statistics(identifier) -> dict
Organization dict keys: id, organization_code, organization_name, organization_type, description, created_at, is_active.
"""

from typing import Optional

from backend import alert_manager as am
from backend import dataset_service
from backend import organization_manager as om
from backend.service_common import guarded
from config import constants as C
from config.settings import get_default_organizations

KEEP = object()    # "leave the description unchanged" (None means "clear it")


@guarded
def ensure_default_organizations() -> dict:
    """Create College A, College B and Organization C if missing. Never creates duplicates."""
    wanted = [o["client_id"] for o in get_default_organizations()]
    existing = {o["organization_code"] for o in om.get_all_organizations()}
    if set(wanted) <= existing:
        return {"created": [], "existing": wanted}
    result = om.initialize_default_organizations()
    return {"created": result["created"], "existing": result["existing"]}


def _statistics_for(organization: dict) -> dict:
    code = organization["organization_code"]
    is_participant = code in C.CLIENT_IDS
    return {
        "is_federated_participant": is_participant,
        "detections": am.get_detection_summary(organization["id"]),
        "alerts": am.get_alert_summary(organization["id"]),
        "local_dataset": (dataset_service.get_organization_dataset(code) if is_participant
                          else {"available": False, "reason": "This organization is not a federated client."}),
    }


@guarded
def get_organizations(active_only: bool = False, include_statistics: bool = False) -> list:
    """Return all organizations (the three defaults are created on first use)."""
    ensure_default_organizations()
    items = om.get_all_organizations(active_only=active_only)
    if include_statistics:
        items = [dict(item, statistics=_statistics_for(item)) for item in items]
    return items


@guarded
def get_organization(identifier) -> dict:
    """Return one organization by id or code (NotFoundError if it does not exist)."""
    return om.require_organization(identifier)


@guarded
def add_organization(code: str, name: str, org_type: str, description: Optional[str] = None) -> dict:
    """Add an organization (InvalidInputError for duplicates or invalid values)."""
    return om.add_organization(code, name, org_type, description)


@guarded
def update_organization(identifier, *, name: Optional[str] = None, org_type: Optional[str] = None,
                        description=KEEP) -> dict:
    """Update name, type and/or description. The code never changes."""
    changes = {"name": name, "org_type": org_type}
    if description is not KEEP:
        changes["description"] = description
    return om.update_organization(identifier, **changes)


@guarded
def activate_organization(identifier) -> dict:
    """Mark an organization active."""
    return om.activate_organization(identifier)


@guarded
def deactivate_organization(identifier) -> dict:
    """Mark an organization inactive (history is kept; inactive organizations cannot run detections)."""
    return om.deactivate_organization(identifier)


@guarded
def get_organization_statistics(identifier) -> dict:
    """Return {'organization', 'is_federated_participant', 'detections', 'alerts', 'local_dataset'} (counts only)."""
    organization = om.require_organization(identifier)
    return {"organization": organization, **_statistics_for(organization)}