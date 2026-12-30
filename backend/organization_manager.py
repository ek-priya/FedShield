"""
FedShield - backend/organization_manager.py

Database operations for the participating organizations. All SQL for the `organizations` table
lives here; other modules call these functions.

Organization CODE  : stable key, lower case, e.g. "college_a" (same as the Phase 1 client IDs).
Organization NAME  : display name, e.g. "College A". Codes and names are unique, ignoring case.
Functions that take `identifier` accept an integer ID or a code string.
"""

import re
from numbers import Integral
from typing import Optional

from backend.database import (
    ORGANIZATION_TYPES,
    DatabaseIntegrityError,
    execute_query,
    fetch_all,
    fetch_one,
    transaction,
    utc_now,
)
from config.settings import get_default_organizations

_CODE_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
_UNSET = object()      # lets update_organization(description=None) mean "clear the description"


class OrganizationError(ValueError):
    """Raised for invalid organization data or a duplicate code/name."""


class OrganizationNotFoundError(OrganizationError):
    """Raised when an organization does not exist."""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _clean_code(code) -> str:
    if not isinstance(code, str):
        raise OrganizationError("The organization code must be text.")
    text = code.strip().lower()
    if not _CODE_PATTERN.match(text):
        raise OrganizationError(
            f"Invalid organization code {code!r}: use 2-32 lower-case letters, digits, '_' or '-' "
            "(for example 'college_a')."
        )
    return text


def _clean_name(name) -> str:
    if not isinstance(name, str):
        raise OrganizationError("The organization name must be text.")
    text = " ".join(name.split())
    if not 1 <= len(text) <= 100:
        raise OrganizationError("The organization name must have 1 to 100 characters.")
    return text


def _clean_type(org_type) -> str:
    text = org_type.strip().lower() if isinstance(org_type, str) else ""
    if text not in ORGANIZATION_TYPES:
        raise OrganizationError(f"Invalid organization type {org_type!r}. Allowed: {list(ORGANIZATION_TYPES)}")
    return text


def _clean_description(description) -> Optional[str]:
    if description is None:
        return None
    if not isinstance(description, str):
        raise OrganizationError("The description must be text or None.")
    text = description.strip()
    if len(text) > 500:
        raise OrganizationError("The description may have at most 500 characters.")
    return text or None


def _to_dict(row: Optional[dict]) -> Optional[dict]:
    if row is None:
        return None
    result = dict(row)
    result["is_active"] = bool(result["is_active"])
    return result


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
def get_organization(identifier, *, db_path=None, conn=None) -> Optional[dict]:
    """Return one organization by integer ID or code, or None if it does not exist."""
    if isinstance(identifier, bool):
        return None
    if isinstance(identifier, Integral):
        if identifier < 1:
            return None
        clause, value = "id = ?", int(identifier)
    elif isinstance(identifier, str) and identifier.strip():
        clause, value = "organization_code = ?", identifier.strip().lower()
    else:
        return None
    row = fetch_one(f"SELECT * FROM organizations WHERE {clause}", (value,), conn=conn, db_path=db_path)
    return _to_dict(row)


def get_organization_by_id(organization_id: int, *, db_path=None, conn=None) -> Optional[dict]:
    """Return the organization with this integer ID, or None."""
    if isinstance(organization_id, bool) or not isinstance(organization_id, Integral):
        raise OrganizationError("organization_id must be an integer.")
    return get_organization(int(organization_id), db_path=db_path, conn=conn)


def get_organization_by_code(code: str, *, db_path=None, conn=None) -> Optional[dict]:
    """Return the organization with this code (case-insensitive), or None."""
    if not isinstance(code, str):
        raise OrganizationError("The organization code must be text.")
    return get_organization(code, db_path=db_path, conn=conn)


def require_organization(identifier, *, db_path=None, conn=None) -> dict:
    """Like get_organization() but raises OrganizationNotFoundError when missing."""
    organization = get_organization(identifier, db_path=db_path, conn=conn)
    if organization is None:
        raise OrganizationNotFoundError(f"Organization {identifier!r} does not exist.")
    return organization


def get_all_organizations(active_only: bool = False, *, db_path=None, conn=None) -> list:
    """Return all organizations ordered by ID (optionally only the active ones)."""
    sql = "SELECT * FROM organizations"
    if active_only:
        sql += " WHERE is_active = 1"
    return [_to_dict(r) for r in fetch_all(sql + " ORDER BY id", conn=conn, db_path=db_path)]


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------
def _insert_organization(conn, code: str, name: str, org_type: str, description, is_active: bool) -> dict:
    """Insert inside an open transaction after checking for duplicates."""
    if fetch_one("SELECT id FROM organizations WHERE organization_code = ?", (code,), conn=conn):
        raise OrganizationError(f"An organization with code '{code}' already exists.")
    if fetch_one("SELECT id FROM organizations WHERE organization_name = ?", (name,), conn=conn):
        raise OrganizationError(f"An organization named '{name}' already exists.")
    result = execute_query(
        "INSERT INTO organizations (organization_code, organization_name, organization_type, "
        "description, created_at, is_active) VALUES (?, ?, ?, ?, ?, ?)",
        (code, name, org_type, description, utc_now(), 1 if is_active else 0),
        conn=conn,
    )
    return require_organization(result.lastrowid, conn=conn)


def add_organization(code: str, name: str, org_type: str, description: Optional[str] = None,
                     is_active: bool = True, *, db_path=None) -> dict:
    """Add an organization and return it. Duplicate codes or names raise OrganizationError."""
    clean = (_clean_code(code), _clean_name(name), _clean_type(org_type), _clean_description(description))
    if not isinstance(is_active, bool):
        raise OrganizationError("is_active must be True or False.")
    try:
        with transaction(db_path) as conn:
            return _insert_organization(conn, *clean, is_active)
    except DatabaseIntegrityError as exc:      # only reachable if two writers race
        raise OrganizationError(f"The organization could not be added (duplicate code or name?): {exc}") from exc


def initialize_default_organizations(*, db_path=None) -> dict:
    """Add College A, College B and Organization C (from settings) if they are missing.

    Safe to call repeatedly: existing organizations (matched by code) are left untouched.
    Returns {"created": [codes], "existing": [codes], "organizations": [all organizations]}.
    """
    created, existing = [], []
    with transaction(db_path) as conn:
        for item in get_default_organizations():
            code = _clean_code(item["client_id"])
            if get_organization(code, conn=conn) is not None:
                existing.append(code)
                continue
            _insert_organization(conn, code, _clean_name(item["name"]), _clean_type(item["org_type"]),
                                 _clean_description(item.get("description")), True)
            created.append(code)
        organizations = get_all_organizations(conn=conn)
    return {"created": created, "existing": existing, "organizations": organizations}


# ---------------------------------------------------------------------------
# Updates
# ---------------------------------------------------------------------------
def update_organization(identifier, *, name: Optional[str] = None, org_type: Optional[str] = None,
                        description=_UNSET, db_path=None) -> dict:
    """Update name, type and/or description (pass description=None to clear it). The code is fixed."""
    changes = {}
    if name is not None:
        changes["organization_name"] = _clean_name(name)
    if org_type is not None:
        changes["organization_type"] = _clean_type(org_type)
    if description is not _UNSET:
        changes["description"] = _clean_description(description)
    if not changes:
        raise OrganizationError("Nothing to update: give a name, org_type or description.")
    try:
        with transaction(db_path) as conn:
            current = require_organization(identifier, conn=conn)
            if "organization_name" in changes and fetch_one(
                "SELECT id FROM organizations WHERE organization_name = ? AND id <> ?",
                (changes["organization_name"], current["id"]), conn=conn,
            ):
                raise OrganizationError(f"An organization named '{changes['organization_name']}' already exists.")
            assignments = ", ".join(f"{column} = ?" for column in changes)   # column names are fixed above
            execute_query(f"UPDATE organizations SET {assignments} WHERE id = ?",
                          (*changes.values(), current["id"]), conn=conn)
            return require_organization(current["id"], conn=conn)
    except DatabaseIntegrityError as exc:
        raise OrganizationError(f"The organization could not be updated: {exc}") from exc


def set_organization_active(identifier, active: bool, *, db_path=None) -> dict:
    """Activate (True) or deactivate (False) an organization and return it."""
    if not isinstance(active, bool):
        raise OrganizationError("active must be True or False.")
    with transaction(db_path) as conn:
        current = require_organization(identifier, conn=conn)
        execute_query("UPDATE organizations SET is_active = ? WHERE id = ?",
                      (1 if active else 0, current["id"]), conn=conn)
        return require_organization(current["id"], conn=conn)


def activate_organization(identifier, *, db_path=None) -> dict:
    """Mark an organization active."""
    return set_organization_active(identifier, True, db_path=db_path)


def deactivate_organization(identifier, *, db_path=None) -> dict:
    """Mark an organization inactive (its history is kept; nothing is deleted)."""
    return set_organization_active(identifier, False, db_path=db_path)