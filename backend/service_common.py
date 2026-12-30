"""
FedShield - backend/service_common.py

Shared by every service: one error model, input validation helpers and JSON-safe conversion.

ERROR MODEL (the frontend catches ServiceError and shows error.message)
  InvalidInputError   the caller gave a bad value (wrong type, out of range, duplicate name, ...)
  NotFoundError       an organization / dataset / model / experiment / alert does not exist
  UnavailableError    something needed is missing or unusable (file, trained model, Flower, ...)
  BusyError           another federated training run is already in progress
  DatabaseServiceError  the SQLite database could not be used
  OperationFailedError  anything unexpected (details are logged, not shown)

Messages never contain the project folder or the user's home folder (replaced by <project>/<home>).
"""

import functools
import logging
import math
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from config.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)


def _build_redactions() -> list:
    pairs = [(str(PROJECT_ROOT), "<project>"), (PROJECT_ROOT.as_posix(), "<project>")]
    try:
        pairs += [(str(Path.home()), "<home>"), (Path.home().as_posix(), "<home>")]
    except RuntimeError:
        pass
    return sorted((p for p in pairs if len(p[0]) > 3), key=lambda p: len(p[0]), reverse=True)


_REDACTIONS = _build_redactions()


def public_message(text: Any) -> str:
    """Return text with local folder paths replaced, safe to show to a user."""
    message = str(text)
    for raw, label in _REDACTIONS:
        message = message.replace(raw, label)
    return message


def relative_path(path: Any) -> Optional[str]:
    """Return a path relative to the project root (forward slashes); outside it, only the file name."""
    if path is None:
        return None
    value = Path(path)
    try:
        return value.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return value.name if value.is_absolute() else value.as_posix()


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601 text."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class ServiceError(Exception):
    """Base class of every error raised by the service layer."""

    code = "service_error"

    def __init__(self, message: str, *, details: Optional[dict] = None) -> None:
        self.message = public_message(message)
        self.details = details or {}
        super().__init__(self.message)

    def to_dict(self) -> dict:
        """JSON-friendly form: {'error': code, 'message': text, 'details': {...}}."""
        return {"error": self.code, "message": self.message, "details": self.details}


class InvalidInputError(ServiceError):
    code = "invalid_input"


class NotFoundError(ServiceError):
    code = "not_found"


class UnavailableError(ServiceError):
    code = "unavailable"


class BusyError(ServiceError):
    code = "busy"


class DatabaseServiceError(ServiceError):
    code = "database_error"


class OperationFailedError(ServiceError):
    code = "operation_failed"


# Exceptions of earlier phases, matched by CLASS NAME along the inheritance chain
# (so this module does not import the heavy ML/FL modules).
_NAME_MAP = {
    "OrganizationNotFoundError": NotFoundError, "AlertNotFoundError": NotFoundError,
    "DetectionNotFoundError": NotFoundError, "ExperimentNotFoundError": NotFoundError,
    "OrganizationError": InvalidInputError, "AlertError": InvalidInputError, "DetectionError": InvalidInputError,
    "ExperimentStoreError": InvalidInputError, "DatasetValidationError": InvalidInputError,
    "PredictionInputError": InvalidInputError, "RandomForestError": InvalidInputError,
    "MLPTrainingError": InvalidInputError, "EvaluationError": InvalidInputError,
    "MLPUtilsError": UnavailableError, "GlobalEvaluationError": UnavailableError,
    "FileNotFoundError": UnavailableError,
    "FederatedModelError": OperationFailedError, "ExperimentError": OperationFailedError,
    "DatabaseError": DatabaseServiceError,
}


def translate_exception(exc: BaseException) -> ServiceError:
    """Convert any exception into the matching ServiceError (ServiceErrors are returned unchanged)."""
    if isinstance(exc, ServiceError):
        return exc
    for cls in type(exc).__mro__:
        target = _NAME_MAP.get(cls.__name__)
        if target is not None:
            return target(str(exc))
    if isinstance(exc, ImportError):
        return UnavailableError("A required library could not be imported. Run: pip install -r requirements.txt")
    if isinstance(exc, (ValueError, TypeError)):
        return InvalidInputError(str(exc))
    if isinstance(exc, OSError):
        return OperationFailedError(f"A file operation failed ({type(exc).__name__}).")
    return OperationFailedError(f"Unexpected error ({type(exc).__name__}). The details were written to the log.")


def guarded(func: Callable) -> Callable:
    """Decorator: any exception leaves the function as a ServiceError (never silently swallowed)."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ServiceError:
            raise
        except Exception as exc:  # noqa: BLE001 - translated, chained and (if unexpected) logged
            translated = translate_exception(exc)
            if type(translated) is OperationFailedError:
                logger.exception("Unexpected error in %s", func.__name__)
            raise translated from exc

    return wrapper


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def require_int(value: Any, name: str, minimum: int = 1, maximum: Optional[int] = None) -> int:
    """Return value as int or raise InvalidInputError."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise InvalidInputError(f"'{name}' must be a whole number (got {value!r}).")
    number = int(value)
    if number < minimum or (maximum is not None and number > maximum):
        upper = "no upper limit" if maximum is None else str(maximum)
        raise InvalidInputError(f"'{name}' must be at least {minimum} (upper limit: {upper}); got {number}.")
    return number


def require_number(value: Any, name: str, *, low: Optional[float] = None, high: Optional[float] = None,
                   low_open: bool = False, high_open: bool = False) -> float:
    """Return value as float inside the given range or raise InvalidInputError."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise InvalidInputError(f"'{name}' must be a finite number (got {value!r}).")
    number = float(value)
    if low is not None and (number <= low if low_open else number < low):
        raise InvalidInputError(f"'{name}' is too small (got {value!r}).")
    if high is not None and (number >= high if high_open else number > high):
        raise InvalidInputError(f"'{name}' is too large (got {value!r}).")
    return number


def require_choice(value: Any, name: str, choices: tuple) -> Any:
    """Return value if it is one of choices, otherwise raise InvalidInputError."""
    if value not in choices:
        raise InvalidInputError(f"'{name}' must be one of {list(choices)} (got {value!r}).")
    return value


# ---------------------------------------------------------------------------
# JSON-safe conversion
# ---------------------------------------------------------------------------
def to_jsonable(value: Any) -> Any:
    """Convert numpy values, Paths (to project-relative text), DataFrames and NaN into plain JSON types."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, Path):
        return relative_path(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if hasattr(value, "to_dict") and hasattr(value, "columns"):      # pandas DataFrame
        return to_jsonable(value.to_dict("records"))
    if type(value).__name__ == "NAType":
        return None
    return value