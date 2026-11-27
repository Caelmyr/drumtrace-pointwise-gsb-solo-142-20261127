from __future__ import annotations

from typing import Any


class ArchiveError(ValueError):
    """A problem the operator can resolve without changing the service."""

    def __init__(self, message: str, *, code: str = "invalid_input", status: int = 400,
                 details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.details = details or {}

    def payload(self) -> dict[str, Any]:
        return {"error": str(self), "code": self.code, "details": self.details}


class Missing(ArchiveError):
    def __init__(self, label: str, identifier: str):
        super().__init__(f"找不到{label} {identifier}", code="not_found", status=404,
                         details={"record": identifier})


class Conflict(ArchiveError):
    def __init__(self, message: str, **details: Any):
        super().__init__(message, code="conflict", status=409, details=details)


def require(condition: bool, message: str, *, code: str = "invalid_input", **details: Any):
    if not condition:
        raise ArchiveError(message, code=code, details=details)
