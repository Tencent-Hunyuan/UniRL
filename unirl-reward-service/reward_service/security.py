"""Security helpers for authentication and filesystem path validation."""

from __future__ import annotations

import hmac
import ipaddress
import os
import secrets
from pathlib import Path
from typing import Iterable

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

API_TOKEN_ENV_VAR = "UNIRL_REWARD_API_TOKEN"
ALLOWED_VIDEO_DIRS_ENV_VAR = "UNIRL_REWARD_ALLOWED_VIDEO_DIRS"

_BEARER_SCHEME = HTTPBearer(auto_error=False)


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` addresses the local loopback interface only."""
    normalized = host.strip().lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def resolve_api_token(explicit_token: str | None = None) -> tuple[str, bool]:
    """Resolve the active Bearer API token and whether it was caller-supplied.

    Resolution order: explicit token argument/config, ``UNIRL_REWARD_API_TOKEN``
    environment variable, then an ephemeral ``secrets.token_urlsafe(32)`` token
    so servers never start unprotected.
    """
    for candidate in (explicit_token, os.environ.get(API_TOKEN_ENV_VAR)):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip(), True
    return secrets.token_urlsafe(32), False


def make_auth_dependency(expected_token: str):
    """Create a FastAPI dependency requiring ``Authorization: Bearer <token>``."""

    async def _require_bearer_token(
        credentials: HTTPAuthorizationCredentials | None = Depends(_BEARER_SCHEME),
    ) -> None:
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not hmac.compare_digest(credentials.credentials, expected_token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return _require_bearer_token


def resolve_allowed_video_dirs(configured_dirs: Iterable[str | Path] | None = None) -> tuple[Path, ...]:
    """Normalize configured and environment video root directories."""
    raw_entries: list[str] = []
    if configured_dirs:
        raw_entries.extend(str(entry) for entry in configured_dirs)
    env_dirs = os.environ.get(ALLOWED_VIDEO_DIRS_ENV_VAR, "")
    if env_dirs:
        raw_entries.extend(entry for entry in env_dirs.split(os.pathsep) if entry.strip())

    resolved: list[Path] = []
    seen: set[Path] = set()
    for entry in raw_entries:
        stripped = entry.strip()
        if not stripped:
            continue
        candidate = Path(stripped).resolve(strict=False)
        if candidate not in seen:
            seen.add(candidate)
            resolved.append(candidate)
    return tuple(resolved)


def validate_video_path(raw_path: str, allowed_dirs: tuple[Path, ...]) -> Path:
    """Validate ``raw_path`` against ``allowed_dirs`` without leaking filesystem state.

    Raises a uniform 400 HTTPException for disallowed, relative, escaping,
    missing, or non-regular paths so callers cannot probe server files.
    """
    if not allowed_dirs or not isinstance(raw_path, str) or "\x00" in raw_path or not raw_path:
        raise HTTPException(status_code=400, detail="invalid video_path")

    candidate = Path(raw_path)
    if not candidate.is_absolute():
        raise HTTPException(status_code=400, detail="invalid video_path")

    try:
        resolved = candidate.resolve(strict=True)
        is_regular = resolved.is_file()
    except OSError:
        raise HTTPException(status_code=400, detail="invalid video_path") from None

    if not is_regular or not any(resolved.is_relative_to(root) for root in allowed_dirs):
        raise HTTPException(status_code=400, detail="invalid video_path")

    return resolved
