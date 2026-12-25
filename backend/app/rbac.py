"""Signed demo-role verification and authorization policy."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Callable

from fastapi import Depends, Header, HTTPException

ISSUER = "commerceops-demo"
TOKEN_VERSION = 1
MAX_TOKEN_TTL_SECONDS = 900
ALLOWED_ROLES = {"viewer", "support_agent", "analyst", "admin"}
ROLE_PERMISSIONS = {
    "viewer": frozenset({"documents:search"}),
    "support_agent": frozenset({"documents:search", "chat:ask"}),
    "analyst": frozenset({"documents:search", "chat:ask", "analytics:view"}),
    "admin": frozenset({"documents:search", "chat:ask", "analytics:view", "documents:restricted", "documents:manage"}),
}
ROLE_VISIBILITY = {
    "viewer": ("public",),
    "support_agent": ("public", "internal"),
    "analyst": ("public", "internal"),
    "admin": ("public", "internal", "restricted"),
}
ALL_PERMISSIONS = frozenset().union(*ROLE_PERMISSIONS.values())

@dataclass(frozen=True)
class DemoContext:
    role: str
    permissions: frozenset[str]
    allowed_visibility: tuple[str, ...]
    is_demo: bool = True


def _secret() -> bytes:
    value = os.getenv("DEMO_TOKEN_SECRET", "")
    if not value:
        raise HTTPException(status_code=503, detail="Demo role verification is not configured.")
    secret = value.encode("utf-8")
    if len(secret) < 32:
        raise HTTPException(status_code=503, detail="DEMO_TOKEN_SECRET must contain at least 32 UTF-8 bytes.")
    return secret


def _decode_segment(value: str) -> bytes:
    if not value or re.fullmatch(r"[A-Za-z0-9_-]+", value) is None:
        raise ValueError("Invalid base64url segment")
    decoded = base64.b64decode(
        value + ("=" * (-len(value) % 4)),
        altchars=b"-_",
        validate=True,
    )
    canonical = base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii")
    if canonical != value:
        raise ValueError("Non-canonical base64url segment")
    return decoded


def sign_demo_token(role: str, *, now: int | None = None, ttl: int = 900) -> str:
    """Issue a short-lived token for tests/trusted server-side tooling."""
    if role not in ALLOWED_ROLES or not 1 <= ttl <= MAX_TOKEN_TTL_SECONDS:
        raise ValueError("Invalid demo role or token lifetime")
    issued_at = int(time.time() if now is None else now)
    payload = {"iss": ISSUER, "ver": TOKEN_VERSION, "role": role, "iat": issued_at, "exp": issued_at + ttl}
    encoded = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()).rstrip(b"=").decode("ascii")
    signature = hmac.new(_secret(), encoded.encode("ascii"), hashlib.sha256).digest()
    signed = base64.urlsafe_b64encode(signature).rstrip(b"=").decode("ascii")
    return encoded + "." + signed


def verify_demo_token(token: str) -> DemoContext:
    if len(token) > 4096 or token.count(".") != 1:
        raise HTTPException(status_code=401, detail="Invalid demo role token.")
    payload_segment, signature_segment = token.split(".", 1)
    secret = _secret()
    try:
        supplied = _decode_segment(signature_segment)
        expected = hmac.new(secret, payload_segment.encode("ascii"), hashlib.sha256).digest()
    except (ValueError, UnicodeEncodeError):
        raise HTTPException(status_code=401, detail="Invalid demo role token.")
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid demo role token.")
    try:
        payload = json.loads(_decode_segment(payload_segment))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        raise HTTPException(status_code=401, detail="Invalid demo role token.")
    if not isinstance(payload, dict) or set(payload) != {"iss", "ver", "role", "iat", "exp"}:
        raise HTTPException(status_code=401, detail="Invalid demo role token.")
    role, version = payload.get("role"), payload.get("ver")
    issued_at, expires_at = payload.get("iat"), payload.get("exp")
    now = int(time.time())
    if (payload.get("iss") != ISSUER or isinstance(version, bool) or version != TOKEN_VERSION
        or not isinstance(role, str) or role not in ALLOWED_ROLES
        or isinstance(issued_at, bool) or not isinstance(issued_at, int)
        or isinstance(expires_at, bool) or not isinstance(expires_at, int)
        or issued_at > now + 30 or expires_at <= now or expires_at <= issued_at
        or expires_at - issued_at > MAX_TOKEN_TTL_SECONDS):
        raise HTTPException(status_code=401, detail="Expired or invalid demo role token.")
    return DemoContext(role, ROLE_PERMISSIONS[role], ROLE_VISIBILITY[role])


def get_demo_context(x_demo_token: str | None = Header(default=None, alias="X-Demo-Token")) -> DemoContext:
    # Only an absent token defaults to Viewer. Any supplied value must verify exactly.
    if x_demo_token is None:
        return DemoContext("viewer", ROLE_PERMISSIONS["viewer"], ROLE_VISIBILITY["viewer"])
    return verify_demo_token(x_demo_token)


def require_permission(permission: str) -> Callable:
    if permission not in ALL_PERMISSIONS:
        raise ValueError(f"Unknown permission: {permission}")
    def dependency(context: DemoContext = Depends(get_demo_context)) -> DemoContext:
        if permission not in context.permissions:
            raise HTTPException(status_code=403, detail=f"Permission denied: {permission}")
        return context
    return dependency
