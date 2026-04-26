"""
core/security.py — Authentication, authorisation, and secrets management.
JWT-based auth with OAuth2 password flow. Secrets pulled from env / GCP Secret Manager.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt
from fastapi import Depends, HTTPException, Security, status
from fastapi.security import OAuth2PasswordBearer, SecurityScopes
from passlib.context import CryptContext

from core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Password hashing ─────────────────────────────────────────────────────────
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ── OAuth2 ───────────────────────────────────────────────────────────────────
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=settings.OAUTH2_TOKEN_URL,
    scopes={
        "inference:read": "Submit and read inference jobs",
        "inference:write": "Create inference requests",
        "training:read": "View training runs",
        "training:write": "Launch and cancel training jobs",
        "admin": "Full administrative access",
    },
)


# ── Token helpers ────────────────────────────────────────────────────────────
def create_access_token(
    subject: str,
    scopes: list[str],
    extra_claims: Optional[Dict[str, Any]] = None,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Create a signed JWT with subject, scopes, and optional extra claims."""
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.JWT_EXPIRE_MINUTES)
    )
    payload: Dict[str, Any] = {
        "sub": subject,
        "scopes": scopes,
        "exp": expire,
        "iat": datetime.now(timezone.utc),
        "iss": settings.APP_NAME,
    }
    if extra_claims:
        payload.update(extra_claims)

    return jwt.encode(
        payload,
        settings.JWT_SECRET_KEY.get_secret_value(),
        algorithm=settings.JWT_ALGORITHM,
    )


def decode_token(token: str) -> Dict[str, Any]:
    """Decode and validate a JWT. Raises HTTPException on failure."""
    try:
        return jwt.decode(
            token,
            settings.JWT_SECRET_KEY.get_secret_value(),
            algorithms=[settings.JWT_ALGORITHM],
            options={"require": ["exp", "sub", "scopes"]},
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError as exc:
        logger.warning("Invalid token: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ── Dependency: current user with scope enforcement ──────────────────────────
async def get_current_user(
    security_scopes: SecurityScopes,
    token: str = Depends(oauth2_scheme),
) -> Dict[str, Any]:
    """FastAPI dependency — decodes JWT and enforces required scopes."""
    www_auth = (
        f'Bearer scope="{security_scopes.scope_str}"'
        if security_scopes.scopes
        else "Bearer"
    )
    payload = decode_token(token)
    token_scopes: list[str] = payload.get("scopes", [])

    for scope in security_scopes.scopes:
        if scope not in token_scopes and "admin" not in token_scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Required scope '{scope}' not granted",
                headers={"WWW-Authenticate": www_auth},
            )

    return {"user_id": payload["sub"], "scopes": token_scopes}


# ── Password utilities ───────────────────────────────────────────────────────
def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


# ── HMAC request signing (for webhook / internal service calls) ──────────────
def sign_payload(payload: bytes, secret: str) -> str:
    """Return hex-encoded HMAC-SHA256 signature for a raw payload."""
    return hmac.new(
        secret.encode(), payload, hashlib.sha256
    ).hexdigest()


def verify_signature(payload: bytes, signature: str, secret: str) -> bool:
    """Constant-time signature comparison — prevents timing attacks."""
    expected = sign_payload(payload, secret)
    return hmac.compare_digest(expected, signature)
