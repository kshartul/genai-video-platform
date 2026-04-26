"""
api/middleware/auth.py — JWT extraction middleware.

Decodes the Bearer token on every request and attaches user context
to request.state so downstream middleware (rate limiter) and
route handlers (via Depends) can access it without re-decoding.
"""
from __future__ import annotations

import logging

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from core.security import decode_token

logger = logging.getLogger(__name__)

_PUBLIC_PATHS = {
    "/health", "/health/live", "/health/ready",
    "/metrics", "/docs", "/redoc", "/openapi.json",
    "/api/v1/auth/token",
}


class AuthMiddleware(BaseHTTPMiddleware):
    """
    Soft-auth middleware — attaches user_id to request.state when a valid
    token is present, but does NOT reject unauthenticated requests here.
    Hard enforcement happens at the route level via Security(get_current_user).
    This pattern avoids double-decoding the JWT.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        request.state.user_id = None
        request.state.user_scopes = []

        if request.url.path in _PUBLIC_PATHS:
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header.removeprefix("Bearer ").strip()
            try:
                payload = decode_token(token)
                request.state.user_id = payload.get("sub")
                request.state.user_scopes = payload.get("scopes", [])
            except Exception:
                # Soft failure — routes requiring auth will reject via Depends
                pass

        # Inject request ID for distributed tracing
        import uuid
        request.state.request_id = (
            request.headers.get("X-Request-ID") or str(uuid.uuid4())
        )

        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response
