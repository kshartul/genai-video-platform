"""
api/middleware/rate_limit.py — Redis-backed sliding window rate limiter.

Uses a Lua script for atomic increment + expiry — no race conditions.
Returns Retry-After and X-RateLimit-* headers per RFC 6585.
"""
from __future__ import annotations

import time
import logging
from typing import Optional, Tuple

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from core.config import get_settings
from core.exceptions import RateLimitError

logger = logging.getLogger(__name__)
settings = get_settings()

# Lua script: atomic sliding window counter
_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local window_start = now - window

redis.call('ZREMRANGEBYSCORE', key, '-inf', window_start)
local count = redis.call('ZCARD', key)

if count < limit then
    redis.call('ZADD', key, now, now .. math.random())
    redis.call('EXPIRE', key, window)
    return {count + 1, limit - count - 1, 0}
else
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local retry_after = math.ceil(window - (now - tonumber(oldest[2])))
    return {count, 0, retry_after}
end
"""


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Per-user / per-IP sliding window rate limiter.
    Authenticated requests use user_id as key; anonymous use IP.
    Health and metrics endpoints are exempt.
    """

    EXEMPT_PATHS = {"/health", "/health/live", "/health/ready", "/metrics"}

    def __init__(self, app, requests_per_minute: int = None, burst: int = None):
        super().__init__(app)
        self._rpm = requests_per_minute or settings.RATE_LIMIT_REQUESTS_PER_MINUTE
        self._burst = burst or settings.RATE_LIMIT_BURST
        self._window_seconds = 60
        self._redis = None
        self._script_sha: Optional[str] = None

    async def _get_redis(self):
        if self._redis is None:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(
                settings.REDIS_URL.get_secret_value(),
                encoding="utf-8",
                decode_responses=True,
            )
            self._script_sha = await self._redis.script_load(_SLIDING_WINDOW_LUA)
        return self._redis

    async def _check_rate_limit(
        self, identifier: str, limit: int
    ) -> Tuple[int, int, int]:
        """
        Returns (current_count, remaining, retry_after_seconds).
        retry_after > 0 means the request should be rejected.
        """
        try:
            r = await self._get_redis()
            key = f"rl:{identifier}"
            now_ms = int(time.time() * 1000)
            result = await r.evalsha(
                self._script_sha,
                1, key,
                now_ms,
                self._window_seconds * 1000,
                limit,
            )
            return int(result[0]), int(result[1]), int(result[2])
        except Exception as exc:
            # Fail open — never block on Redis unavailability
            logger.error("rate_limit_redis_error", error=str(exc))
            return 0, limit, 0

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        # Identify the caller
        user_id = getattr(request.state, "user_id", None)
        identifier = user_id or (request.client.host if request.client else "anonymous")

        # Authenticated users get a higher limit
        limit = self._rpm * 2 if user_id else self._rpm

        count, remaining, retry_after = await self._check_rate_limit(identifier, limit)

        if retry_after > 0:
            logger.warning("rate_limit_exceeded", identifier=identifier, count=count)
            return JSONResponse(
                status_code=429,
                content={
                    "error_code": "RATE_LIMIT_EXCEEDED",
                    "message": f"Rate limit exceeded. Retry after {retry_after}s.",
                    "retry_after_seconds": retry_after,
                },
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(int(time.time()) + retry_after),
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(max(remaining, 0))
        return response
