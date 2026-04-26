"""
api/routers/health.py — Kubernetes-compatible health probes.

  GET /health/live  — liveness probe  (is the process alive?)
  GET /health/ready — readiness probe (can it serve traffic?)
  GET /health       — full dependency check (Triton, Redis, DB)
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict

from fastapi import APIRouter
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)
router = APIRouter()

_START_TIME = time.time()


@router.get("/live", include_in_schema=False)
async def liveness():
    """Always returns 200 if the process is running."""
    return {"status": "alive", "uptime_seconds": round(time.time() - _START_TIME, 1)}


@router.get("/ready", include_in_schema=False)
async def readiness():
    """Returns 200 only when all critical dependencies are reachable."""
    checks = await asyncio.gather(
        _check_redis(),
        _check_triton(),
        return_exceptions=True,
    )
    results = {
        "redis": checks[0] if not isinstance(checks[0], Exception) else str(checks[0]),
        "triton": checks[1] if not isinstance(checks[1], Exception) else str(checks[1]),
    }
    all_healthy = all(v is True for v in results.values())
    status_code = 200 if all_healthy else 503
    return JSONResponse(
        status_code=status_code,
        content={"status": "ready" if all_healthy else "degraded", "checks": results},
    )


@router.get("")
async def full_health():
    """Comprehensive dependency health report for ops dashboards."""
    t0 = time.time()
    checks = await asyncio.gather(
        _check_redis(),
        _check_triton(),
        _check_database(),
        return_exceptions=True,
    )
    dependency_status: Dict = {
        "redis": _fmt(checks[0]),
        "triton": _fmt(checks[1]),
        "database": _fmt(checks[2]),
    }
    all_healthy = all(v["healthy"] for v in dependency_status.values())
    return JSONResponse(
        status_code=200 if all_healthy else 503,
        content={
            "status": "healthy" if all_healthy else "degraded",
            "uptime_seconds": round(time.time() - _START_TIME, 1),
            "check_duration_ms": round((time.time() - t0) * 1000, 1),
            "dependencies": dependency_status,
        },
    )


def _fmt(result) -> Dict:
    if result is True:
        return {"healthy": True}
    return {"healthy": False, "error": str(result)}


async def _check_redis() -> bool:
    from core.config import get_settings
    import redis.asyncio as aioredis
    settings = get_settings()
    r = aioredis.from_url(settings.REDIS_URL.get_secret_value())
    await asyncio.wait_for(r.ping(), timeout=2.0)
    await r.aclose()
    return True


async def _check_triton() -> bool:
    from services.inference.triton_client import get_triton_client
    return await get_triton_client().health_check()


async def _check_database() -> bool:
    from core.config import get_settings
    import asyncpg
    settings = get_settings()
    conn = await asyncio.wait_for(
        asyncpg.connect(settings.DATABASE_URL.get_secret_value()),
        timeout=3.0,
    )
    await conn.execute("SELECT 1")
    await conn.close()
    return True
