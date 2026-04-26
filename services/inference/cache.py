"""
services/inference/cache.py — Redis-backed inference result cache.

Responsibilities:
  - Deduplication: identical requests (same prompt/seed/params) skip re-generation
  - Result caching: store completed job metadata for fast re-serving
  - Queue depth tracking: used for wait-time estimation
  - Adapter hot-cache: track which LoRA adapters are loaded on which GPU nodes
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, Dict, Optional

from core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class InferenceCache:

    _KEY_QUEUE_DEPTH  = "inf:queue_depth"
    _KEY_ADAPTER_MAP  = "inf:adapters:loaded"   # hash: adapter_id -> node_id
    _RESULT_TTL       = 3600                     # 1h
    _DEDUP_TTL        = 300                      # 5min dedup window

    def __init__(self):
        self._redis = None

    async def _r(self):
        if self._redis is None:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(
                settings.REDIS_URL.get_secret_value(),
                encoding="utf-8",
                decode_responses=True,
                max_connections=20,
            )
        return self._redis

    # ── Result dedup / cache ───────────────────────────────────────────────────

    async def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Return cached result dict or None."""
        try:
            r = await self._r()
            raw = await r.get(key)
            return json.loads(raw) if raw else None
        except Exception as exc:
            logger.error("cache_get_error", key=key, error=str(exc))
            return None

    async def set(
        self,
        key: str,
        value: Dict[str, Any],
        ttl: int = None,
    ) -> None:
        """Cache a result dict with TTL."""
        try:
            r = await self._r()
            await r.setex(key, ttl or self._RESULT_TTL, json.dumps(value))
        except Exception as exc:
            logger.error("cache_set_error", key=key, error=str(exc))

    async def delete(self, key: str) -> None:
        try:
            r = await self._r()
            await r.delete(key)
        except Exception as exc:
            logger.error("cache_delete_error", key=key, error=str(exc))

    # ── Queue depth ────────────────────────────────────────────────────────────

    async def get_queue_depth(self) -> int:
        try:
            r = await self._r()
            val = await r.get(self._KEY_QUEUE_DEPTH)
            return int(val) if val else 0
        except Exception:
            return 0

    async def increment_queue_depth(self) -> int:
        try:
            r = await self._r()
            return await r.incr(self._KEY_QUEUE_DEPTH)
        except Exception:
            return 0

    async def decrement_queue_depth(self) -> int:
        try:
            r = await self._r()
            val = await r.decr(self._KEY_QUEUE_DEPTH)
            return max(0, val)
        except Exception:
            return 0

    # ── Adapter hot-cache ──────────────────────────────────────────────────────

    async def register_adapter_on_node(self, adapter_id: str, node_id: str) -> None:
        """Track which GPU node has which LoRA adapter loaded in memory."""
        try:
            r = await self._r()
            await r.hset(self._KEY_ADAPTER_MAP, adapter_id, node_id)
            await r.expire(self._KEY_ADAPTER_MAP, 3600)
        except Exception as exc:
            logger.error("adapter_register_error", adapter_id=adapter_id, error=str(exc))

    async def get_adapter_node(self, adapter_id: str) -> Optional[str]:
        """Return the node_id that has this adapter loaded, or None."""
        try:
            r = await self._r()
            return await r.hget(self._KEY_ADAPTER_MAP, adapter_id)
        except Exception:
            return None

    async def evict_adapter(self, adapter_id: str) -> None:
        try:
            r = await self._r()
            await r.hdel(self._KEY_ADAPTER_MAP, adapter_id)
        except Exception as exc:
            logger.error("adapter_evict_error", adapter_id=adapter_id, error=str(exc))

    # ── Job status fast-path ───────────────────────────────────────────────────

    async def set_job_status(self, job_id: str, status: str, ttl: int = 3600) -> None:
        try:
            r = await self._r()
            await r.setex(f"job:status:{job_id}", ttl, status)
        except Exception:
            pass

    async def get_job_status(self, job_id: str) -> Optional[str]:
        try:
            r = await self._r()
            return await r.get(f"job:status:{job_id}")
        except Exception:
            return None

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()
            self._redis = None


@lru_cache(maxsize=1)
def get_inference_cache() -> InferenceCache:
    return InferenceCache()
