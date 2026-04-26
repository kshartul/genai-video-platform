"""
api/routers/websocket.py — WebSocket endpoint for real-time job progress.

Clients subscribe to ws://<host>/ws/jobs/{job_id} and receive JSON
messages as the job transitions through states.

Message types:
  {"type": "status",   "status": "processing", "progress": 0.35}
  {"type": "result",   "status": "completed",  "output_video_url": "..."}
  {"type": "error",    "status": "failed",     "error_message": "..."}
  {"type": "ping",     "timestamp": "..."}

Connection lifecycle:
  1. Client connects with Bearer token in query param (?token=...)
  2. Server validates JWT
  3. Server polls job status from Redis every 2s and pushes updates
  4. Server closes connection when job reaches terminal state
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status
from starlette.websockets import WebSocketState

from core.security import decode_token
from services.inference.cache import get_inference_cache
from services.queue.celery_tasks import celery_app

logger = logging.getLogger(__name__)
router = APIRouter()

_POLL_INTERVAL_S = 2.0
_PING_INTERVAL_S = 20.0
_MAX_DURATION_S  = 600.0      # 10 min max connection


@router.websocket("/jobs/{job_id}")
async def job_progress_websocket(websocket: WebSocket, job_id: str, token: str = ""):
    """
    Stream real-time job progress to a WebSocket client.
    Authentication via ?token=<jwt> query parameter.
    """
    # Authenticate
    try:
        payload = decode_token(token)
        user_id: str = payload["sub"]
    except Exception:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    logger.info("ws_connected", job_id=job_id, user_id=user_id)
    cache = get_inference_cache()

    last_status = None
    deadline = asyncio.get_event_loop().time() + _MAX_DURATION_S
    last_ping = asyncio.get_event_loop().time()

    try:
        while websocket.client_state == WebSocketState.CONNECTED:
            now = asyncio.get_event_loop().time()

            # Connection timeout
            if now > deadline:
                await _send(websocket, {"type": "error", "error_message": "Connection timeout"})
                break

            # Periodic ping
            if now - last_ping >= _PING_INTERVAL_S:
                await _send(websocket, {
                    "type": "ping",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                last_ping = now

            # Poll job status
            current_status = await _get_job_status(job_id, cache)

            if current_status != last_status:
                last_status = current_status
                msg = await _build_message(job_id, current_status)
                await _send(websocket, msg)

                # Terminal states — close cleanly
                if current_status in ("completed", "failed", "cancelled"):
                    logger.info(
                        "ws_job_terminal", job_id=job_id, status=current_status
                    )
                    break

            await asyncio.sleep(_POLL_INTERVAL_S)

    except WebSocketDisconnect:
        logger.info("ws_disconnected", job_id=job_id, user_id=user_id)
    except Exception as exc:
        logger.error("ws_error", job_id=job_id, error=str(exc))
        try:
            await _send(websocket, {"type": "error", "error_message": "Internal error"})
        except Exception:
            pass
    finally:
        if websocket.client_state != WebSocketState.DISCONNECTED:
            await websocket.close()


async def _get_job_status(job_id: str, cache) -> str:
    """Try Redis fast-path first, fall back to Celery backend."""
    cached = await cache.get_job_status(job_id)
    if cached:
        return cached

    result = celery_app.AsyncResult(job_id)
    state_map = {
        "PENDING": "queued",
        "STARTED": "processing",
        "SUCCESS": "completed",
        "FAILURE": "failed",
        "REVOKED": "cancelled",
    }
    return state_map.get(result.state, "pending")


async def _build_message(job_id: str, status_str: str) -> dict:
    """Build a WebSocket message payload for the given status."""
    base = {"type": "status", "status": status_str, "job_id": job_id,
            "timestamp": datetime.now(timezone.utc).isoformat()}

    if status_str == "processing":
        # Estimate progress from Celery task meta if available
        result = celery_app.AsyncResult(job_id)
        meta = result.info or {}
        base["progress"] = meta.get("progress", 0.0)
        base["message"] = meta.get("message", "Generating...")

    elif status_str == "completed":
        base["type"] = "result"
        result = celery_app.AsyncResult(job_id)
        data = result.result or {}
        base["output_video_url"]     = data.get("output_video_url")
        base["output_thumbnail_url"] = data.get("output_thumbnail_url")
        base["processing_time_seconds"] = data.get("processing_time_seconds")

    elif status_str == "failed":
        base["type"] = "error"
        result = celery_app.AsyncResult(job_id)
        base["error_message"] = str(result.info) if result.info else "Unknown error"

    return base


async def _send(websocket: WebSocket, payload: dict) -> None:
    """Send a JSON message, swallowing stale-connection errors."""
    try:
        await websocket.send_text(json.dumps(payload))
    except Exception as exc:
        logger.debug("ws_send_error", error=str(exc))


# ── Connection manager for broadcasting ───────────────────────────────────────

class ConnectionManager:
    """
    Manages active WebSocket connections per job_id.
    Allows broadcasting status updates from Celery task callbacks.
    """

    def __init__(self):
        self._connections: dict[str, list[WebSocket]] = {}
        self._lock = asyncio.Lock()

    async def connect(self, job_id: str, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.setdefault(job_id, []).append(ws)

    async def disconnect(self, job_id: str, ws: WebSocket) -> None:
        async with self._lock:
            conns = self._connections.get(job_id, [])
            if ws in conns:
                conns.remove(ws)
            if not conns:
                self._connections.pop(job_id, None)

    async def broadcast(self, job_id: str, payload: dict) -> None:
        """Push an update to all clients watching this job."""
        conns = self._connections.get(job_id, [])
        if conns:
            msg = json.dumps(payload)
            dead = []
            for ws in conns:
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                await self.disconnect(job_id, ws)

    @property
    def active_connections(self) -> int:
        return sum(len(v) for v in self._connections.values())


connection_manager = ConnectionManager()
