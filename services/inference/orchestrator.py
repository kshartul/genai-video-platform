"""
services/inference/orchestrator.py — Inference orchestration layer.

Responsibilities:
  - Route requests to the correct model (DiT, LoRA, Wav2Lip)
  - Manage Triton / vLLM client calls
  - Implement adaptive batching and result caching
  - Track latency metrics for SLA monitoring
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

import redis.asyncio as aioredis
from fastapi import Depends

from api.schemas.inference import (
    GenerationRequest,
    GenerationResponse,
    JobResultResponse,
    JobStatus,
    InferenceMode,
)
from core.config import get_settings
from core.exceptions import InferenceError, InferenceTimeoutError, JobNotFoundError
from mlops.monitoring.metrics import inference_duration, queue_depth, gpu_utilisation

logger = logging.getLogger(__name__)
settings = get_settings()


class InferenceOrchestrator:
    """
    Stateless orchestrator — injected per-request via FastAPI Depends.
    Heavy objects (Triton client, Redis) are module-level singletons.
    """

    def __init__(self):
        from services.inference.triton_client import get_triton_client
        from services.inference.cache import get_inference_cache
        self._triton = get_triton_client()
        self._cache = get_inference_cache()

    async def submit(
        self, request: GenerationRequest, user_id: str
    ) -> GenerationResponse:
        """Enqueue a generation job and return an immediately-usable job ID."""
        job_id = str(uuid.uuid4())

        # Cache deduplication: skip re-running identical requests
        cache_key = self._request_cache_key(request)
        cached = await self._cache.get(cache_key)
        if cached:
            logger.info("cache_hit", request_id=request.request_id)
            return GenerationResponse(
                job_id=cached["job_id"],
                request_id=request.request_id,
                status=JobStatus.COMPLETED,
                created_at=datetime.now(timezone.utc).isoformat(),
                message="Served from cache",
            )

        # Route to Celery task based on mode
        from services.queue.celery_tasks import submit_generation_job
        task = submit_generation_job.apply_async(
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "request_payload": request.model_dump(),
            },
            priority=request.priority,
        )

        queue_depth.inc()
        logger.info("job_queued", job_id=job_id, mode=request.mode, user_id=user_id)

        return GenerationResponse(
            job_id=job_id,
            request_id=request.request_id,
            status=JobStatus.QUEUED,
            estimated_wait_seconds=await self._estimate_wait(request),
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    async def get_result(self, job_id: str, user_id: str) -> Optional[JobResultResponse]:
        """Poll job result from Redis / database."""
        from services.queue.celery_tasks import celery_app
        result = celery_app.AsyncResult(job_id)

        if result.state == "PENDING":
            return JobResultResponse(job_id=job_id, status=JobStatus.QUEUED)
        if result.state == "STARTED":
            return JobResultResponse(job_id=job_id, status=JobStatus.PROCESSING)
        if result.state == "SUCCESS":
            data = result.result
            return JobResultResponse(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                output_video_url=data.get("output_video_url"),
                output_thumbnail_url=data.get("output_thumbnail_url"),
                processing_time_seconds=data.get("processing_time_seconds"),
            )
        if result.state == "FAILURE":
            return JobResultResponse(
                job_id=job_id,
                status=JobStatus.FAILED,
                error_message=str(result.info),
            )
        return None

    async def cancel(self, job_id: str, user_id: str) -> None:
        from services.queue.celery_tasks import celery_app
        celery_app.control.revoke(job_id, terminate=True, signal="SIGTERM")
        logger.info("job_cancelled", job_id=job_id, user_id=user_id)

    async def list_jobs(
        self,
        user_id: str,
        limit: int,
        offset: int,
        status_filter: Optional[JobStatus],
    ) -> List[JobResultResponse]:
        # In production: query PostgreSQL job table with user_id + status filter
        return []

    async def _estimate_wait(self, request: GenerationRequest) -> int:
        """Rough queue-depth-based wait estimate."""
        depth = await self._cache.get_queue_depth()
        per_job_seconds = {
            InferenceMode.TEXT_TO_VIDEO: 45,
            InferenceMode.IMAGE_TO_VIDEO: 30,
            InferenceMode.LIP_SYNC: 20,
            InferenceMode.CHARACTER_CONSISTENT: 60,
        }.get(request.mode, 40)
        return (depth or 0) * per_job_seconds

    @staticmethod
    def _request_cache_key(request: GenerationRequest) -> str:
        """Deterministic cache key for deduplication."""
        import hashlib, json
        stable = {
            "mode": request.mode,
            "prompt": request.prompt,
            "source_image_url": request.source_image_url,
            "character_lora_id": request.character_lora_id,
            "num_frames": request.num_frames,
            "resolution": request.resolution,
            "seed": request.seed,
        }
        return "inf:cache:" + hashlib.sha256(
            json.dumps(stable, sort_keys=True).encode()
        ).hexdigest()[:32]
