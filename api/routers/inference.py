"""
api/routers/inference.py — Video generation endpoints.
Handles async job submission and polling for text-to-video,
image-to-video, lip-sync, and character-consistent generation.
"""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Security, status
from fastapi.responses import JSONResponse

from api.schemas.inference import (
    GenerationRequest,
    GenerationResponse,
    JobResultResponse,
    JobStatus,
)
from core.security import get_current_user
from services.inference.orchestrator import InferenceOrchestrator
from services.queue.celery_tasks import submit_generation_job
from core.exceptions import JobNotFoundError

logger = logging.getLogger(__name__)
router = APIRouter()

CurrentUser = Annotated[dict, Security(get_current_user, scopes=["inference:write"])]
ReadUser = Annotated[dict, Security(get_current_user, scopes=["inference:read"])]


@router.post(
    "/generate",
    response_model=GenerationResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a video generation job",
)
async def create_generation_job(
    request: GenerationRequest,
    user: CurrentUser,
    orchestrator: InferenceOrchestrator = Depends(),
) -> GenerationResponse:
    """
    Accepts a generation request and enqueues it asynchronously.
    Returns a job_id for polling via GET /jobs/{job_id}.
    """
    logger.info(
        "generation_request",
        mode=request.mode,
        user_id=user["user_id"],
        request_id=request.request_id,
    )
    job = await orchestrator.submit(request, user_id=user["user_id"])
    return job


@router.get(
    "/jobs/{job_id}",
    response_model=JobResultResponse,
    summary="Poll job status or retrieve result",
)
async def get_job_result(
    job_id: str,
    user: ReadUser,
    orchestrator: InferenceOrchestrator = Depends(),
) -> JobResultResponse:
    """Returns current status and output URL when complete."""
    result = await orchestrator.get_result(job_id, user_id=user["user_id"])
    if result is None:
        raise JobNotFoundError(f"Job {job_id} not found")
    return result


@router.delete(
    "/jobs/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Cancel a pending or processing job",
)
async def cancel_job(
    job_id: str,
    user: CurrentUser,
    orchestrator: InferenceOrchestrator = Depends(),
):
    await orchestrator.cancel(job_id, user_id=user["user_id"])


@router.get(
    "/jobs",
    summary="List recent jobs for current user",
)
async def list_jobs(
    user: ReadUser,
    limit: int = 20,
    offset: int = 0,
    status_filter: JobStatus | None = None,
    orchestrator: InferenceOrchestrator = Depends(),
):
    return await orchestrator.list_jobs(
        user_id=user["user_id"],
        limit=limit,
        offset=offset,
        status_filter=status_filter,
    )
