"""
api/routers/training.py — LoRA fine-tuning job management endpoints.

POST /training/fine-tune       — submit a fine-tuning job
GET  /training/runs/{run_id}   — get run status and metrics
GET  /training/runs            — list runs for current user
POST /training/runs/{run_id}/cancel — cancel an active run
GET  /training/adapters        — list available LoRA adapters
"""
from __future__ import annotations

import logging
from typing import Annotated, List, Optional

from fastapi import APIRouter, Depends, Security, status
from fastapi.responses import JSONResponse

from api.schemas.inference import FineTuneRequest, FineTuneResponse, JobStatus
from core.security import get_current_user
from services.queue.celery_tasks import run_lora_training

logger = logging.getLogger(__name__)
router = APIRouter()

TrainUser = Annotated[dict, Security(get_current_user, scopes=["training:write"])]
ReadUser  = Annotated[dict, Security(get_current_user, scopes=["training:read"])]


@router.post(
    "/fine-tune",
    response_model=FineTuneResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Launch a LoRA fine-tuning job",
)
async def start_fine_tune(
    request: FineTuneRequest,
    user: TrainUser,
) -> FineTuneResponse:
    """
    Submits a LoRA fine-tuning job to the GPU training queue.
    Returns a job_id to track progress via GET /training/runs/{run_id}.
    """
    from datetime import datetime, timezone
    import uuid

    job_id = str(uuid.uuid4())
    training_config = request.model_dump()
    training_config["output_dir"] = f"/model-cache/runs/{request.run_name}"

    task = run_lora_training.apply_async(
        kwargs={
            "job_id": job_id,
            "user_id": user["user_id"],
            "training_config": training_config,
        },
        queue="gpu-training",
    )

    logger.info(
        "fine_tune_submitted",
        job_id=job_id,
        run_name=request.run_name,
        user_id=user["user_id"],
        base_model=request.base_model_id,
        lora_rank=request.lora_rank,
    )

    return FineTuneResponse(
        job_id=job_id,
        run_name=request.run_name,
        status=JobStatus.QUEUED,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


@router.get(
    "/runs/{run_id}",
    summary="Get fine-tuning run status and latest metrics",
)
async def get_run_status(run_id: str, user: ReadUser):
    from services.queue.celery_tasks import celery_app
    result = celery_app.AsyncResult(run_id)
    state_map = {
        "PENDING": JobStatus.QUEUED,
        "STARTED": JobStatus.PROCESSING,
        "SUCCESS": JobStatus.COMPLETED,
        "FAILURE": JobStatus.FAILED,
        "REVOKED": JobStatus.CANCELLED,
    }
    return {
        "run_id": run_id,
        "status": state_map.get(result.state, JobStatus.PENDING),
        "result": result.result if result.state == "SUCCESS" else None,
        "error": str(result.info) if result.state == "FAILURE" else None,
    }


@router.post(
    "/runs/{run_id}/cancel",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Cancel an active training run",
)
async def cancel_run(run_id: str, user: TrainUser):
    from services.queue.celery_tasks import celery_app
    celery_app.control.revoke(run_id, terminate=True, signal="SIGTERM")
    logger.info("training_run_cancelled", run_id=run_id, user_id=user["user_id"])


@router.get(
    "/adapters",
    summary="List available LoRA adapters in the model registry",
)
async def list_adapters(user: ReadUser, tag: Optional[str] = None):
    """
    Returns all LoRA adapters available for inference.
    In production: queries the MLflow Model Registry or HuggingFace Hub.
    """
    # Stub — wire to services.registry.adapter_registry in production
    return {
        "adapters": [],
        "total": 0,
        "message": "Connect to MLflow Model Registry for full adapter listing",
    }
