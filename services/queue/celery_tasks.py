"""
services/queue/celery_tasks.py — Celery task definitions for async job processing.

Each task corresponds to a generation mode and runs on GPU worker nodes.
Tasks are idempotent — safe to retry on failure.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict

from celery import Celery
from celery.utils.log import get_task_logger

from core.config import get_settings

settings = get_settings()
logger = get_task_logger(__name__)

celery_app = Celery(
    "genai_video",
    broker=settings.CELERY_BROKER_URL.get_secret_value(),
    backend=settings.CELERY_RESULT_BACKEND.get_secret_value(),
    include=["services.queue.celery_tasks"],
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT,
    task_time_limit=settings.CELERY_TASK_HARD_TIME_LIMIT,
    task_acks_late=True,           # ack only after success — ensures at-least-once
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,  # one task per GPU worker — no over-scheduling
    task_routes={
        "services.queue.celery_tasks.submit_generation_job": {"queue": "gpu-high"},
        "services.queue.celery_tasks.run_lora_training": {"queue": "gpu-training"},
        "services.queue.celery_tasks.run_evaluation": {"queue": "cpu-eval"},
    },
    task_queues={
        "gpu-high": {"exchange": "gpu-high", "routing_key": "gpu.high"},
        "gpu-training": {"exchange": "gpu-training", "routing_key": "gpu.training"},
        "cpu-eval": {"exchange": "cpu-eval", "routing_key": "cpu.eval"},
    },
    result_expires=3600,
)


@celery_app.task(
    bind=True,
    name="services.queue.celery_tasks.submit_generation_job",
    max_retries=2,
    default_retry_delay=30,
    acks_late=True,
)
def submit_generation_job(
    self,
    job_id: str,
    user_id: str,
    request_payload: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Main generation task. Routes to correct model based on mode.
    Runs on GPU worker nodes. Retries up to 2 times on transient failures.
    """
    from api.schemas.inference import GenerationRequest, InferenceMode
    from services.inference.runners import (
        run_text_to_video,
        run_image_to_video,
        run_lipsync,
        run_character_consistent,
    )
    from mlops.monitoring.metrics import (
        inference_requests_total,
        inference_duration,
        queue_depth,
    )

    request = GenerationRequest(**request_payload)
    queue_depth.dec()

    start_time = time.time()
    try:
        logger.info("job_started", job_id=job_id, mode=request.mode)
        self.update_state(state="STARTED", meta={"job_id": job_id, "mode": request.mode})

        runners = {
            InferenceMode.TEXT_TO_VIDEO: run_text_to_video,
            InferenceMode.IMAGE_TO_VIDEO: run_image_to_video,
            InferenceMode.LIP_SYNC: run_lipsync,
            InferenceMode.CHARACTER_CONSISTENT: run_character_consistent,
        }
        runner = runners.get(request.mode)
        if not runner:
            raise ValueError(f"Unknown inference mode: {request.mode}")

        result = runner(request, job_id=job_id)

        elapsed = time.time() - start_time
        inference_requests_total.labels(mode=request.mode, status="success").inc()
        inference_duration.labels(mode=request.mode, model=result.get("model")).observe(elapsed)

        logger.info("job_completed", job_id=job_id, elapsed_s=round(elapsed, 2))
        return {**result, "processing_time_seconds": elapsed}

    except Exception as exc:
        elapsed = time.time() - start_time
        inference_requests_total.labels(mode=request.mode, status="error").inc()
        logger.error("job_failed", job_id=job_id, error=str(exc), exc_info=True)
        raise self.retry(exc=exc) if self.request.retries < self.max_retries else exc


@celery_app.task(
    bind=True,
    name="services.queue.celery_tasks.run_lora_training",
    max_retries=0,  # training jobs don't retry automatically
    queue="gpu-training",
)
def run_lora_training(
    self,
    job_id: str,
    user_id: str,
    training_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Launch LoRA fine-tuning on GPU training worker."""
    from pipelines.training.lora_trainer import LoRATrainer, LoraTrainingConfig
    config = LoraTrainingConfig(**training_config)
    trainer = LoRATrainer(config)
    adapter_path = trainer.train()
    return {"job_id": job_id, "adapter_path": adapter_path, "status": "completed"}


@celery_app.task(
    name="services.queue.celery_tasks.run_evaluation",
    queue="cpu-eval",
)
def run_evaluation(
    job_id: str,
    generated_frames_path: str,
    prompt: str,
    reference_frames_path: str = None,
) -> Dict[str, Any]:
    """Async evaluation task — runs on CPU eval workers after generation."""
    import numpy as np
    from pipelines.evaluation.eval_harness import VideoEvaluator

    evaluator = VideoEvaluator(device="cpu")
    generated = np.load(generated_frames_path)  # (T, H, W, C)
    frames_list = [generated[i] for i in range(len(generated))]
    ref_list = None
    if reference_frames_path:
        ref = np.load(reference_frames_path)
        ref_list = [ref[i] for i in range(len(ref))]

    result = evaluator.evaluate(
        generated_frames=frames_list,
        prompt=prompt,
        reference_frames=ref_list,
    )
    logger.info("eval_complete", job_id=job_id, metrics=result.to_dict())
    return result.to_dict()
