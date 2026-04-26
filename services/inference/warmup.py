"""
services/inference/warmup.py — Model warmup service.

Runs at worker startup to:
  1. Validate GPU availability and memory
  2. Download missing model weights from HuggingFace Hub / GCS
  3. Load models into GPU memory
  4. Run a single synthetic forward pass to JIT-compile kernels
  5. Report readiness to health check endpoint

This eliminates cold-start latency on the first real request and
catches missing-model errors before the worker joins the queue.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from core.config import get_settings
from services.inference.gpu_memory import get_gpu_manager, GPUMemorySnapshot

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class WarmupResult:
    success: bool
    duration_s: float
    gpu_snapshot: Optional[Dict] = None
    models_loaded: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def log(self) -> None:
        level = logger.info if self.success else logger.error
        level(
            "warmup_complete",
            success=self.success,
            duration_s=round(self.duration_s, 1),
            models_loaded=self.models_loaded,
            errors=self.errors,
        )


class ModelWarmupService:
    """
    Runs at Celery worker startup (via worker_init signal).
    Validates GPU health and pre-loads models to eliminate cold starts.
    """

    def __init__(self, device_id: int = 0):
        self._device_id = device_id
        self._gpu = get_gpu_manager(device_id)

    def run(self, skip_inference_test: bool = False) -> WarmupResult:
        t0 = time.time()
        errors: List[str] = []
        loaded: List[str] = []

        # ── Step 1: GPU health check ───────────────────────────────────────
        snap = self._check_gpu()
        if snap is None:
            return WarmupResult(
                success=False,
                duration_s=time.time() - t0,
                errors=["CUDA not available — running in CPU-only mode"],
            )
        logger.info(
            "gpu_detected",
            device_id=self._device_id,
            total_mb=snap.total_mb,
            free_mb=snap.free_mb,
        )
        if snap.free_mb < 8000:
            errors.append(f"Low GPU memory: {snap.free_mb:.0f}MB free (need ≥8GB)")

        # ── Step 2: Load video diffusion model ────────────────────────────
        try:
            model = self._load_video_model()
            loaded.append(settings.VIDEO_DIFFUSION_MODEL)
        except Exception as exc:
            errors.append(f"video_diffusion_load: {exc}")
            model = None

        # ── Step 3: Synthetic inference pass (kernel compilation) ─────────
        if model and not skip_inference_test:
            try:
                self._synthetic_forward(model)
                logger.info("synthetic_forward_complete", model=settings.VIDEO_DIFFUSION_MODEL)
            except Exception as exc:
                errors.append(f"synthetic_forward: {exc}")

        # ── Step 4: Triton health ─────────────────────────────────────────
        triton_ok = self._check_triton()
        if not triton_ok:
            errors.append("triton_server_unreachable")
        else:
            logger.info("triton_ready")

        duration = time.time() - t0
        result = WarmupResult(
            success=len(errors) == 0,
            duration_s=duration,
            gpu_snapshot=snap.__dict__ if snap else None,
            models_loaded=loaded,
            errors=errors,
        )
        result.log()
        return result

    # ── Internals ──────────────────────────────────────────────────────────────

    def _check_gpu(self) -> Optional[GPUMemorySnapshot]:
        if not torch.cuda.is_available():
            return None
        return GPUMemorySnapshot.capture(self._device_id)

    def _load_video_model(self):
        """Load the primary video diffusion model into GPU memory."""
        from models.architectures.video_dit import VideoGenerationModel
        logger.info("loading_model", model_id=settings.VIDEO_DIFFUSION_MODEL)
        model = VideoGenerationModel(
            model_id=settings.VIDEO_DIFFUSION_MODEL,
            device=f"cuda:{self._device_id}" if torch.cuda.is_available() else "cpu",
            precision=settings.DEFAULT_PRECISION,
            enable_compile=settings.is_production,
            enable_cpu_offload=not torch.cuda.is_available(),
        )
        # Cache at module level so workers reuse it
        import services.inference.runners as runners_module
        runners_module._CACHED_MODEL = model
        return model

    def _synthetic_forward(self, model) -> None:
        """
        Run a minimal synthetic forward pass to trigger JIT compilation.
        Uses the smallest possible settings to minimise warmup time.
        """
        import numpy as np
        from api.schemas.inference import GenerationRequest, InferenceMode

        synthetic = GenerationRequest(
            mode=InferenceMode.TEXT_TO_VIDEO,
            prompt="A plain white background",
            num_frames=8,
            num_inference_steps=3,      # minimal steps — just for compilation
            resolution="512x512",        # smallest resolution
            seed=0,
        )
        with self._gpu.memory_profile(label="synthetic_warmup"):
            model.generate(
                prompt=synthetic.prompt,
                num_frames=synthetic.num_frames,
                num_inference_steps=synthetic.num_inference_steps,
                height=512, width=512,
                generator=torch.Generator(device=model.device).manual_seed(0),
            )
        self._gpu.clear_cache(aggressive=True)

    def _check_triton(self) -> bool:
        import asyncio
        try:
            from services.inference.triton_client import get_triton_client
            return asyncio.run(get_triton_client().health_check())
        except Exception:
            return False


# ── Celery worker signal hook ──────────────────────────────────────────────────

def register_warmup_signal() -> None:
    """
    Register warmup to run when a Celery worker process starts.
    Call this from celery_app configuration.
    """
    from services.queue.celery_tasks import celery_app
    from celery.signals import worker_process_init

    @worker_process_init.connect(weak=False)
    def on_worker_process_init(sender=None, **kwargs):
        logger.info("worker_process_init_warmup_starting")
        svc = ModelWarmupService()
        result = svc.run()
        if not result.success:
            logger.warning(
                "warmup_completed_with_errors",
                errors=result.errors,
            )
