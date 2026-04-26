"""
api/schemas/inference.py — Pydantic v2 request and response schemas.
Strict validation prevents malformed payloads from reaching the service layer.
"""
from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class VideoResolution(str, Enum):
    SD = "512x512"
    HD = "768x512"
    FHD = "1024x576"
    UHD = "1280x720"


class VideoFormat(str, Enum):
    MP4 = "mp4"
    WEBM = "webm"
    GIF = "gif"


class InferenceMode(str, Enum):
    TEXT_TO_VIDEO = "text_to_video"
    IMAGE_TO_VIDEO = "image_to_video"
    LIP_SYNC = "lip_sync"
    CHARACTER_CONSISTENT = "character_consistent"


class GenerationRequest(BaseModel):
    """Core payload for any video generation request."""
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    mode: InferenceMode
    prompt: Optional[str] = Field(None, max_length=2048)
    negative_prompt: Optional[str] = Field(None, max_length=512)
    source_image_url: Optional[str] = None       # for image-to-video
    source_audio_url: Optional[str] = None       # for lip-sync
    character_lora_id: Optional[str] = None      # IC-LoRA adapter ID
    num_frames: int = Field(25, ge=8, le=121)
    fps: int = Field(8, ge=4, le=30)
    resolution: VideoResolution = VideoResolution.HD
    num_inference_steps: int = Field(25, ge=10, le=100)
    guidance_scale: float = Field(7.5, ge=1.0, le=20.0)
    seed: Optional[int] = Field(None, ge=0)
    output_format: VideoFormat = VideoFormat.MP4
    priority: int = Field(1, ge=1, le=10, description="Job priority; higher = faster queue")
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_mode_requirements(self) -> "GenerationRequest":
        if self.mode == InferenceMode.TEXT_TO_VIDEO and not self.prompt:
            raise ValueError("prompt is required for text_to_video mode")
        if self.mode == InferenceMode.IMAGE_TO_VIDEO and not self.source_image_url:
            raise ValueError("source_image_url is required for image_to_video mode")
        if self.mode == InferenceMode.LIP_SYNC:
            if not self.source_image_url or not self.source_audio_url:
                raise ValueError("source_image_url and source_audio_url required for lip_sync")
        return self

    @field_validator("character_lora_id")
    @classmethod
    def validate_lora_id(cls, v: Optional[str]) -> Optional[str]:
        if v and not v.replace("-", "").replace("_", "").isalnum():
            raise ValueError("character_lora_id must be alphanumeric with hyphens/underscores")
        return v


class JobStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class GenerationResponse(BaseModel):
    """Async job creation response — client polls /jobs/{job_id} for result."""
    job_id: str
    request_id: str
    status: JobStatus
    estimated_wait_seconds: Optional[int] = None
    queue_position: Optional[int] = None
    created_at: str
    message: Optional[str] = None


class JobResultResponse(BaseModel):
    """Final result when job completes."""
    job_id: str
    status: JobStatus
    output_video_url: Optional[str] = None
    output_thumbnail_url: Optional[str] = None
    duration_seconds: Optional[float] = None
    resolution: Optional[str] = None
    fps: Optional[int] = None
    processing_time_seconds: Optional[float] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ── Training schemas ──────────────────────────────────────────────────────────
class FineTuneRequest(BaseModel):
    """Request to launch a LoRA fine-tuning job."""
    run_name: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-z0-9\-]+$")
    base_model_id: str
    dataset_gcs_path: str
    lora_rank: int = Field(16, ge=4, le=128)
    lora_alpha: float = Field(32.0, gt=0)
    learning_rate: float = Field(1e-4, gt=0, lt=1.0)
    train_batch_size: int = Field(4, ge=1, le=64)
    max_train_steps: int = Field(1000, ge=100, le=50_000)
    gradient_accumulation_steps: int = Field(4, ge=1)
    mixed_precision: str = Field("bf16", pattern=r"^(fp32|fp16|bf16)$")
    use_8bit_adam: bool = True
    save_every_n_steps: int = Field(250, ge=50)
    num_gpus: int = Field(1, ge=1, le=64)
    tags: List[str] = Field(default_factory=list, max_length=10)


class FineTuneResponse(BaseModel):
    job_id: str
    run_name: str
    status: JobStatus
    wandb_run_url: Optional[str] = None
    created_at: str
