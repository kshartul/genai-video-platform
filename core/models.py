"""
core/models.py — SQLAlchemy ORM models.

Tables:
  users           — platform users with API keys
  generation_jobs — video generation job records
  lora_adapters   — registered LoRA adapter metadata
  training_runs   — fine-tuning run records
  ab_experiments  — A/B experiment definitions
  ab_assignments  — per-user experiment arm assignments
"""
from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean, DateTime, Enum, Float, ForeignKey,
    Index, Integer, JSON, String, Text, UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from core.database import Base


# ── Enums ──────────────────────────────────────────────────────────────────────
class JobStatusDB(str, enum.Enum):
    PENDING    = "pending"
    QUEUED     = "queued"
    PROCESSING = "processing"
    COMPLETED  = "completed"
    FAILED     = "failed"
    CANCELLED  = "cancelled"


class InferenceModeDB(str, enum.Enum):
    TEXT_TO_VIDEO         = "text_to_video"
    IMAGE_TO_VIDEO        = "image_to_video"
    LIP_SYNC              = "lip_sync"
    CHARACTER_CONSISTENT  = "character_consistent"


# ── Users ──────────────────────────────────────────────────────────────────────
class User(Base):
    __tablename__ = "users"

    email:          Mapped[str]           = mapped_column(String(255), unique=True, nullable=False, index=True)
    hashed_password:Mapped[str]           = mapped_column(String(255), nullable=False)
    is_active:      Mapped[bool]          = mapped_column(Boolean, default=True, nullable=False)
    is_admin:       Mapped[bool]          = mapped_column(Boolean, default=False, nullable=False)
    scopes:         Mapped[list]          = mapped_column(JSON, default=list, nullable=False)
    tier:           Mapped[str]           = mapped_column(String(32), default="free", nullable=False)
    monthly_quota:  Mapped[int]           = mapped_column(Integer, default=100, nullable=False)
    usage_this_month: Mapped[int]         = mapped_column(Integer, default=0, nullable=False)
    metadata_:      Mapped[Optional[dict]]= mapped_column("metadata", JSON, nullable=True)

    jobs:      list["GenerationJob"] = relationship("GenerationJob", back_populates="user", lazy="select")
    api_keys:  list["APIKey"]        = relationship("APIKey", back_populates="user", lazy="select")


class APIKey(Base):
    __tablename__ = "api_keys"
    __table_args__ = (Index("ix_api_keys_key_hash", "key_hash"),)

    user_id:    Mapped[str]           = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    name:       Mapped[str]           = mapped_column(String(64), nullable=False)
    key_hash:   Mapped[str]           = mapped_column(String(64), nullable=False, unique=True)
    last_used:  Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    is_active:  Mapped[bool]          = mapped_column(Boolean, default=True, nullable=False)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    user: "User" = relationship("User", back_populates="api_keys")


# ── Generation Jobs ────────────────────────────────────────────────────────────
class GenerationJob(Base):
    __tablename__ = "generation_jobs"
    __table_args__ = (
        Index("ix_jobs_user_status", "user_id", "status"),
        Index("ix_jobs_created", "created_at"),
    )

    user_id:              Mapped[str]            = mapped_column(String(36), ForeignKey("users.id"), nullable=False)
    celery_task_id:       Mapped[Optional[str]]  = mapped_column(String(36), nullable=True, index=True)
    status:               Mapped[JobStatusDB]    = mapped_column(Enum(JobStatusDB), default=JobStatusDB.PENDING, nullable=False, index=True)
    mode:                 Mapped[InferenceModeDB]= mapped_column(Enum(InferenceModeDB), nullable=False)
    prompt:               Mapped[Optional[str]]  = mapped_column(Text, nullable=True)
    request_payload:      Mapped[dict]           = mapped_column(JSON, nullable=False, default=dict)
    output_video_url:     Mapped[Optional[str]]  = mapped_column(String(1024), nullable=True)
    output_thumbnail_url: Mapped[Optional[str]]  = mapped_column(String(1024), nullable=True)
    model_id:             Mapped[Optional[str]]  = mapped_column(String(255), nullable=True)
    adapter_id:           Mapped[Optional[str]]  = mapped_column(String(128), nullable=True)
    num_frames:           Mapped[Optional[int]]  = mapped_column(Integer, nullable=True)
    fps:                  Mapped[Optional[int]]  = mapped_column(Integer, nullable=True)
    processing_time_s:    Mapped[Optional[float]]= mapped_column(Float, nullable=True)
    error_message:        Mapped[Optional[str]]  = mapped_column(Text, nullable=True)
    priority:             Mapped[int]            = mapped_column(Integer, default=1, nullable=False)
    # Evaluation metrics (filled by async eval task)
    clip_score:           Mapped[Optional[float]]= mapped_column(Float, nullable=True)
    ssim_mean:            Mapped[Optional[float]]= mapped_column(Float, nullable=True)
    temporal_consistency: Mapped[Optional[float]]= mapped_column(Float, nullable=True)
    completed_at:         Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    metadata_:            Mapped[Optional[dict]] = mapped_column("metadata", JSON, nullable=True)

    user: "User" = relationship("User", back_populates="jobs")


# ── LoRA Adapters ──────────────────────────────────────────────────────────────
class LoRAAdapter(Base):
    __tablename__ = "lora_adapters"

    name:          Mapped[str]           = mapped_column(String(128), nullable=False, unique=True, index=True)
    display_name:  Mapped[str]           = mapped_column(String(255), nullable=False)
    description:   Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    base_model_id: Mapped[str]           = mapped_column(String(255), nullable=False)
    storage_path:  Mapped[str]           = mapped_column(String(1024), nullable=False)
    lora_rank:     Mapped[int]           = mapped_column(Integer, nullable=False)
    lora_alpha:    Mapped[float]         = mapped_column(Float, nullable=False)
    training_run_id: Mapped[Optional[str]] = mapped_column(String(36), ForeignKey("training_runs.id"), nullable=True)
    is_public:     Mapped[bool]          = mapped_column(Boolean, default=False, nullable=False)
    is_active:     Mapped[bool]          = mapped_column(Boolean, default=True, nullable=False)
    owner_id:      Mapped[str]           = mapped_column(String(36), ForeignKey("users.id"), nullable=False)
    tags:          Mapped[list]          = mapped_column(JSON, default=list, nullable=False)
    eval_metrics:  Mapped[Optional[dict]]= mapped_column(JSON, nullable=True)
    version:       Mapped[str]           = mapped_column(String(32), default="1.0.0", nullable=False)


# ── Training Runs ──────────────────────────────────────────────────────────────
class TrainingRun(Base):
    __tablename__ = "training_runs"
    __table_args__ = (Index("ix_training_runs_user_status", "user_id", "status"),)

    user_id:         Mapped[str]           = mapped_column(String(36), ForeignKey("users.id"), nullable=False)
    run_name:        Mapped[str]           = mapped_column(String(128), nullable=False, index=True)
    status:          Mapped[JobStatusDB]   = mapped_column(Enum(JobStatusDB), default=JobStatusDB.PENDING, nullable=False)
    base_model_id:   Mapped[str]           = mapped_column(String(255), nullable=False)
    dataset_path:    Mapped[str]           = mapped_column(String(1024), nullable=False)
    config:          Mapped[dict]          = mapped_column(JSON, nullable=False, default=dict)
    wandb_run_url:   Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    mlflow_run_id:   Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    final_loss:      Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    steps_completed: Mapped[int]           = mapped_column(Integer, default=0, nullable=False)
    output_adapter_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    error_message:   Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    completed_at:    Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


# ── A/B Experiments ────────────────────────────────────────────────────────────
class ABExperiment(Base):
    __tablename__ = "ab_experiments"

    name:          Mapped[str]           = mapped_column(String(128), nullable=False, unique=True, index=True)
    description:   Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_active:     Mapped[bool]          = mapped_column(Boolean, default=True, nullable=False)
    traffic_split: Mapped[dict]          = mapped_column(JSON, nullable=False)  # {"control": 0.5, "treatment": 0.5}
    arms:          Mapped[dict]          = mapped_column(JSON, nullable=False)  # arm configs
    primary_metric:Mapped[str]           = mapped_column(String(64), nullable=False)
    min_sample_size: Mapped[int]         = mapped_column(Integer, default=100, nullable=False)
    started_at:    Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at:      Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class ABAssignment(Base):
    __tablename__ = "ab_assignments"
    __table_args__ = (
        UniqueConstraint("experiment_id", "user_id", name="uq_experiment_user"),
        Index("ix_ab_assignments_experiment", "experiment_id"),
    )

    experiment_id: Mapped[str] = mapped_column(String(36), ForeignKey("ab_experiments.id"), nullable=False)
    user_id:       Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False)
    arm:           Mapped[str] = mapped_column(String(64), nullable=False)
    assigned_at:   Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
