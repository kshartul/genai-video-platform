"""
core/config.py — Centralised settings via Pydantic BaseSettings.
All values are read from environment variables or .env file.
No secrets are ever hard-coded.
"""
from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from typing import List, Optional

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class StorageBackend(str, Enum):
    GCS = "gcs"
    S3 = "s3"


class ModelPrecision(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"
    FP8 = "fp8"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ─────────────────────────────────────────────────────────────
    APP_NAME: str = "GenAI Video Platform"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: Environment = Environment.DEVELOPMENT
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    WORKERS: int = 4

    # ── API ──────────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_PREFIX: str = "/api/v1"
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000"]
    REQUEST_TIMEOUT_SECONDS: int = 300

    # ── Auth ─────────────────────────────────────────────────────────────
    JWT_SECRET_KEY: SecretStr
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60
    OAUTH2_TOKEN_URL: str = "/api/v1/auth/token"

    # ── Database ─────────────────────────────────────────────────────────
    DATABASE_URL: SecretStr                 # postgresql+asyncpg://...
    DATABASE_POOL_SIZE: int = 20
    DATABASE_MAX_OVERFLOW: int = 10

    # ── Cache ────────────────────────────────────────────────────────────
    REDIS_URL: SecretStr                    # redis://:password@host:6379/0
    REDIS_RESULT_TTL_SECONDS: int = 3600
    CACHE_MAX_MEMORY_MB: int = 2048

    # ── Storage ──────────────────────────────────────────────────────────
    STORAGE_BACKEND: StorageBackend = StorageBackend.GCS
    STORAGE_BUCKET_RAW: str = "genai-video-raw"
    STORAGE_BUCKET_PROCESSED: str = "genai-video-processed"
    STORAGE_BUCKET_MODELS: str = "genai-video-models"
    GCP_PROJECT_ID: Optional[str] = None
    GCP_REGION: str = "us-central1"
    AWS_REGION: str = "us-east-1"

    # ── Model Serving ────────────────────────────────────────────────────
    TRITON_URL: str = "grpc://triton-server:8001"
    TRITON_HTTP_URL: str = "http://triton-server:8000"
    VLLM_URL: str = "http://vllm-server:8080"
    INFERENCE_TIMEOUT_SECONDS: int = 120
    MAX_BATCH_SIZE: int = 8
    DEFAULT_PRECISION: ModelPrecision = ModelPrecision.FP16

    # ── Model Configuration ───────────────────────────────────────────────
    VIDEO_DIFFUSION_MODEL: str = "stabilityai/stable-video-diffusion-img2vid-xt"
    TEXT_TO_VIDEO_MODEL: str = "THUDM/CogVideoX-5b"
    LIPSYNC_MODEL: str = "Rudrabha/Wav2Lip"
    LORA_ADAPTERS_PATH: str = "gs://genai-video-models/lora-adapters"
    MODEL_CACHE_DIR: str = "/model-cache"

    # ── Training ─────────────────────────────────────────────────────────
    TRAINING_GPUS_PER_NODE: int = 8
    TRAINING_NUM_NODES: int = 1
    DEEPSPEED_CONFIG_PATH: str = "configs/deepspeed_z3.json"
    MAX_TRAINING_STEPS: int = 10_000
    CHECKPOINT_EVERY_N_STEPS: int = 500

    # ── MLOps ────────────────────────────────────────────────────────────
    WANDB_API_KEY: Optional[SecretStr] = None
    WANDB_PROJECT: str = "genai-video"
    WANDB_ENTITY: Optional[str] = None
    MLFLOW_TRACKING_URI: str = "http://mlflow-server:5000"
    MLFLOW_EXPERIMENT_NAME: str = "video-generation"

    # ── Queue ────────────────────────────────────────────────────────────
    CELERY_BROKER_URL: SecretStr            # same as REDIS_URL typically
    CELERY_RESULT_BACKEND: SecretStr
    CELERY_TASK_SOFT_TIME_LIMIT: int = 600
    CELERY_TASK_HARD_TIME_LIMIT: int = 900

    # ── Rate Limiting ────────────────────────────────────────────────────
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = 60
    RATE_LIMIT_BURST: int = 20

    # ── Feature Flags ────────────────────────────────────────────────────
    ENABLE_LIPSYNC: bool = True
    ENABLE_CHARACTER_CONSISTENCY: bool = True
    ENABLE_ASYNC_INFERENCE: bool = True
    ENABLE_DRIFT_DETECTION: bool = True

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_origins(cls, v):
        if isinstance(v, str):
            return [o.strip() for o in v.split(",")]
        return v

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == Environment.PRODUCTION

    @property
    def is_development(self) -> bool:
        return self.ENVIRONMENT == Environment.DEVELOPMENT


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton — call this everywhere instead of Settings()."""
    return Settings()
