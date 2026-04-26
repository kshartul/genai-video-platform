"""
core/exceptions.py — Typed exception hierarchy for the platform.
All domain exceptions inherit from PlatformError for unified handling.
"""
from __future__ import annotations

from typing import Any, Dict, Optional


class PlatformError(Exception):
    """Base exception. Carries an HTTP status code and structured detail."""
    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(
        self,
        message: str,
        detail: Optional[Dict[str, Any]] = None,
        cause: Optional[Exception] = None,
    ):
        super().__init__(message)
        self.message = message
        self.detail = detail or {}
        self.cause = cause

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            **self.detail,
        }


# ── Auth ─────────────────────────────────────────────────────────────────────
class AuthenticationError(PlatformError):
    status_code = 401
    error_code = "AUTHENTICATION_FAILED"


class AuthorisationError(PlatformError):
    status_code = 403
    error_code = "AUTHORISATION_FAILED"


# ── Validation ───────────────────────────────────────────────────────────────
class ValidationError(PlatformError):
    status_code = 422
    error_code = "VALIDATION_ERROR"


class UnsupportedMediaFormatError(ValidationError):
    error_code = "UNSUPPORTED_MEDIA_FORMAT"


# ── Resources ────────────────────────────────────────────────────────────────
class NotFoundError(PlatformError):
    status_code = 404
    error_code = "NOT_FOUND"


class ModelNotFoundError(NotFoundError):
    error_code = "MODEL_NOT_FOUND"


class JobNotFoundError(NotFoundError):
    error_code = "JOB_NOT_FOUND"


# ── Capacity ─────────────────────────────────────────────────────────────────
class CapacityError(PlatformError):
    status_code = 503
    error_code = "CAPACITY_UNAVAILABLE"


class GPUOOMError(CapacityError):
    error_code = "GPU_OUT_OF_MEMORY"


class RateLimitError(PlatformError):
    status_code = 429
    error_code = "RATE_LIMIT_EXCEEDED"


# ── Inference ────────────────────────────────────────────────────────────────
class InferenceError(PlatformError):
    status_code = 500
    error_code = "INFERENCE_FAILED"


class InferenceTimeoutError(InferenceError):
    status_code = 504
    error_code = "INFERENCE_TIMEOUT"


class ModelLoadError(InferenceError):
    error_code = "MODEL_LOAD_FAILED"


# ── Training ─────────────────────────────────────────────────────────────────
class TrainingError(PlatformError):
    status_code = 500
    error_code = "TRAINING_FAILED"


class TrainingJobAlreadyRunningError(TrainingError):
    status_code = 409
    error_code = "TRAINING_JOB_ALREADY_RUNNING"


# ── Storage ──────────────────────────────────────────────────────────────────
class StorageError(PlatformError):
    status_code = 500
    error_code = "STORAGE_ERROR"


class AssetUploadError(StorageError):
    error_code = "ASSET_UPLOAD_FAILED"
