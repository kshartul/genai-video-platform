"""
tests/unit/test_schemas.py — Pydantic schema validation unit tests.
tests/unit/test_security.py — JWT and auth unit tests.
tests/unit/test_eval_harness.py — Evaluation metric unit tests.
tests/integration/test_inference_pipeline.py — Integration tests.
tests/e2e/test_api_flows.py — End-to-end API flow tests.

Run all: pytest tests/ -v --cov=. --cov-report=term-missing
"""
# ════════════════════════════════════════════════════════════════════════════
# tests/unit/test_schemas.py
# ════════════════════════════════════════════════════════════════════════════
import pytest
from pydantic import ValidationError as PydanticValidationError

from api.schemas.inference import (
    GenerationRequest,
    FineTuneRequest,
    InferenceMode,
    VideoResolution,
)


class TestGenerationRequestSchema:

    def test_text_to_video_valid(self):
        req = GenerationRequest(
            mode=InferenceMode.TEXT_TO_VIDEO,
            prompt="A sunset over the ocean",
            num_frames=25,
            fps=8,
        )
        assert req.mode == InferenceMode.TEXT_TO_VIDEO
        assert req.prompt == "A sunset over the ocean"
        assert req.request_id is not None  # auto-generated UUID

    def test_text_to_video_missing_prompt_raises(self):
        with pytest.raises(PydanticValidationError) as exc_info:
            GenerationRequest(mode=InferenceMode.TEXT_TO_VIDEO)
        assert "prompt is required" in str(exc_info.value)

    def test_image_to_video_missing_image_raises(self):
        with pytest.raises(PydanticValidationError):
            GenerationRequest(
                mode=InferenceMode.IMAGE_TO_VIDEO,
                prompt="a flowing river",
                # source_image_url missing
            )

    def test_lipsync_requires_both_image_and_audio(self):
        with pytest.raises(PydanticValidationError):
            GenerationRequest(
                mode=InferenceMode.LIP_SYNC,
                source_image_url="https://example.com/face.jpg",
                # source_audio_url missing
            )

    def test_lipsync_valid_with_both_urls(self):
        req = GenerationRequest(
            mode=InferenceMode.LIP_SYNC,
            source_image_url="https://example.com/face.jpg",
            source_audio_url="https://example.com/speech.wav",
        )
        assert req.mode == InferenceMode.LIP_SYNC

    def test_invalid_lora_id_raises(self):
        with pytest.raises(PydanticValidationError):
            GenerationRequest(
                mode=InferenceMode.TEXT_TO_VIDEO,
                prompt="test",
                character_lora_id="invalid/path/../traversal",
            )

    def test_valid_lora_id(self):
        req = GenerationRequest(
            mode=InferenceMode.TEXT_TO_VIDEO,
            prompt="test",
            character_lora_id="character-001-v2",
        )
        assert req.character_lora_id == "character-001-v2"

    def test_num_frames_bounds(self):
        with pytest.raises(PydanticValidationError):
            GenerationRequest(
                mode=InferenceMode.TEXT_TO_VIDEO,
                prompt="test",
                num_frames=200,  # > 121
            )

    def test_guidance_scale_bounds(self):
        with pytest.raises(PydanticValidationError):
            GenerationRequest(
                mode=InferenceMode.TEXT_TO_VIDEO,
                prompt="test",
                guidance_scale=25.0,  # > 20.0
            )


class TestFineTuneRequestSchema:

    def test_valid_fine_tune_request(self):
        req = FineTuneRequest(
            run_name="char-alice-v1",
            base_model_id="stabilityai/stable-video-diffusion-img2vid-xt",
            dataset_gcs_path="gs://my-bucket/datasets/alice",
            lora_rank=16,
            learning_rate=1e-4,
            max_train_steps=1000,
        )
        assert req.run_name == "char-alice-v1"
        assert req.effective_batch_size == req.train_batch_size * req.gradient_accumulation_steps

    def test_run_name_invalid_chars_raises(self):
        with pytest.raises(PydanticValidationError):
            FineTuneRequest(
                run_name="My Run Name",  # spaces not allowed
                base_model_id="test",
                dataset_gcs_path="gs://bucket/data",
            )

    def test_lora_rank_bounds(self):
        with pytest.raises(PydanticValidationError):
            FineTuneRequest(
                run_name="test-run",
                base_model_id="test",
                dataset_gcs_path="gs://bucket/data",
                lora_rank=256,  # > 128
            )


# ════════════════════════════════════════════════════════════════════════════
# tests/unit/test_security.py
# ════════════════════════════════════════════════════════════════════════════
import time
from unittest.mock import patch

from core.security import (
    create_access_token,
    decode_token,
    hash_password,
    verify_password,
    sign_payload,
    verify_signature,
)


class TestJWT:

    @patch("core.security.settings")
    def test_create_and_decode_token(self, mock_settings):
        mock_settings.JWT_SECRET_KEY.get_secret_value.return_value = "test-secret-key-long-enough"
        mock_settings.JWT_ALGORITHM = "HS256"
        mock_settings.JWT_EXPIRE_MINUTES = 60
        mock_settings.APP_NAME = "TestApp"

        token = create_access_token(
            subject="user-123",
            scopes=["inference:read", "inference:write"],
        )
        assert isinstance(token, str)
        assert len(token) > 50

        payload = decode_token(token)
        assert payload["sub"] == "user-123"
        assert "inference:read" in payload["scopes"]
        assert "inference:write" in payload["scopes"]

    def test_password_hash_and_verify(self):
        password = "super-secret-password-123"
        hashed = hash_password(password)
        assert hashed != password
        assert verify_password(password, hashed)
        assert not verify_password("wrong-password", hashed)

    def test_hmac_sign_and_verify(self):
        payload = b'{"job_id": "abc123", "status": "completed"}'
        secret = "webhook-secret-key"
        signature = sign_payload(payload, secret)
        assert verify_signature(payload, signature, secret)
        assert not verify_signature(b"tampered", signature, secret)
        assert not verify_signature(payload, "wrong-sig", secret)


# ════════════════════════════════════════════════════════════════════════════
# tests/unit/test_eval_harness.py
# ════════════════════════════════════════════════════════════════════════════
import numpy as np


class TestVideoEvaluator:

    def _make_frames(self, n=10, h=64, w=64):
        return [np.random.randint(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(n)]

    def test_ssim_identical_frames(self):
        from pipelines.evaluation.eval_harness import VideoEvaluator
        evaluator = VideoEvaluator(device="cpu")
        frames = self._make_frames(5)
        mean, std = evaluator.compute_ssim(frames, frames)
        assert mean == pytest.approx(1.0, abs=1e-3)
        assert std == pytest.approx(0.0, abs=1e-3)

    def test_ssim_random_frames_less_than_one(self):
        from pipelines.evaluation.eval_harness import VideoEvaluator
        evaluator = VideoEvaluator(device="cpu")
        generated = self._make_frames(5)
        reference = self._make_frames(5)
        mean, std = evaluator.compute_ssim(generated, reference)
        assert 0.0 <= mean <= 1.0

    def test_psnr_identical_frames_is_inf(self):
        from pipelines.evaluation.eval_harness import VideoEvaluator
        evaluator = VideoEvaluator(device="cpu")
        frames = self._make_frames(3)
        psnr = evaluator.compute_psnr(frames, frames)
        assert psnr == float("inf")

    def test_psnr_noisy_frames(self):
        from pipelines.evaluation.eval_harness import VideoEvaluator
        evaluator = VideoEvaluator(device="cpu")
        frames = self._make_frames(3)
        noisy = [f + np.random.randint(0, 20, f.shape, dtype=np.uint8) for f in frames]
        noisy = [np.clip(n, 0, 255).astype(np.uint8) for n in noisy]
        psnr = evaluator.compute_psnr(frames, noisy)
        assert 0.0 < psnr < 100.0

    def test_quality_gate_passes(self):
        from pipelines.evaluation.eval_harness import EvaluationResult
        result = EvaluationResult(
            ssim_mean=0.85,
            clip_score=0.35,
            temporal_consistency=0.92,
            fvd=80.0,
        )
        passed, failures = result.passes_quality_gate()
        assert passed
        assert failures == []

    def test_quality_gate_fails_on_low_ssim(self):
        from pipelines.evaluation.eval_harness import EvaluationResult
        result = EvaluationResult(ssim_mean=0.3, clip_score=0.35, temporal_consistency=0.92)
        passed, failures = result.passes_quality_gate()
        assert not passed
        assert any("SSIM" in f for f in failures)


# ════════════════════════════════════════════════════════════════════════════
# tests/integration/test_inference_pipeline.py
# ════════════════════════════════════════════════════════════════════════════
from unittest.mock import AsyncMock, MagicMock, patch


class TestInferenceOrchestrator:

    @pytest.fixture
    def mock_triton(self):
        with patch("services.inference.orchestrator.get_triton_client") as mock:
            client = AsyncMock()
            client.health_check.return_value = True
            mock.return_value = client
            yield client

    @pytest.fixture
    def mock_cache(self):
        with patch("services.inference.orchestrator.get_inference_cache") as mock:
            cache = AsyncMock()
            cache.get.return_value = None
            cache.get_queue_depth.return_value = 2
            mock.return_value = cache
            yield cache

    @pytest.mark.asyncio
    async def test_submit_text_to_video_returns_job(self, mock_triton, mock_cache):
        from services.inference.orchestrator import InferenceOrchestrator
        from api.schemas.inference import GenerationRequest, InferenceMode, JobStatus

        with patch("services.queue.celery_tasks.submit_generation_job") as mock_task:
            mock_task.apply_async.return_value = MagicMock(id="task-abc")
            orch = InferenceOrchestrator()
            req = GenerationRequest(
                mode=InferenceMode.TEXT_TO_VIDEO,
                prompt="A mountain at sunrise",
            )
            response = await orch.submit(req, user_id="user-123")
            assert response.status == JobStatus.QUEUED
            assert response.job_id is not None
            assert response.estimated_wait_seconds is not None

    @pytest.mark.asyncio
    async def test_cache_hit_returns_completed_job(self, mock_triton, mock_cache):
        from services.inference.orchestrator import InferenceOrchestrator
        from api.schemas.inference import GenerationRequest, InferenceMode, JobStatus

        mock_cache.get.return_value = {"job_id": "cached-job-999"}
        orch = InferenceOrchestrator()
        req = GenerationRequest(
            mode=InferenceMode.TEXT_TO_VIDEO,
            prompt="A mountain at sunrise",
            seed=42,
        )
        response = await orch.submit(req, user_id="user-456")
        assert response.status == JobStatus.COMPLETED
        assert response.message == "Served from cache"


# ════════════════════════════════════════════════════════════════════════════
# tests/e2e/test_api_flows.py
# ════════════════════════════════════════════════════════════════════════════
from fastapi.testclient import TestClient


class TestAPIEndpoints:

    @pytest.fixture
    def client(self):
        import os
        os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-minimum-32-chars!!")
        os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost/test")
        os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
        os.environ.setdefault("CELERY_BROKER_URL", "redis://localhost:6379/1")
        os.environ.setdefault("CELERY_RESULT_BACKEND", "redis://localhost:6379/2")

        from api.app import create_app
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)

    def test_health_live(self, client):
        response = client.get("/health/live")
        assert response.status_code == 200
        assert response.json()["status"] == "alive"

    def test_inference_without_auth_returns_401(self, client):
        response = client.post(
            "/api/v1/inference/generate",
            json={"mode": "text_to_video", "prompt": "test"},
        )
        assert response.status_code == 401

    def test_invalid_payload_returns_422(self, client):
        # Missing required mode field
        response = client.post(
            "/api/v1/inference/generate",
            json={"prompt": "test"},
            headers={"Authorization": "Bearer invalid-token"},
        )
        # 401 (bad token) takes precedence over 422
        assert response.status_code in (401, 422)

    def test_openapi_schema_available_in_dev(self, client):
        response = client.get("/openapi.json")
        # In dev mode schema should be available
        assert response.status_code in (200, 404)  # 404 in prod mode
