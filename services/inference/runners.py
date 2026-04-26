"""
services/inference/runners.py — Mode-specific generation functions.

Each runner is a pure function called by the Celery task.
Follows the pattern: download inputs → preprocess → infer → postprocess → upload.
"""
from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

from api.schemas.inference import GenerationRequest, VideoResolution
from services.media.pipeline import MediaPipeline
from core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_RESOLUTION_MAP = {
    VideoResolution.SD:  (512, 512),
    VideoResolution.HD:  (768, 512),
    VideoResolution.FHD: (1024, 576),
    VideoResolution.UHD: (1280, 720),
}


def _get_model(model_id: str = None):
    """Lazy model loader — cached at process level on GPU workers."""
    from models.architectures.video_dit import VideoGenerationModel
    from core.config import get_settings
    s = get_settings()
    _id = model_id or s.TEXT_TO_VIDEO_MODEL
    # In production: use a module-level LRU cache keyed on model_id + precision
    return VideoGenerationModel(
        model_id=_id,
        precision=s.DEFAULT_PRECISION,
        enable_compile=s.is_production,
    )


def _upload_outputs(video_path: str, thumb_path: str, job_id: str) -> Dict[str, str]:
    """Upload generated video and thumbnail to cloud storage, return signed URLs."""
    from services.storage.gcs_client import get_storage_client
    storage = get_storage_client()
    video_key = f"outputs/{job_id}/video.mp4"
    thumb_key = f"outputs/{job_id}/thumbnail.jpg"
    storage.upload_file(video_path, settings.STORAGE_BUCKET_PROCESSED, video_key)
    storage.upload_file(thumb_path, settings.STORAGE_BUCKET_PROCESSED, thumb_key)
    return {
        "output_video_url": storage.get_signed_url(settings.STORAGE_BUCKET_PROCESSED, video_key),
        "output_thumbnail_url": storage.get_signed_url(settings.STORAGE_BUCKET_PROCESSED, thumb_key),
    }


def run_text_to_video(request: GenerationRequest, job_id: str) -> Dict:
    """Generate a video from a text prompt using CogVideoX / SVD."""
    import torch
    media = MediaPipeline()
    model = _get_model(settings.TEXT_TO_VIDEO_MODEL)
    w, h = _RESOLUTION_MAP[request.resolution]

    generator = torch.Generator(device="cuda").manual_seed(request.seed) if request.seed else None

    output = model.generate(
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        num_frames=request.num_frames,
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
        height=h,
        width=w,
        generator=generator,
    )

    frames = media.postprocess_frames_from_model(output["frames"][0])  # batch dim 0

    with tempfile.TemporaryDirectory() as tmp:
        video_path = str(Path(tmp) / "output.mp4")
        thumb_path = str(Path(tmp) / "thumb.jpg")
        media.frames_to_video(frames, video_path, fps=request.fps)
        media.generate_thumbnail(frames, thumb_path)
        urls = _upload_outputs(video_path, thumb_path, job_id)

    return {**urls, "model": settings.TEXT_TO_VIDEO_MODEL, "num_frames": len(frames)}


def run_image_to_video(request: GenerationRequest, job_id: str) -> Dict:
    """Animate a source image using Stable Video Diffusion."""
    import torch
    from PIL import Image
    media = MediaPipeline()
    model = _get_model(settings.VIDEO_DIFFUSION_MODEL)
    w, h = _RESOLUTION_MAP[request.resolution]

    with tempfile.TemporaryDirectory() as tmp:
        img_local = str(Path(tmp) / "source.jpg")
        media.download_from_url(request.source_image_url, img_local)
        source_frame = media.load_image(img_local, target_size=(w, h))
        source_pil = Image.fromarray(source_frame)

        generator = torch.Generator(device="cuda").manual_seed(request.seed) if request.seed else None

        output = model.generate(
            image=source_pil,
            num_frames=request.num_frames,
            num_inference_steps=request.num_inference_steps,
            height=h,
            width=w,
            generator=generator,
        )
        frames = media.postprocess_frames_from_model(output["frames"][0])

        video_path = str(Path(tmp) / "output.mp4")
        thumb_path = str(Path(tmp) / "thumb.jpg")
        media.frames_to_video(frames, video_path, fps=request.fps)
        media.generate_thumbnail(frames, thumb_path)
        urls = _upload_outputs(video_path, thumb_path, job_id)

    return {**urls, "model": settings.VIDEO_DIFFUSION_MODEL, "num_frames": len(frames)}


def run_lipsync(request: GenerationRequest, job_id: str) -> Dict:
    """
    Lip-sync a source image/video to an audio track using Wav2Lip.
    Downloads source image + audio, runs Wav2Lip inference, uploads result.
    """
    media = MediaPipeline()

    with tempfile.TemporaryDirectory() as tmp:
        img_local = str(Path(tmp) / "face.jpg")
        audio_local = str(Path(tmp) / "audio.wav")
        output_path = str(Path(tmp) / "lipsync.mp4")

        media.download_from_url(request.source_image_url, img_local)
        media.download_from_url(request.source_audio_url, audio_local)

        # Wav2Lip subprocess call (model runs as separate process for isolation)
        import subprocess
        result = subprocess.run(
            [
                "python", "/opt/wav2lip/inference.py",
                "--checkpoint_path", f"{settings.MODEL_CACHE_DIR}/wav2lip_gan.pth",
                "--face", img_local,
                "--audio", audio_local,
                "--outfile", output_path,
                "--fps", str(request.fps),
                "--resize_factor", "1",
                "--nosmooth",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Wav2Lip failed: {result.stderr[-300:]}")

        # Extract frames for thumbnail
        frames = media.extract_frames(output_path, max_frames=1)
        thumb_path = str(Path(tmp) / "thumb.jpg")
        media.generate_thumbnail(frames, thumb_path)
        urls = _upload_outputs(output_path, thumb_path, job_id)

    return {**urls, "model": "wav2lip", "num_frames": request.num_frames}


def run_character_consistent(request: GenerationRequest, job_id: str) -> Dict:
    """
    Generate a video with identity-consistent character using IC-LoRA.
    Loads the specified LoRA adapter before generation.
    """
    import torch
    media = MediaPipeline()
    model = _get_model(settings.VIDEO_DIFFUSION_MODEL)
    w, h = _RESOLUTION_MAP[request.resolution]

    # Load character LoRA adapter
    if request.character_lora_id:
        adapter_path = f"{settings.LORA_ADAPTERS_PATH}/{request.character_lora_id}"
        model.load_lora_adapter(
            adapter_id=request.character_lora_id,
            adapter_path=adapter_path,
            lora_scale=0.8,
        )
        model.set_active_adapter(request.character_lora_id)
        logger.info("lora_adapter_activated", adapter_id=request.character_lora_id)

    generator = torch.Generator(device="cuda").manual_seed(request.seed) if request.seed else None

    output = model.generate(
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        num_frames=request.num_frames,
        num_inference_steps=request.num_inference_steps,
        guidance_scale=request.guidance_scale,
        height=h,
        width=w,
        generator=generator,
    )

    # Deactivate adapter after generation (allows adapter reuse across jobs)
    if request.character_lora_id:
        model.set_active_adapter(None)

    frames = media.postprocess_frames_from_model(output["frames"][0])

    with tempfile.TemporaryDirectory() as tmp:
        video_path = str(Path(tmp) / "output.mp4")
        thumb_path = str(Path(tmp) / "thumb.jpg")
        media.frames_to_video(frames, video_path, fps=request.fps)
        media.generate_thumbnail(frames, thumb_path)
        urls = _upload_outputs(video_path, thumb_path, job_id)

    return {
        **urls,
        "model": settings.VIDEO_DIFFUSION_MODEL,
        "num_frames": len(frames),
        "adapter_id": request.character_lora_id,
    }
