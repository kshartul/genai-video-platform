"""
services/media/pipeline.py — Video media processing pipeline.

Handles all pre/post-processing around model inference:
  - Frame extraction and resizing (OpenCV)
  - Audio extraction and resampling (librosa / ffmpeg)
  - Output video encoding (FFmpeg, H.264 / VP9)
  - Thumbnail generation
  - Watermarking
  - GCS/S3 upload with signed URL generation
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.config import get_settings
from core.exceptions import UnsupportedMediaFormatError, StorageError

logger = logging.getLogger(__name__)
settings = get_settings()

SUPPORTED_VIDEO_FORMATS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
SUPPORTED_IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_AUDIO_FORMATS = {".wav", ".mp3", ".aac", ".flac", ".m4a"}


class MediaPipeline:
    """
    Stateless media processing pipeline.
    Each method is a pure transformation: input path → output path.
    """

    # ── Frame extraction ─────────────────────────────────────────────────────

    def extract_frames(
        self,
        video_path: str,
        target_fps: int = 8,
        max_frames: int = 121,
        target_size: Tuple[int, int] = (768, 512),  # (W, H)
    ) -> List[np.ndarray]:
        """
        Extract frames from a video at the target FPS.
        Returns list of (H, W, 3) uint8 RGB arrays.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise UnsupportedMediaFormatError(f"Cannot open video: {video_path}")

        source_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        frame_interval = max(1, int(source_fps / target_fps))

        frames, frame_idx = [], 0
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if target_size:
                    frame_rgb = cv2.resize(
                        frame_rgb, target_size, interpolation=cv2.INTER_LANCZOS4
                    )
                frames.append(frame_rgb)
            frame_idx += 1

        cap.release()
        logger.info("frames_extracted", count=len(frames), source=video_path)
        return frames

    def extract_first_frame(self, video_path: str) -> np.ndarray:
        """Extract the first frame as a reference image."""
        frames = self.extract_frames(video_path, max_frames=1)
        if not frames:
            raise UnsupportedMediaFormatError(f"No frames found in {video_path}")
        return frames[0]

    def load_image(
        self, image_path: str, target_size: Tuple[int, int] = (768, 512)
    ) -> np.ndarray:
        """Load an image file as RGB numpy array."""
        suffix = Path(image_path).suffix.lower()
        if suffix not in SUPPORTED_IMAGE_FORMATS:
            raise UnsupportedMediaFormatError(f"Unsupported image format: {suffix}")
        img = cv2.imread(image_path)
        if img is None:
            raise UnsupportedMediaFormatError(f"Cannot load image: {image_path}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if target_size:
            img_rgb = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_LANCZOS4)
        return img_rgb

    # ── Audio processing ──────────────────────────────────────────────────────

    def extract_audio(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        sample_rate: int = 16000,
    ) -> str:
        """
        Extract audio track from video, resample to target SR.
        Returns path to WAV file.
        """
        if output_path is None:
            output_path = video_path.rsplit(".", 1)[0] + "_audio.wav"
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-vn",                          # no video
            "-acodec", "pcm_s16le",         # 16-bit PCM
            "-ar", str(sample_rate),        # target sample rate
            "-ac", "1",                     # mono
            output_path,
        ]
        self._run_ffmpeg(cmd)
        return output_path

    def load_audio_array(self, audio_path: str, sample_rate: int = 16000) -> np.ndarray:
        """Load audio as float32 numpy array at target sample rate."""
        try:
            import librosa
            audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
            return audio
        except ImportError:
            # Fallback to ffmpeg + scipy
            import scipy.io.wavfile as wav
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
            cmd = ["ffmpeg", "-y", "-i", audio_path, "-ar", str(sample_rate), tmp_path]
            self._run_ffmpeg(cmd)
            sr, data = wav.read(tmp_path)
            os.unlink(tmp_path)
            return data.astype(np.float32) / 32768.0

    # ── Output encoding ───────────────────────────────────────────────────────

    def frames_to_video(
        self,
        frames: List[np.ndarray],
        output_path: str,
        fps: int = 8,
        codec: str = "libx264",
        crf: int = 18,
        audio_path: Optional[str] = None,
    ) -> str:
        """
        Encode a list of RGB frames into an MP4 video.
        CRF 18 = visually lossless H.264. Use libvpx-vp9 for WebM.
        """
        if not frames:
            raise ValueError("Cannot encode empty frame list")

        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            raw_path = f.name

        writer = cv2.VideoWriter(raw_path, fourcc, fps, (w, h))
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()

        # Re-encode with FFmpeg for proper codec, CRF, and optional audio mux
        cmd = [
            "ffmpeg", "-y",
            "-i", raw_path,
        ]
        if audio_path:
            cmd += ["-i", audio_path, "-shortest"]

        cmd += [
            "-c:v", codec,
            "-crf", str(crf),
            "-preset", "fast",
            "-pix_fmt", "yuv420p",          # widest player compatibility
            "-movflags", "+faststart",       # web-optimised: moov atom at front
        ]
        if audio_path:
            cmd += ["-c:a", "aac", "-b:a", "128k"]
        cmd.append(output_path)

        self._run_ffmpeg(cmd)
        os.unlink(raw_path)
        logger.info("video_encoded", path=output_path, frames=len(frames), fps=fps)
        return output_path

    # ── Thumbnail ─────────────────────────────────────────────────────────────

    def generate_thumbnail(
        self,
        frames: List[np.ndarray],
        output_path: str,
        frame_idx: int = 0,
        size: Tuple[int, int] = (384, 216),
    ) -> str:
        """Generate a JPEG thumbnail from a specific frame."""
        frame = frames[min(frame_idx, len(frames) - 1)]
        thumb = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            size,
            interpolation=cv2.INTER_LANCZOS4,
        )
        cv2.imwrite(output_path, thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return output_path

    # ── Preprocessing for model input ─────────────────────────────────────────

    def preprocess_frames_for_model(
        self,
        frames: List[np.ndarray],
        normalise: bool = True,
    ) -> "torch.Tensor":
        """
        Convert (H, W, 3) uint8 frames to (T, 3, H, W) float32 tensor.
        Normalises to [-1, 1] if normalise=True (diffusion model convention).
        """
        import torch
        tensors = []
        for frame in frames:
            t = torch.from_numpy(frame).permute(2, 0, 1).float()
            if normalise:
                t = t / 127.5 - 1.0
            tensors.append(t)
        return torch.stack(tensors)  # (T, 3, H, W)

    def postprocess_frames_from_model(
        self, tensor: "torch.Tensor"
    ) -> List[np.ndarray]:
        """
        Convert (T, 3, H, W) float tensor back to list of uint8 RGB arrays.
        Handles both [-1, 1] and [0, 1] input ranges.
        """
        import torch
        frames = []
        # Detect range and rescale to [0, 255]
        t_min, t_max = tensor.min().item(), tensor.max().item()
        scale = 127.5 if t_min < -0.5 else 255.0
        offset = 1.0 if t_min < -0.5 else 0.0

        for i in range(tensor.shape[0]):
            frame = tensor[i].permute(1, 2, 0).cpu().numpy()
            frame = ((frame + offset) * scale).clip(0, 255).astype(np.uint8)
            frames.append(frame)
        return frames

    # ── Utility ───────────────────────────────────────────────────────────────

    @staticmethod
    def _run_ffmpeg(cmd: List[str]) -> None:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode != 0:
            logger.error("ffmpeg_error", stderr=result.stderr[-500:])
            raise RuntimeError(f"FFmpeg failed: {result.stderr[-200:]}")

    @staticmethod
    def download_from_url(url: str, local_path: str) -> str:
        """Download a file from a signed GCS/S3 URL."""
        import urllib.request
        urllib.request.urlretrieve(url, local_path)
        return local_path
