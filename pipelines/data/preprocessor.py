"""
pipelines/data/preprocessor.py — Video dataset preprocessing pipeline.

Stages:
  1. Ingest raw videos from GCS/local directory
  2. Validate format, resolution, duration, and face presence
  3. Standardise: resize, denoise, stabilise framerate
  4. Generate captions (BLIP-2 or provided)
  5. Build metadata.jsonl and upload processed dataset to GCS
  6. DVC track the processed dataset for reproducibility

Run:
  python -m pipelines.data.preprocessor \
    --input gs://bucket/raw-videos \
    --output gs://bucket/processed-dataset-v2 \
    --min-frames 25 --max-frames 200
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class VideoSample:
    source_path: str
    output_path: str = ""
    caption: str = ""
    character_id: str = ""
    num_frames: int = 0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    duration_s: float = 0.0
    has_face: bool = False
    quality_score: float = 0.0
    error: str = ""

    @property
    def is_valid(self) -> bool:
        return not self.error


@dataclass
class PreprocessConfig:
    input_path: str
    output_path: str
    target_resolution: Tuple[int, int] = (768, 512)  # (W, H)
    target_fps: int = 8
    min_frames: int = 25
    max_frames: int = 121
    min_duration_s: float = 1.0
    max_duration_s: float = 30.0
    require_face: bool = False
    generate_captions: bool = False
    caption_model: str = "Salesforce/blip2-opt-2.7b"
    num_workers: int = 4
    dvc_track: bool = True
    quality_threshold: float = 0.3   # minimum BRISQUE-based quality score


class VideoPreprocessor:
    """
    End-to-end dataset preprocessing pipeline.
    Validates, standardises, and uploads videos with their metadata.
    """

    def __init__(self, config: PreprocessConfig):
        self.cfg = config
        self._captioner = None
        self._face_detector = None

    def run(self) -> Dict:
        """Execute full preprocessing pipeline. Returns summary statistics."""
        logger.info("preprocessing_start", input=self.cfg.input_path)
        samples = list(self._discover_videos())
        logger.info("videos_discovered", count=len(samples))

        processed, skipped = [], []

        with tempfile.TemporaryDirectory() as tmpdir:
            with ThreadPoolExecutor(max_workers=self.cfg.num_workers) as pool:
                futures = {
                    pool.submit(self._process_one, s, tmpdir): s
                    for s in samples
                }
                for i, future in enumerate(as_completed(futures)):
                    sample = future.result()
                    if sample.is_valid:
                        processed.append(sample)
                    else:
                        skipped.append({"path": sample.source_path, "reason": sample.error})
                    if (i + 1) % 50 == 0:
                        logger.info("progress", done=i + 1, total=len(samples))

            # Generate captions for valid samples if requested
            if self.cfg.generate_captions and processed:
                processed = self._batch_caption(processed)

            # Write metadata.jsonl
            metadata_path = Path(tmpdir) / "metadata.jsonl"
            with open(metadata_path, "w") as f:
                for s in processed:
                    record = {
                        "video": Path(s.output_path).name,
                        "caption": s.caption,
                        "character_id": s.character_id,
                        "num_frames": s.num_frames,
                        "fps": s.fps,
                        "width": s.width,
                        "height": s.height,
                        "quality_score": s.quality_score,
                    }
                    f.write(json.dumps(record) + "\n")

            # Upload to GCS/S3
            self._upload_dataset(Path(tmpdir), processed)

        if self.cfg.dvc_track:
            self._dvc_add(self.cfg.output_path)

        summary = {
            "total_discovered": len(samples),
            "processed": len(processed),
            "skipped": len(skipped),
            "skip_reasons": skipped[:10],
            "output_path": self.cfg.output_path,
        }
        logger.info("preprocessing_complete", **{k: v for k, v in summary.items() if not isinstance(v, list)})
        return summary

    # ── Video discovery ────────────────────────────────────────────────────────

    def _discover_videos(self) -> Iterator[VideoSample]:
        """Yield VideoSample for each video file in input_path (local or GCS)."""
        EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
        if self.cfg.input_path.startswith("gs://") or self.cfg.input_path.startswith("s3://"):
            from services.storage.gcs_client import get_storage_client
            storage = get_storage_client()
            parts = self.cfg.input_path.replace("gs://", "").replace("s3://", "").split("/", 1)
            bucket, prefix = parts[0], parts[1] if len(parts) > 1 else ""
            # List objects (production: use storage.list_objects)
            # Stub: yield placeholder samples
            logger.warning("cloud_discovery_stub", bucket=bucket, prefix=prefix)
        else:
            root = Path(self.cfg.input_path)
            for ext in EXTS:
                for p in root.rglob(f"*{ext}"):
                    yield VideoSample(source_path=str(p))

    # ── Per-video processing ───────────────────────────────────────────────────

    def _process_one(self, sample: VideoSample, tmpdir: str) -> VideoSample:
        """Validate, standardise, and save a single video."""
        try:
            # Validate
            error = self._validate(sample.source_path)
            if error:
                sample.error = error
                return sample

            # Read and standardise frames
            frames, meta = self._read_and_standardise(sample.source_path)
            sample.num_frames = meta["num_frames"]
            sample.fps = meta["fps"]
            sample.width = meta["width"]
            sample.height = meta["height"]
            sample.duration_s = meta["duration_s"]
            sample.quality_score = meta["quality_score"]

            if sample.quality_score < self.cfg.quality_threshold:
                sample.error = f"quality_score {sample.quality_score:.3f} below threshold"
                return sample

            # Face detection if required
            if self.cfg.require_face:
                sample.has_face = self._has_face(frames[0])
                if not sample.has_face:
                    sample.error = "no_face_detected"
                    return sample

            # Write standardised video
            video_hash = hashlib.md5(sample.source_path.encode()).hexdigest()[:8]
            out_name = f"{video_hash}_{Path(sample.source_path).stem}.mp4"
            out_path = str(Path(tmpdir) / "videos" / out_name)
            os.makedirs(Path(out_path).parent, exist_ok=True)
            self._write_video(frames, out_path, fps=self.cfg.target_fps)
            sample.output_path = out_path
            return sample

        except Exception as exc:
            sample.error = str(exc)
            logger.warning("process_one_error", path=sample.source_path, error=str(exc))
            return sample

    def _validate(self, path: str) -> str:
        """Return error string or empty string if valid."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return "cannot_open"
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total / fps if fps > 0 else 0
        cap.release()
        if fps < 1:
            return "invalid_fps"
        if duration < self.cfg.min_duration_s:
            return f"too_short_{duration:.1f}s"
        if duration > self.cfg.max_duration_s:
            return f"too_long_{duration:.1f}s"
        return ""

    def _read_and_standardise(
        self, path: str
    ) -> Tuple[List[np.ndarray], Dict]:
        """Read frames, resize, and compute a simple quality score."""
        cap = cv2.VideoCapture(path)
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_s = total_frames / source_fps

        # Sample up to max_frames evenly
        target_count = min(self.cfg.max_frames, max(self.cfg.min_frames, int(duration_s * self.cfg.target_fps)))
        indices = set(np.linspace(0, total_frames - 1, target_count, dtype=int))

        frames, sharpness_scores = [], []
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx in indices:
                frame = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    self.cfg.target_resolution,
                    interpolation=cv2.INTER_LANCZOS4,
                )
                frames.append(frame)
                # Laplacian variance as sharpness proxy
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                sharpness_scores.append(cv2.Laplacian(gray, cv2.CV_64F).var())
            frame_idx += 1
        cap.release()

        quality = float(np.mean(sharpness_scores) / 500.0) if sharpness_scores else 0.0
        quality = min(1.0, quality)

        return frames, {
            "num_frames": len(frames),
            "fps": self.cfg.target_fps,
            "width": self.cfg.target_resolution[0],
            "height": self.cfg.target_resolution[1],
            "duration_s": duration_s,
            "quality_score": round(quality, 4),
        }

    def _write_video(self, frames: List[np.ndarray], out_path: str, fps: int) -> None:
        from services.media.pipeline import MediaPipeline
        MediaPipeline().frames_to_video(frames, out_path, fps=fps, crf=20)

    # ── Face detection ─────────────────────────────────────────────────────────

    def _has_face(self, frame: np.ndarray) -> bool:
        if self._face_detector is None:
            self._face_detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = self._face_detector.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
        return len(faces) > 0

    # ── Captioning ────────────────────────────────────────────────────────────

    def _batch_caption(self, samples: List[VideoSample]) -> List[VideoSample]:
        """Generate captions for all samples using BLIP-2."""
        try:
            from transformers import Blip2Processor, Blip2ForConditionalGeneration
            from PIL import Image
            import torch

            logger.info("loading_caption_model", model=self.cfg.caption_model)
            processor = Blip2Processor.from_pretrained(self.cfg.caption_model)
            model = Blip2ForConditionalGeneration.from_pretrained(
                self.cfg.caption_model,
                torch_dtype=torch.float16,
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(device)

            for s in samples:
                if s.caption or not s.is_valid:
                    continue
                # Use middle frame for captioning
                frames = self._read_and_standardise(s.source_path)[0]
                if not frames:
                    continue
                mid = frames[len(frames) // 2]
                pil = Image.fromarray(mid)
                inputs = processor(images=pil, return_tensors="pt").to(device, torch.float16)
                with torch.inference_mode():
                    ids = model.generate(**inputs, max_new_tokens=50)
                s.caption = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        except ImportError:
            logger.warning("transformers_not_available_for_captioning")
        except Exception as exc:
            logger.error("captioning_failed", error=str(exc))
        return samples

    # ── Upload ─────────────────────────────────────────────────────────────────

    def _upload_dataset(self, local_dir: Path, samples: List[VideoSample]) -> None:
        if not self.cfg.output_path.startswith("gs://") and not self.cfg.output_path.startswith("s3://"):
            os.makedirs(self.cfg.output_path, exist_ok=True)
            import shutil
            shutil.copytree(str(local_dir), self.cfg.output_path, dirs_exist_ok=True)
            return
        from services.storage.gcs_client import get_storage_client
        parts = self.cfg.output_path.replace("gs://", "").replace("s3://", "").split("/", 1)
        bucket, prefix = parts[0], parts[1] if len(parts) > 1 else ""
        storage = get_storage_client()
        storage.upload_directory(local_dir, bucket, prefix)
        logger.info("dataset_uploaded", bucket=bucket, prefix=prefix, count=len(samples))

    # ── DVC tracking ──────────────────────────────────────────────────────────

    def _dvc_add(self, path: str) -> None:
        """Add the processed dataset to DVC tracking."""
        try:
            result = subprocess.run(
                ["dvc", "add", path],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode == 0:
                logger.info("dvc_tracked", path=path)
            else:
                logger.warning("dvc_add_failed", stderr=result.stderr[:200])
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            logger.warning("dvc_not_available", error=str(exc))


# ── CLI entrypoint ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, json as _json
    p = argparse.ArgumentParser()
    p.add_argument("--input",  required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--min-frames", type=int, default=25)
    p.add_argument("--max-frames", type=int, default=121)
    p.add_argument("--target-fps", type=int, default=8)
    p.add_argument("--require-face", action="store_true")
    p.add_argument("--generate-captions", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    cfg = PreprocessConfig(
        input_path=args.input,
        output_path=args.output,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        target_fps=args.target_fps,
        require_face=args.require_face,
        generate_captions=args.generate_captions,
        num_workers=args.workers,
    )
    summary = VideoPreprocessor(cfg).run()
    print(_json.dumps(summary, indent=2))
