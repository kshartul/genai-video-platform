"""
pipelines/evaluation/eval_harness.py — Automated evaluation of generated videos.

Metrics:
  - FVD  (Fréchet Video Distance)  — overall video quality vs reference distribution
  - SSIM (Structural Similarity)   — per-frame structural fidelity
  - CLIP Score                     — text-to-video semantic alignment
  - PSNR (Peak Signal-to-Noise)    — pixel-level reconstruction quality
  - Temporal Consistency           — CLIP cosine similarity between consecutive frames
  - Lip Sync Confidence            — Wav2Lip sync confidence for audio-driven videos
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    fvd: Optional[float] = None
    ssim_mean: Optional[float] = None
    ssim_std: Optional[float] = None
    clip_score: Optional[float] = None
    psnr_mean: Optional[float] = None
    temporal_consistency: Optional[float] = None
    lipsync_confidence: Optional[float] = None
    num_frames_evaluated: int = 0
    metadata: Dict = None

    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    def passes_quality_gate(
        self,
        min_ssim: float = 0.6,
        min_clip: float = 0.25,
        max_fvd: float = 150.0,
        min_temporal: float = 0.85,
    ) -> Tuple[bool, List[str]]:
        """Returns (passed, list_of_failures) for CI quality gating."""
        failures = []
        if self.ssim_mean is not None and self.ssim_mean < min_ssim:
            failures.append(f"SSIM {self.ssim_mean:.3f} < threshold {min_ssim}")
        if self.clip_score is not None and self.clip_score < min_clip:
            failures.append(f"CLIP score {self.clip_score:.3f} < threshold {min_clip}")
        if self.fvd is not None and self.fvd > max_fvd:
            failures.append(f"FVD {self.fvd:.1f} > threshold {max_fvd}")
        if self.temporal_consistency is not None and self.temporal_consistency < min_temporal:
            failures.append(f"Temporal consistency {self.temporal_consistency:.3f} < {min_temporal}")
        return len(failures) == 0, failures


class VideoEvaluator:
    """
    Stateless evaluator. Instantiate once per evaluation run.
    All metric computation is device-aware (CPU fallback for CI).
    """

    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        clip_model_id: str = "openai/clip-vit-base-patch32",
    ):
        self.device = torch.device(device)
        self._clip_model = None
        self._clip_processor = None
        self._clip_model_id = clip_model_id

    def _load_clip(self):
        if self._clip_model is None:
            from transformers import CLIPModel, CLIPProcessor
            self._clip_model = CLIPModel.from_pretrained(self._clip_model_id).to(self.device)
            self._clip_processor = CLIPProcessor.from_pretrained(self._clip_model_id)
        return self._clip_model, self._clip_processor

    @torch.inference_mode()
    def compute_clip_score(
        self, frames: List[np.ndarray], prompt: str
    ) -> float:
        """
        Compute mean CLIP similarity between frames and text prompt.
        Higher = better semantic alignment.
        """
        model, processor = self._load_clip()
        pil_frames = [Image.fromarray(f) for f in frames[:8]]  # sample 8 frames
        inputs = processor(
            text=[prompt],
            images=pil_frames,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        outputs = model(**inputs)
        # cosine similarity between image and text features
        image_features = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        text_features = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        scores = (image_features @ text_features.T).squeeze(-1)
        return float(scores.mean().cpu())

    @torch.inference_mode()
    def compute_temporal_consistency(
        self, frames: List[np.ndarray]
    ) -> float:
        """
        CLIP cosine similarity between consecutive frames.
        High values indicate smooth, consistent motion.
        """
        if len(frames) < 2:
            return 1.0
        model, processor = self._load_clip()
        pil_frames = [Image.fromarray(f) for f in frames]
        inputs = processor(images=pil_frames, return_tensors="pt").to(self.device)
        with torch.no_grad():
            features = model.get_image_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        sims = (features[:-1] * features[1:]).sum(dim=-1)
        return float(sims.mean().cpu())

    def compute_ssim(
        self, generated_frames: List[np.ndarray], reference_frames: List[np.ndarray]
    ) -> Tuple[float, float]:
        """SSIM mean and std across frame pairs."""
        try:
            from skimage.metrics import structural_similarity as ssim
        except ImportError:
            logger.warning("scikit-image not installed — skipping SSIM")
            return 0.0, 0.0

        scores = []
        for gen, ref in zip(generated_frames, reference_frames):
            if gen.shape != ref.shape:
                continue
            score = ssim(gen, ref, channel_axis=-1, data_range=255)
            scores.append(score)
        if not scores:
            return 0.0, 0.0
        return float(np.mean(scores)), float(np.std(scores))

    def compute_psnr(
        self, generated_frames: List[np.ndarray], reference_frames: List[np.ndarray]
    ) -> float:
        """Mean PSNR (dB) across frame pairs."""
        scores = []
        for gen, ref in zip(generated_frames, reference_frames):
            if gen.shape != ref.shape:
                continue
            mse = np.mean((gen.astype(np.float32) - ref.astype(np.float32)) ** 2)
            if mse == 0:
                scores.append(float("inf"))
                continue
            scores.append(20 * np.log10(255.0 / np.sqrt(mse)))
        return float(np.mean(scores)) if scores else 0.0

    def compute_fvd(
        self,
        generated_videos: List[np.ndarray],  # list of (T, H, W, C) arrays
        reference_videos: List[np.ndarray],
    ) -> float:
        """
        Fréchet Video Distance via I3D features.
        Requires torch_fidelity or pytorch-fid-video.
        """
        try:
            from pytorch_fid_video import FrechetVideoDistance
            fvd_metric = FrechetVideoDistance(device=self.device)
            score = fvd_metric.compute(generated_videos, reference_videos)
            return float(score)
        except ImportError:
            logger.warning("pytorch-fid-video not installed — FVD skipped")
            return -1.0

    def evaluate(
        self,
        generated_frames: List[np.ndarray],
        prompt: Optional[str] = None,
        reference_frames: Optional[List[np.ndarray]] = None,
        reference_videos: Optional[List[np.ndarray]] = None,
    ) -> EvaluationResult:
        """Run full evaluation suite and return structured results."""
        result = EvaluationResult(num_frames_evaluated=len(generated_frames))

        if prompt:
            logger.debug("computing_clip_score")
            result.clip_score = self.compute_clip_score(generated_frames, prompt)

        if len(generated_frames) > 1:
            logger.debug("computing_temporal_consistency")
            result.temporal_consistency = self.compute_temporal_consistency(generated_frames)

        if reference_frames:
            logger.debug("computing_ssim_psnr")
            result.ssim_mean, result.ssim_std = self.compute_ssim(
                generated_frames, reference_frames
            )
            result.psnr_mean = self.compute_psnr(generated_frames, reference_frames)

        if reference_videos:
            logger.debug("computing_fvd")
            result.fvd = self.compute_fvd(
                [np.stack(generated_frames)], reference_videos
            )

        return result
