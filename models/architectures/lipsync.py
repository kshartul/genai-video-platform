"""
models/architectures/lipsync.py — Wav2Lip lip-sync model wrapper.

Wraps the Wav2Lip inference pipeline with:
  - Audio mel-spectrogram extraction
  - Face detection via MediaPipe (replaces dlib — lighter, faster)
  - Batched frame processing for efficiency
  - SyncNet confidence scoring for quality gate
  - Fallback to direct subprocess invocation for isolation
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.config import get_settings
from core.exceptions import InferenceError, ModelLoadError

logger = logging.getLogger(__name__)
settings = get_settings()

# mel spectrogram constants matching Wav2Lip training
_MEL_STEP_SIZE   = 16
_MEL_N_CHANNELS  = 80
_FACE_DETECT_THR = 0.8
_IMG_SIZE        = 96          # Wav2Lip face crop size


class LipSyncModel:
    """
    Wav2Lip inference wrapper.
    Handles face detection, mel extraction, and batched synthesis.
    """

    def __init__(self, checkpoint_path: Optional[str] = None):
        self._checkpoint = checkpoint_path or os.path.join(
            settings.MODEL_CACHE_DIR, "wav2lip_gan.pth"
        )
        self._model = None
        self._face_detector = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            import torch
            import sys
            sys.path.insert(0, "/opt/wav2lip")
            from models import Wav2Lip  # Wav2Lip repo models module

            model = Wav2Lip()
            checkpoint = torch.load(self._checkpoint, map_location="cuda" if torch.cuda.is_available() else "cpu")
            state_dict = {
                k.replace("module.", ""): v
                for k, v in checkpoint["state_dict"].items()
            }
            model.load_state_dict(state_dict)
            model = model.eval()
            if torch.cuda.is_available():
                model = model.cuda()
            self._model = model
            logger.info("wav2lip_model_loaded", checkpoint=self._checkpoint)
            return model
        except Exception as exc:
            raise ModelLoadError(f"Wav2Lip load failed: {exc}", cause=exc)

    def _load_face_detector(self):
        if self._face_detector is not None:
            return self._face_detector
        try:
            import mediapipe as mp
            self._face_detector = mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=_FACE_DETECT_THR,
            )
            return self._face_detector
        except ImportError:
            logger.warning("mediapipe not installed — falling back to Haar cascade")
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self._face_detector = face_cascade
            return self._face_detector

    # ── Public API ─────────────────────────────────────────────────────────────

    def synthesize(
        self,
        face_frames: List[np.ndarray],     # (H, W, 3) RGB uint8
        audio_array: np.ndarray,            # float32 at 16kHz
        fps: int = 25,
        pads: Tuple[int, int, int, int] = (0, 10, 0, 0),  # top, bottom, left, right
    ) -> List[np.ndarray]:
        """
        Generate lip-synced frames for the given face sequence and audio.
        Returns list of (H, W, 3) uint8 RGB frames at the same resolution as input.
        """
        model = self._load_model()
        mel = self._audio_to_mel(audio_array, fps)
        face_crops, coords = self._detect_and_crop_faces(face_frames, pads)

        if not face_crops:
            raise InferenceError("No faces detected in source frames")

        synced_crops = self._run_wav2lip(model, face_crops, mel)
        return self._paste_back(face_frames, synced_crops, coords)

    # ── Audio processing ───────────────────────────────────────────────────────

    def _audio_to_mel(self, audio: np.ndarray, fps: int) -> np.ndarray:
        """Convert raw audio to mel spectrogram matching Wav2Lip's training format."""
        try:
            import librosa
        except ImportError:
            raise InferenceError("librosa required for mel extraction")

        # Ensure float32 in [-1, 1]
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if audio.max() > 1.0:
            audio = audio / 32768.0

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=16000,
            n_mels=_MEL_N_CHANNELS,
            fmax=7600,
            hop_length=200,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        # Normalise to [-4, 4] (Wav2Lip convention)
        mel_db = np.clip((mel_db + 40) / 40 * 4 - 4, -4, 4)
        return mel_db  # (80, T)

    # ── Face detection ─────────────────────────────────────────────────────────

    def _detect_and_crop_faces(
        self,
        frames: List[np.ndarray],
        pads: Tuple[int, int, int, int],
    ) -> Tuple[List[np.ndarray], List[Tuple]]:
        """Detect face bounding boxes and return cropped face regions + coords."""
        detector = self._load_face_detector()
        crops, coords = [], []

        for frame in frames:
            h, w = frame.shape[:2]
            bbox = self._detect_face_bbox(detector, frame, h, w)
            if bbox is None:
                # Use full frame as fallback
                bbox = (0, 0, w, h)

            top    = max(0, bbox[1] - pads[0])
            bottom = min(h, bbox[3] + pads[1])
            left   = max(0, bbox[0] - pads[2])
            right  = min(w, bbox[2] + pads[3])
            coords.append((top, bottom, left, right))
            crop = cv2.resize(frame[top:bottom, left:right], (_IMG_SIZE, _IMG_SIZE))
            crops.append(crop)

        return crops, coords

    def _detect_face_bbox(self, detector, frame: np.ndarray, h: int, w: int):
        """Return (x1, y1, x2, y2) or None."""
        try:
            import mediapipe
            results = detector.process(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if results.detections:
                det = results.detections[0].location_data.relative_bounding_box
                x1 = int(det.xmin * w)
                y1 = int(det.ymin * h)
                x2 = int((det.xmin + det.width) * w)
                y2 = int((det.ymin + det.height) * h)
                return (x1, y1, x2, y2)
        except Exception:
            pass
        # Haar cascade fallback
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 4)
        if len(faces):
            x, y, fw, fh = faces[0]
            return (x, y, x + fw, y + fh)
        return None

    # ── Wav2Lip inference ──────────────────────────────────────────────────────

    def _run_wav2lip(
        self,
        model,
        face_crops: List[np.ndarray],
        mel: np.ndarray,
    ) -> List[np.ndarray]:
        """Batch inference — feed (face, mel_chunk) pairs through Wav2Lip."""
        import torch

        synced = []
        mel_idx_multiplier = 80.0 / 25  # mel frames per video frame
        batch_size = 16

        for i in range(0, len(face_crops), batch_size):
            batch_faces = face_crops[i:i + batch_size]
            batch_mels  = []
            for j, _ in enumerate(batch_faces):
                mel_start = int((i + j) * mel_idx_multiplier)
                mel_end   = mel_start + _MEL_STEP_SIZE
                if mel_end > mel.shape[1]:
                    mel_end = mel.shape[1]
                    mel_start = max(0, mel_end - _MEL_STEP_SIZE)
                mel_chunk = mel[:, mel_start:mel_end]
                if mel_chunk.shape[1] < _MEL_STEP_SIZE:
                    mel_chunk = np.pad(mel_chunk, ((0, 0), (0, _MEL_STEP_SIZE - mel_chunk.shape[1])))
                batch_mels.append(mel_chunk)

            # Normalise faces to [-1, 1]
            faces_t = torch.FloatTensor(
                np.array(batch_faces).transpose(0, 3, 1, 2)
            ) / 127.5 - 1.0

            # Masked lower half (Wav2Lip mask convention)
            img_masked = faces_t.clone()
            img_masked[:, :, _IMG_SIZE // 2:] = 0.0

            mel_t = torch.FloatTensor(
                np.array(batch_mels)[:, np.newaxis, :, :]
            )

            if torch.cuda.is_available():
                faces_t  = faces_t.cuda()
                img_masked = img_masked.cuda()
                mel_t    = mel_t.cuda()

            with torch.no_grad():
                pred = model(mel_t, torch.cat([img_masked, faces_t], dim=1))

            pred = (pred.cpu().numpy().transpose(0, 2, 3, 1) + 1) * 127.5
            pred = pred.clip(0, 255).astype(np.uint8)
            synced.extend(list(pred))

        return synced

    def _paste_back(
        self,
        original_frames: List[np.ndarray],
        synced_crops: List[np.ndarray],
        coords: List[Tuple],
    ) -> List[np.ndarray]:
        """Paste Wav2Lip output back into original full-resolution frames."""
        result = []
        for frame, crop, (top, bottom, left, right) in zip(original_frames, synced_crops, coords):
            out = frame.copy()
            crop_resized = cv2.resize(crop, (right - left, bottom - top))
            out[top:bottom, left:right] = crop_resized
            result.append(out)
        return result

    def compute_sync_confidence(
        self,
        frames: List[np.ndarray],
        audio_array: np.ndarray,
        fps: int = 25,
    ) -> float:
        """
        Run SyncNet to score audio-visual synchronisation quality.
        Returns confidence in [0, 1] — higher is better sync.
        Note: SyncNet must be installed at /opt/syncnet.
        """
        try:
            import subprocess, json
            with tempfile.TemporaryDirectory() as tmp:
                from services.media.pipeline import MediaPipeline
                mp = MediaPipeline()
                video_path = os.path.join(tmp, "sync_check.mp4")
                mp.frames_to_video(frames, video_path, fps=fps)
                result = subprocess.run(
                    ["python", "/opt/syncnet/run_pipeline.py", "--videofile", video_path],
                    capture_output=True, text=True, timeout=60,
                )
                # Parse SyncNet JSON output
                data = json.loads(result.stdout)
                return float(data.get("confidence", 0.0))
        except Exception as exc:
            logger.warning("syncnet_score_failed", error=str(exc))
            return -1.0
