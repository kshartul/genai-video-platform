"""
models/architectures/video_dit.py — Video Diffusion Transformer (DiT) wrapper.

Wraps CogVideoX / Stable Video Diffusion with:
  - Dynamic LoRA adapter injection (IC-LoRA for character consistency)
  - Mixed-precision (BF16 / FP8) for GPU efficiency
  - Gradient checkpointing for memory-efficient fine-tuning
  - torch.compile() for 20-40% inference speedup on PyTorch 2.x
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from diffusers import CogVideoXPipeline, StableVideoDiffusionPipeline
from diffusers.models.attention_processor import AttnProcessor2_0
from peft import PeftModel, LoraConfig, get_peft_model, TaskType
from transformers import CLIPTextModel, CLIPTokenizer

from core.config import get_settings, ModelPrecision
from core.exceptions import ModelLoadError, InferenceError

logger = logging.getLogger(__name__)
settings = get_settings()


_PRECISION_MAP = {
    ModelPrecision.FP32: torch.float32,
    ModelPrecision.FP16: torch.float16,
    ModelPrecision.BF16: torch.bfloat16,
}


class VideoGenerationModel(nn.Module):
    """
    Unified wrapper for video diffusion models.
    Supports pluggable LoRA adapters for per-character fine-tuning.
    """

    def __init__(
        self,
        model_id: str,
        device: Union[str, torch.device] = "cuda",
        precision: ModelPrecision = ModelPrecision.BF16,
        enable_compile: bool = True,
        enable_attention_slicing: bool = True,
        enable_cpu_offload: bool = False,
    ):
        super().__init__()
        self.model_id = model_id
        self.device = torch.device(device)
        self.precision = precision
        self.torch_dtype = _PRECISION_MAP.get(precision, torch.bfloat16)
        self._loaded_adapters: Dict[str, str] = {}  # adapter_id -> path
        self._active_adapter: Optional[str] = None

        self.pipeline = self._load_pipeline(
            model_id, enable_attention_slicing, enable_cpu_offload
        )

        if enable_compile and torch.cuda.is_available():
            logger.info("torch_compile_enabled", model=model_id)
            self.pipeline.unet = torch.compile(
                self.pipeline.unet,
                mode="reduce-overhead",
                fullgraph=True,
            )

    def _load_pipeline(
        self,
        model_id: str,
        enable_attention_slicing: bool,
        enable_cpu_offload: bool,
    ):
        """Load diffusion pipeline with appropriate memory optimisations."""
        try:
            if "cogvideo" in model_id.lower():
                pipe = CogVideoXPipeline.from_pretrained(
                    model_id,
                    torch_dtype=self.torch_dtype,
                    cache_dir=settings.MODEL_CACHE_DIR,
                )
            else:
                pipe = StableVideoDiffusionPipeline.from_pretrained(
                    model_id,
                    torch_dtype=self.torch_dtype,
                    cache_dir=settings.MODEL_CACHE_DIR,
                )

            if enable_cpu_offload:
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to(self.device)

            if enable_attention_slicing:
                pipe.enable_attention_slicing()

            # FlashAttention-2 via AttnProcessor2_0
            pipe.unet.set_attn_processor(AttnProcessor2_0())
            logger.info("model_loaded", model_id=model_id, precision=self.precision)
            return pipe

        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load model '{model_id}'",
                detail={"cause": str(exc)},
                cause=exc,
            )

    # ── LoRA adapter management ────────────────────────────────────────────

    def load_lora_adapter(
        self,
        adapter_id: str,
        adapter_path: str,
        lora_scale: float = 1.0,
    ) -> None:
        """
        Inject a LoRA adapter into the UNet for character consistency.
        Multiple adapters can be loaded and blended via adapter weights.
        """
        if adapter_id in self._loaded_adapters:
            logger.debug("lora_adapter_already_loaded", adapter_id=adapter_id)
            return

        try:
            self.pipeline.load_lora_weights(adapter_path, adapter_name=adapter_id)
            self._loaded_adapters[adapter_id] = adapter_path
            logger.info("lora_adapter_loaded", adapter_id=adapter_id, scale=lora_scale)
        except Exception as exc:
            raise ModelLoadError(
                f"LoRA adapter '{adapter_id}' failed to load",
                cause=exc,
            )

    def set_active_adapter(
        self,
        adapter_id: Optional[str],
        adapter_weights: Optional[List[float]] = None,
    ) -> None:
        """Switch active LoRA adapter. Pass None to disable all adapters."""
        if adapter_id is None:
            self.pipeline.disable_lora()
            self._active_adapter = None
            return

        if adapter_id not in self._loaded_adapters:
            raise ModelLoadError(f"Adapter '{adapter_id}' not loaded")

        self.pipeline.set_adapters([adapter_id], adapter_weights=adapter_weights or [1.0])
        self._active_adapter = adapter_id

    def unload_lora_adapter(self, adapter_id: str) -> None:
        """Free GPU memory for an unused LoRA adapter."""
        if adapter_id in self._loaded_adapters:
            self.pipeline.delete_adapters(adapter_id)
            del self._loaded_adapters[adapter_id]
            if self._active_adapter == adapter_id:
                self._active_adapter = None

    # ── Inference ─────────────────────────────────────────────────────────

    @torch.inference_mode()
    def generate(
        self,
        prompt: Optional[str] = None,
        image=None,
        num_frames: int = 25,
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        fps: int = 8,
        height: int = 512,
        width: int = 768,
        generator: Optional[torch.Generator] = None,
        **kwargs,
    ) -> Dict:
        """
        Run denoising diffusion inference.
        Returns a dict with frames tensor and metadata.
        """
        try:
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.torch_dtype,
                enabled=self.device.type == "cuda",
            ):
                call_kwargs = dict(
                    num_frames=num_frames,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    height=height,
                    width=width,
                    generator=generator,
                    output_type="pt",  # return tensors
                    **kwargs,
                )
                if prompt is not None:
                    call_kwargs["prompt"] = prompt
                if image is not None:
                    call_kwargs["image"] = image

                output = self.pipeline(**call_kwargs)

            return {
                "frames": output.frames,         # (B, T, C, H, W) float tensor
                "num_frames": num_frames,
                "fps": fps,
                "model_id": self.model_id,
                "active_adapter": self._active_adapter,
            }
        except torch.cuda.OutOfMemoryError as exc:
            from core.exceptions import GPUOOMError
            raise GPUOOMError(
                "GPU OOM during inference — reduce batch size or resolution",
                cause=exc,
            )
        except Exception as exc:
            raise InferenceError(f"Video generation failed: {exc}", cause=exc)

    def enable_gradient_checkpointing(self) -> None:
        """Enable for fine-tuning to trade compute for memory."""
        self.pipeline.unet.enable_gradient_checkpointing()

    def prepare_for_finetuning(self, train_text_encoder: bool = False) -> None:
        """Freeze non-LoRA parameters for efficient fine-tuning."""
        self.pipeline.unet.requires_grad_(False)
        self.pipeline.vae.requires_grad_(False)
        if hasattr(self.pipeline, "text_encoder") and not train_text_encoder:
            self.pipeline.text_encoder.requires_grad_(False)
        self.enable_gradient_checkpointing()
