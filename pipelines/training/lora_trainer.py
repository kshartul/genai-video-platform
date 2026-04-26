"""
pipelines/training/lora_trainer.py — Distributed LoRA fine-tuning pipeline.

Features:
  - DeepSpeed ZeRO Stage 2/3 for multi-GPU memory efficiency
  - HuggingFace Accelerate for device abstraction
  - W&B experiment tracking with gradient histograms
  - Automatic mixed precision (BF16)
  - Gradient accumulation and gradient clipping
  - Periodic checkpoint saving to GCS/S3
  - PEFT LoRA injection into UNet attention layers
"""
from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDPMScheduler, AutoencoderKL
from diffusers.optimization import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from core.config import get_settings
from mlops.tracking.wandb_logger import WandbLogger
from mlops.tracking.mlflow_logger import MLflowLogger
from pipelines.data.video_dataset import VideoDataset
from models.architectures.video_dit import VideoGenerationModel

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class LoraTrainingConfig:
    run_name: str
    base_model_id: str
    dataset_path: str
    output_dir: str

    # LoRA hyperparameters
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "to_q", "to_k", "to_v", "to_out.0",
        "proj_in", "proj_out",
        "ff.net.0.proj", "ff.net.2",
    ])

    # Optimisation
    learning_rate: float = 1e-4
    lr_warmup_steps: int = 100
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    adam_weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    use_8bit_adam: bool = True

    # Training schedule
    max_train_steps: int = 1000
    train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    mixed_precision: str = "bf16"
    save_every_n_steps: int = 250
    eval_every_n_steps: int = 100

    # Infrastructure
    num_gpus: int = 1
    seed: int = 42
    dataloader_num_workers: int = 4

    @property
    def effective_batch_size(self) -> int:
        return self.train_batch_size * self.gradient_accumulation_steps * self.num_gpus


class LoRATrainer:
    """
    End-to-end LoRA fine-tuning trainer.
    Designed to run on 1–N GPU nodes via Accelerate + DeepSpeed.
    """

    def __init__(self, config: LoraTrainingConfig):
        self.config = config
        self._setup_accelerator()
        self._setup_loggers()

    def _setup_accelerator(self) -> None:
        project_config = ProjectConfiguration(
            project_dir=self.config.output_dir,
            logging_dir=os.path.join(self.config.output_dir, "logs"),
        )
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            mixed_precision=self.config.mixed_precision,
            log_with=["wandb", "tensorboard"],
            project_config=project_config,
        )
        set_seed(self.config.seed)
        logger.info(
            "accelerator_setup",
            num_processes=self.accelerator.num_processes,
            mixed_precision=self.config.mixed_precision,
        )

    def _setup_loggers(self) -> None:
        self.wandb = WandbLogger(
            project=settings.WANDB_PROJECT,
            name=self.config.run_name,
            config=self.config.__dict__,
        )
        self.mlflow = MLflowLogger(
            experiment_name=settings.MLFLOW_EXPERIMENT_NAME,
            run_name=self.config.run_name,
        )

    def _build_lora_config(self) -> LoraConfig:
        return LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules,
            bias="none",
            task_type="diffusion",
        )

    def _build_dataloader(self) -> DataLoader:
        dataset = VideoDataset(
            data_path=self.config.dataset_path,
            resolution=(512, 768),
            num_frames=25,
            tokenizer_model=self.config.base_model_id,
        )
        return DataLoader(
            dataset,
            batch_size=self.config.train_batch_size,
            shuffle=True,
            num_workers=self.config.dataloader_num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def _build_optimizer(self, trainable_params):
        if self.config.use_8bit_adam:
            try:
                import bitsandbytes as bnb
                return bnb.optim.AdamW8bit(
                    trainable_params,
                    lr=self.config.learning_rate,
                    betas=(self.config.adam_beta1, self.config.adam_beta2),
                    eps=self.config.adam_epsilon,
                    weight_decay=self.config.adam_weight_decay,
                )
            except ImportError:
                logger.warning("bitsandbytes not available, using regular AdamW")
        return torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            betas=(self.config.adam_beta1, self.config.adam_beta2),
            eps=self.config.adam_epsilon,
            weight_decay=self.config.adam_weight_decay,
        )

    def train(self) -> str:
        """
        Full training loop. Returns path to final saved adapter.
        """
        cfg = self.config
        device = self.accelerator.device

        # ── Load & configure model ───────────────────────────────────────
        model = VideoGenerationModel(
            model_id=cfg.base_model_id,
            device=str(device),
            precision=settings.DEFAULT_PRECISION,
            enable_compile=False,  # compile incompatible with gradient checkpointing
        )
        model.prepare_for_finetuning()

        # Inject LoRA into UNet
        unet_with_lora = get_peft_model(
            model.pipeline.unet, self._build_lora_config()
        )
        trainable_params = [p for p in unet_with_lora.parameters() if p.requires_grad]
        trainable_count = sum(p.numel() for p in trainable_params)
        logger.info("trainable_parameters", count=trainable_count)

        # ── Optimiser & scheduler ────────────────────────────────────────
        optimizer = self._build_optimizer(trainable_params)
        dataloader = self._build_dataloader()
        scheduler_cls = DDPMScheduler.from_pretrained(
            cfg.base_model_id, subfolder="scheduler"
        )
        lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=cfg.lr_warmup_steps * cfg.gradient_accumulation_steps,
            num_training_steps=cfg.max_train_steps * cfg.gradient_accumulation_steps,
        )

        # ── Wrap with Accelerate ─────────────────────────────────────────
        unet_with_lora, optimizer, dataloader, lr_scheduler = self.accelerator.prepare(
            unet_with_lora, optimizer, dataloader, lr_scheduler
        )

        global_step = 0
        t0 = time.time()

        progress_bar = tqdm(
            total=cfg.max_train_steps,
            disable=not self.accelerator.is_local_main_process,
            desc=f"Training {cfg.run_name}",
        )

        self.wandb.start()
        self.mlflow.start()

        # ── Training loop ────────────────────────────────────────────────
        unet_with_lora.train()
        for epoch in range(math.ceil(cfg.max_train_steps / len(dataloader))):
            for batch in dataloader:
                if global_step >= cfg.max_train_steps:
                    break

                with self.accelerator.accumulate(unet_with_lora):
                    # Encode pixel frames → latent space via frozen VAE
                    with torch.no_grad():
                        latents = model.pipeline.vae.encode(
                            batch["pixel_values"].to(device, dtype=torch.float32)
                        ).latent_dist.sample()
                        latents = latents * model.pipeline.vae.config.scaling_factor

                    # Forward diffusion: add noise to latents
                    noise = torch.randn_like(latents)
                    bsz = latents.shape[0]
                    timesteps = torch.randint(
                        0, scheduler_cls.config.num_train_timesteps,
                        (bsz,), device=device
                    ).long()
                    noisy_latents = scheduler_cls.add_noise(latents, noise, timesteps)

                    # Encoder hidden states (text or image conditioning)
                    encoder_hidden_states = batch["encoder_hidden_states"].to(device)

                    # UNet denoising prediction
                    noise_pred = unet_with_lora(
                        noisy_latents, timesteps, encoder_hidden_states
                    ).sample

                    # Loss: v-prediction or epsilon depending on scheduler config
                    if scheduler_cls.config.prediction_type == "v_prediction":
                        target = scheduler_cls.get_velocity(latents, noise, timesteps)
                    else:
                        target = noise

                    loss = F.mse_loss(noise_pred.float(), target.float(), reduction="mean")
                    self.accelerator.backward(loss)

                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(trainable_params, cfg.max_grad_norm)

                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                # ── Logging ──────────────────────────────────────────────
                if self.accelerator.sync_gradients:
                    global_step += 1
                    progress_bar.update(1)

                    if global_step % 10 == 0 and self.accelerator.is_main_process:
                        step_time = (time.time() - t0) / global_step
                        metrics = {
                            "train/loss": loss.detach().item(),
                            "train/lr": lr_scheduler.get_last_lr()[0],
                            "train/step_time_s": step_time,
                            "train/global_step": global_step,
                        }
                        self.wandb.log(metrics, step=global_step)
                        self.mlflow.log_metrics(metrics, step=global_step)

                    # ── Checkpoint ──────────────────────────────────────
                    if global_step % cfg.save_every_n_steps == 0:
                        self._save_checkpoint(unet_with_lora, global_step)

        # ── Final save ───────────────────────────────────────────────────
        final_path = self._save_checkpoint(unet_with_lora, global_step, final=True)
        self.wandb.finish()
        self.mlflow.finish()
        logger.info("training_complete", run_name=cfg.run_name, steps=global_step)
        return final_path

    def _save_checkpoint(self, model, step: int, final: bool = False) -> str:
        """Save LoRA weights locally and upload to GCS/S3."""
        if not self.accelerator.is_main_process:
            return ""
        suffix = "final" if final else f"step-{step}"
        save_path = Path(self.config.output_dir) / f"checkpoint-{suffix}"
        save_path.mkdir(parents=True, exist_ok=True)

        unwrapped = self.accelerator.unwrap_model(model)
        unwrapped.save_pretrained(save_path)
        logger.info("checkpoint_saved", path=str(save_path), step=step)

        # Upload to cloud storage
        self._upload_checkpoint(save_path)
        return str(save_path)

    def _upload_checkpoint(self, local_path: Path) -> None:
        """Push checkpoint to GCS/S3 for durability."""
        from services.storage.gcs_client import get_storage_client
        storage = get_storage_client()
        remote_key = f"lora-adapters/{self.config.run_name}/{local_path.name}"
        storage.upload_directory(local_path, settings.STORAGE_BUCKET_MODELS, remote_key)
        logger.info("checkpoint_uploaded", remote_key=remote_key)
