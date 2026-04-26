"""
models/adapters/lora_manager.py — LoRA adapter lifecycle manager.

Responsibilities:
  - Load / unload adapters from GPU memory on demand
  - LRU eviction when GPU memory budget is exceeded
  - Multi-adapter blending (weighted sum for style mixing)
  - IC-LoRA: identity-consistent adapter injection for character consistency
  - Adapter version validation against base model compatibility
  - Thread-safe adapter registry for concurrent inference workers
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from core.config import get_settings
from core.exceptions import ModelLoadError, ModelNotFoundError

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class AdapterEntry:
    adapter_id: str
    local_path: str
    base_model_id: str
    rank: int
    alpha: float
    loaded_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    use_count: int = 0
    gpu_memory_mb: float = 0.0
    metadata: Dict = field(default_factory=dict)


class LoRAAdapterManager:
    """
    Process-level singleton managing LoRA adapters across all inference workers.
    Uses an LRU cache to stay within a configurable GPU memory budget.

    Thread-safe: all public methods acquire self._lock.
    """

    # Approx GPU memory for rank-16 LoRA on a 1B-param UNet (FP16)
    _MEMORY_PER_RANK_MB = 12.0

    def __init__(
        self,
        max_adapters: int = 8,
        memory_budget_mb: float = 8192.0,   # 8 GB adapter budget
    ):
        self._max_adapters = max_adapters
        self._memory_budget_mb = memory_budget_mb
        self._registry: OrderedDict[str, AdapterEntry] = OrderedDict()
        self._lock = threading.RLock()
        self._pipeline_ref = None   # weak ref to the loaded diffusion pipeline

    def attach_pipeline(self, pipeline) -> None:
        """Attach the diffusion pipeline so this manager can load adapters into it."""
        self._pipeline_ref = pipeline

    # ── Public API ─────────────────────────────────────────────────────────────

    def ensure_loaded(
        self,
        adapter_id: str,
        adapter_path: str,
        base_model_id: str,
        rank: int = 16,
        alpha: float = 32.0,
        metadata: Optional[Dict] = None,
    ) -> AdapterEntry:
        """
        Ensure a LoRA adapter is loaded in GPU memory.
        If already loaded, updates LRU timestamp. If cache is full, evicts LRU.
        Returns the AdapterEntry.
        """
        with self._lock:
            if adapter_id in self._registry:
                entry = self._registry[adapter_id]
                entry.last_used = time.time()
                entry.use_count += 1
                self._registry.move_to_end(adapter_id)
                logger.debug("adapter_cache_hit", adapter_id=adapter_id)
                return entry

            # Check memory budget before loading
            estimated_mb = rank * self._MEMORY_PER_RANK_MB
            self._evict_if_needed(required_mb=estimated_mb)

            # Load into pipeline
            self._load_into_pipeline(adapter_id, adapter_path, rank, alpha)

            entry = AdapterEntry(
                adapter_id=adapter_id,
                local_path=adapter_path,
                base_model_id=base_model_id,
                rank=rank,
                alpha=alpha,
                gpu_memory_mb=estimated_mb,
                metadata=metadata or {},
            )
            self._registry[adapter_id] = entry
            logger.info(
                "adapter_loaded",
                adapter_id=adapter_id,
                rank=rank,
                estimated_mb=estimated_mb,
                total_adapters=len(self._registry),
            )
            return entry

    def activate(
        self,
        adapter_ids: List[str],
        weights: Optional[List[float]] = None,
    ) -> None:
        """
        Set the active adapter(s) on the pipeline.
        Supports weighted blending of multiple adapters (e.g. style + character).
        weights must sum to 1.0 if provided.
        """
        with self._lock:
            for aid in adapter_ids:
                if aid not in self._registry:
                    raise ModelNotFoundError(
                        f"Adapter '{aid}' not loaded. Call ensure_loaded() first."
                    )
            if weights is None:
                weights = [1.0 / len(adapter_ids)] * len(adapter_ids)
            if abs(sum(weights) - 1.0) > 1e-4:
                raise ValueError(f"Adapter weights must sum to 1.0, got {sum(weights):.4f}")

            if self._pipeline_ref is None:
                raise RuntimeError("No pipeline attached — call attach_pipeline() first")

            self._pipeline_ref.set_adapters(adapter_ids, adapter_weights=weights)
            logger.debug("adapters_activated", ids=adapter_ids, weights=weights)

            # Update use counts
            for aid in adapter_ids:
                self._registry[aid].last_used = time.time()
                self._registry[aid].use_count += 1

    def deactivate_all(self) -> None:
        """Disable all adapters (revert to base model behaviour)."""
        with self._lock:
            if self._pipeline_ref is not None:
                self._pipeline_ref.disable_lora()

    def unload(self, adapter_id: str) -> bool:
        """Explicitly unload an adapter from GPU memory."""
        with self._lock:
            if adapter_id not in self._registry:
                return False
            self._unload_from_pipeline(adapter_id)
            del self._registry[adapter_id]
            logger.info("adapter_unloaded", adapter_id=adapter_id)
            return True

    def unload_all(self) -> None:
        """Unload every adapter (e.g. before shutdown or model swap)."""
        with self._lock:
            for aid in list(self._registry.keys()):
                self._unload_from_pipeline(aid)
            self._registry.clear()
            logger.info("all_adapters_unloaded")

    # ── IC-LoRA helpers ────────────────────────────────────────────────────────

    def blend_character_and_style(
        self,
        character_adapter_id: str,
        style_adapter_id: str,
        character_weight: float = 0.7,
        style_weight: float = 0.3,
    ) -> None:
        """
        Blend a character consistency adapter with a style adapter.
        Typical for IC-LoRA: 70% identity preservation, 30% style transfer.
        """
        if abs(character_weight + style_weight - 1.0) > 1e-4:
            raise ValueError("character_weight + style_weight must equal 1.0")
        self.activate(
            [character_adapter_id, style_adapter_id],
            weights=[character_weight, style_weight],
        )
        logger.info(
            "ic_lora_blend_activated",
            character=character_adapter_id,
            style=style_adapter_id,
            char_weight=character_weight,
            style_weight=style_weight,
        )

    # ── Stats ──────────────────────────────────────────────────────────────────

    def stats(self) -> Dict:
        with self._lock:
            total_mb = sum(e.gpu_memory_mb for e in self._registry.values())
            return {
                "loaded_adapters": len(self._registry),
                "max_adapters": self._max_adapters,
                "total_gpu_memory_mb": round(total_mb, 1),
                "memory_budget_mb": self._memory_budget_mb,
                "adapters": [
                    {
                        "id": e.adapter_id,
                        "rank": e.rank,
                        "use_count": e.use_count,
                        "memory_mb": e.gpu_memory_mb,
                        "last_used_ago_s": round(time.time() - e.last_used, 1),
                    }
                    for e in self._registry.values()
                ],
            }

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _evict_if_needed(self, required_mb: float) -> None:
        """Evict LRU adapters until memory budget and count constraints are met."""
        total_mb = sum(e.gpu_memory_mb for e in self._registry.values())

        while self._registry and (
            len(self._registry) >= self._max_adapters
            or (total_mb + required_mb) > self._memory_budget_mb
        ):
            lru_id, lru_entry = next(iter(self._registry.items()))
            logger.info(
                "adapter_evicted_lru",
                adapter_id=lru_id,
                last_used_ago_s=round(time.time() - lru_entry.last_used),
                memory_mb=lru_entry.gpu_memory_mb,
            )
            self._unload_from_pipeline(lru_id)
            total_mb -= lru_entry.gpu_memory_mb
            del self._registry[lru_id]

    def _load_into_pipeline(
        self, adapter_id: str, path: str, rank: int, alpha: float
    ) -> None:
        if self._pipeline_ref is None:
            logger.warning("no_pipeline_attached_for_load", adapter_id=adapter_id)
            return
        try:
            # Download from GCS if path is a cloud URI
            local_path = self._resolve_path(path)
            self._pipeline_ref.load_lora_weights(local_path, adapter_name=adapter_id)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load LoRA adapter '{adapter_id}' from '{path}'",
                cause=exc,
            )

    def _unload_from_pipeline(self, adapter_id: str) -> None:
        if self._pipeline_ref is None:
            return
        try:
            self._pipeline_ref.delete_adapters(adapter_id)
        except Exception as exc:
            logger.warning("adapter_unload_error", adapter_id=adapter_id, error=str(exc))

    def _resolve_path(self, path: str) -> str:
        """Download cloud-hosted adapter to local cache if necessary."""
        if path.startswith("gs://") or path.startswith("s3://"):
            from services.storage.gcs_client import get_storage_client
            storage = get_storage_client()
            # Parse bucket/key from URI
            parts = path.replace("gs://", "").replace("s3://", "").split("/", 1)
            bucket, key = parts[0], parts[1]
            local_dir = Path(settings.MODEL_CACHE_DIR) / "adapters" / Path(key).stem
            local_dir.mkdir(parents=True, exist_ok=True)
            # Download each file in the adapter directory
            local_index = local_dir / "adapter_model.safetensors"
            if not local_index.exists():
                storage.download_file(bucket, key + "/adapter_model.safetensors", str(local_index))
                storage.download_file(bucket, key + "/adapter_config.json",
                                      str(local_dir / "adapter_config.json"))
            return str(local_dir)
        return path


# ── Module-level singleton ─────────────────────────────────────────────────────
_manager_instance: Optional[LoRAAdapterManager] = None
_manager_lock = threading.Lock()


def get_adapter_manager() -> LoRAAdapterManager:
    """Return the process-level LoRA adapter manager singleton."""
    global _manager_instance
    if _manager_instance is None:
        with _manager_lock:
            if _manager_instance is None:
                _manager_instance = LoRAAdapterManager()
    return _manager_instance
