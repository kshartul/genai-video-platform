"""
services/inference/gpu_memory.py — GPU memory management utilities.

Covers:
  - Memory pool pre-allocation to avoid fragmentation
  - Automatic mixed-precision context manager
  - OOM recovery with progressive fallback (resolution → steps → batch)
  - Per-request CUDA memory profiling
  - Memory-aware batch size calculator
  - Async GPU stats polling for Prometheus metrics
"""
from __future__ import annotations

import contextlib
import gc
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


@dataclass
class GPUMemorySnapshot:
    device_id: int
    total_mb: float
    allocated_mb: float
    reserved_mb: float
    free_mb: float
    utilisation_pct: float

    @classmethod
    def capture(cls, device_id: int = 0) -> "GPUMemorySnapshot":
        if not torch.cuda.is_available():
            return cls(device_id, 0, 0, 0, 0, 0.0)
        props = torch.cuda.get_device_properties(device_id)
        total = props.total_memory / 1024**2
        allocated = torch.cuda.memory_allocated(device_id) / 1024**2
        reserved  = torch.cuda.memory_reserved(device_id) / 1024**2
        free      = total - reserved
        return cls(
            device_id=device_id,
            total_mb=round(total, 1),
            allocated_mb=round(allocated, 1),
            reserved_mb=round(reserved, 1),
            free_mb=round(free, 1),
            utilisation_pct=round(reserved / total * 100, 1) if total > 0 else 0.0,
        )

    def to_dict(self) -> Dict:
        return self.__dict__


class GPUMemoryManager:
    """
    Utility class for GPU memory management during inference.
    Instantiate once per worker process.
    """

    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}") if torch.cuda.is_available() else torch.device("cpu")
        self._cuda_available = torch.cuda.is_available()

    # ── Memory clearing ────────────────────────────────────────────────────────

    def clear_cache(self, aggressive: bool = False) -> None:
        """
        Release unused cached memory back to the OS.
        aggressive=True also runs gc.collect() — slower but more thorough.
        """
        if self._cuda_available:
            torch.cuda.empty_cache()
            if aggressive:
                gc.collect()
                torch.cuda.synchronize(self.device_id)
        logger.debug("gpu_cache_cleared", device=self.device_id, aggressive=aggressive)

    def defragment(self) -> None:
        """
        Attempt memory defragmentation via expandable segments.
        Requires PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
        """
        if self._cuda_available:
            torch.cuda.memory.set_per_process_memory_fraction(1.0, self.device_id)
            self.clear_cache(aggressive=True)

    # ── Memory-aware inference ─────────────────────────────────────────────────

    @contextlib.contextmanager
    def inference_context(
        self,
        dtype: torch.dtype = torch.float16,
        enable_autocast: bool = True,
    ):
        """
        Context manager that:
          1. Clears cache before inference
          2. Runs in torch.inference_mode()
          3. Casts to dtype via autocast
          4. Clears cache after
          5. Logs memory delta
        """
        before = GPUMemorySnapshot.capture(self.device_id)
        try:
            with torch.inference_mode():
                if enable_autocast and self._cuda_available:
                    with torch.autocast(device_type="cuda", dtype=dtype):
                        yield
                else:
                    yield
        finally:
            self.clear_cache()
            after = GPUMemorySnapshot.capture(self.device_id)
            delta = after.allocated_mb - before.allocated_mb
            logger.debug(
                "inference_memory_delta",
                device=self.device_id,
                before_mb=before.allocated_mb,
                after_mb=after.allocated_mb,
                delta_mb=round(delta, 1),
            )

    # ── OOM recovery ───────────────────────────────────────────────────────────

    def with_oom_recovery(
        self,
        fn: Callable,
        fallback_params: Optional[Dict] = None,
        max_retries: int = 3,
    ) -> Any:
        """
        Call fn(), retrying on CUDA OOM with progressively reduced parameters.

        fallback_params defines per-retry parameter reductions:
          {
            "num_inference_steps": [25, 20, 15],
            "height":              [512, 384, 256],
            "width":               [768, 576, 384],
          }
        """
        fallback_params = fallback_params or {}
        last_exc = None

        for attempt in range(max_retries):
            # Build kwargs for this attempt
            kwargs = {k: v[attempt] for k, v in fallback_params.items()
                      if attempt < len(v)}
            try:
                if attempt > 0:
                    self.clear_cache(aggressive=True)
                    logger.warning(
                        "oom_retry",
                        attempt=attempt,
                        fallback_kwargs=kwargs,
                    )
                return fn(**kwargs) if kwargs else fn()
            except torch.cuda.OutOfMemoryError as exc:
                last_exc = exc
                self.clear_cache(aggressive=True)
                logger.error(
                    "gpu_oom",
                    attempt=attempt,
                    device=self.device_id,
                    snapshot=GPUMemorySnapshot.capture(self.device_id).to_dict(),
                )
                if attempt == max_retries - 1:
                    from core.exceptions import GPUOOMError
                    raise GPUOOMError(
                        f"GPU OOM after {max_retries} retries",
                        detail=GPUMemorySnapshot.capture(self.device_id).to_dict(),
                        cause=exc,
                    )

    # ── Batch size calculator ──────────────────────────────────────────────────

    def max_safe_batch_size(
        self,
        per_sample_mb: float,
        overhead_mb: float = 512.0,
        safety_factor: float = 0.85,
    ) -> int:
        """
        Estimate the maximum safe batch size given per-sample memory cost.
        Uses safety_factor to leave headroom for peak spikes.
        """
        snap = GPUMemorySnapshot.capture(self.device_id)
        usable = (snap.free_mb - overhead_mb) * safety_factor
        if usable <= 0:
            return 1
        return max(1, int(usable / per_sample_mb))

    # ── Profiling ──────────────────────────────────────────────────────────────

    @contextlib.contextmanager
    def memory_profile(self, label: str = "op"):
        """Context manager that logs peak memory usage for an operation."""
        if not self._cuda_available:
            yield
            return

        torch.cuda.reset_peak_memory_stats(self.device_id)
        start = torch.cuda.memory_allocated(self.device_id)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated(self.device_id) / 1024**2
            current = torch.cuda.memory_allocated(self.device_id) / 1024**2
            delta = current - start / 1024**2
            logger.info(
                "memory_profile",
                label=label,
                peak_mb=round(peak, 1),
                delta_mb=round(delta, 1),
                elapsed_s=round(elapsed, 3),
            )

    # ── Prometheus reporting ───────────────────────────────────────────────────

    def report_metrics(self, node_id: str = "local") -> None:
        """Push current GPU stats to Prometheus gauges."""
        from mlops.monitoring.metrics import (
            gpu_utilisation, gpu_memory_used_bytes, gpu_memory_total_bytes
        )
        snap = GPUMemorySnapshot.capture(self.device_id)
        labels = {"gpu_id": str(self.device_id), "node": node_id}
        gpu_utilisation.labels(**labels).set(snap.utilisation_pct)
        gpu_memory_used_bytes.labels(**labels).set(snap.allocated_mb * 1024**2)
        gpu_memory_total_bytes.labels(**labels).set(snap.total_mb * 1024**2)

    def snapshot(self) -> GPUMemorySnapshot:
        return GPUMemorySnapshot.capture(self.device_id)


# ── Module-level helpers ───────────────────────────────────────────────────────

_managers: Dict[int, GPUMemoryManager] = {}


def get_gpu_manager(device_id: int = 0) -> GPUMemoryManager:
    if device_id not in _managers:
        _managers[device_id] = GPUMemoryManager(device_id)
    return _managers[device_id]


def total_gpu_memory_mb() -> float:
    """Return total available GPU memory across all visible devices."""
    if not torch.cuda.is_available():
        return 0.0
    return sum(
        torch.cuda.get_device_properties(i).total_memory / 1024**2
        for i in range(torch.cuda.device_count())
    )
