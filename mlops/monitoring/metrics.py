"""
mlops/monitoring/metrics.py — Prometheus metric definitions for all services.
mlops/drift/detector.py — Evidently-based drift detection for model monitoring.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from prometheus_client import Counter, Gauge, Histogram, Summary

logger = logging.getLogger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────

# Inference
inference_requests_total = Counter(
    "inference_requests_total",
    "Total inference requests by mode and status",
    ["mode", "status"],
)
inference_duration = Histogram(
    "inference_duration_seconds",
    "Time from job submission to completion",
    ["mode", "model"],
    buckets=[5, 10, 20, 30, 45, 60, 90, 120, 180, 300],
)
inference_queue_depth = Gauge(
    "inference_queue_depth",
    "Number of jobs currently queued",
    ["priority"],
)
queue_depth = Gauge("queue_depth_total", "Total jobs in queue")

# GPU metrics
gpu_utilisation = Gauge(
    "gpu_utilisation_percent",
    "GPU utilisation percentage",
    ["gpu_id", "node"],
)
gpu_memory_used_bytes = Gauge(
    "gpu_memory_used_bytes",
    "GPU memory in use",
    ["gpu_id", "node"],
)
gpu_memory_total_bytes = Gauge(
    "gpu_memory_total_bytes",
    "Total GPU memory",
    ["gpu_id", "node"],
)

# Training
training_loss = Gauge("training_loss", "Current training loss", ["run_name"])
training_step = Gauge("training_step_total", "Current training step", ["run_name"])
training_throughput = Gauge(
    "training_samples_per_second",
    "Training throughput",
    ["run_name"],
)

# Model quality
model_clip_score = Gauge(
    "model_clip_score",
    "CLIP alignment score for generated outputs",
    ["model_version", "mode"],
)
model_ssim = Gauge(
    "model_ssim",
    "Mean SSIM for generated outputs vs reference",
    ["model_version"],
)

# API
api_request_duration = Histogram(
    "api_request_duration_seconds",
    "API request latency",
    ["method", "endpoint", "status_code"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10],
)
api_errors_total = Counter(
    "api_errors_total",
    "API errors by code and endpoint",
    ["error_code", "endpoint"],
)


# ── Drift Detector ────────────────────────────────────────────────────────────

class DriftDetector:
    """
    Evidently-based drift detection for inference input/output distributions.
    Runs periodically on sampled production traffic.
    Logs drift reports to MLflow and triggers alerts if thresholds exceeded.
    """

    def __init__(
        self,
        reference_dataset_path: str,
        drift_share_threshold: float = 0.3,
        stattest: str = "ks",  # kolmogorov-smirnov
    ):
        self.reference_dataset_path = reference_dataset_path
        self.drift_share_threshold = drift_share_threshold
        self.stattest = stattest
        self._reference_data = None

    def load_reference(self) -> None:
        """Load reference dataset for baseline comparison."""
        import pandas as pd
        self._reference_data = pd.read_parquet(self.reference_dataset_path)
        logger.info(
            "drift_reference_loaded",
            rows=len(self._reference_data),
            columns=list(self._reference_data.columns),
        )

    def detect_drift(
        self,
        current_data,  # pd.DataFrame
        report_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Compare current distribution to reference.
        Returns drift summary dict and optionally saves Evidently HTML report.
        """
        if self._reference_data is None:
            self.load_reference()

        try:
            from evidently.report import Report
            from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
            from evidently.metrics import DatasetDriftMetric

            report = Report(metrics=[
                DataDriftPreset(stattest=self.stattest),
                DatasetDriftMetric(drift_share_threshold=self.drift_share_threshold),
            ])
            report.run(
                reference_data=self._reference_data,
                current_data=current_data,
            )
            result = report.as_dict()
            drift_summary = {
                "drift_detected": result["metrics"][1]["result"]["dataset_drift"],
                "drift_share": result["metrics"][1]["result"]["drift_share"],
                "drifted_columns": result["metrics"][1]["result"].get("number_of_drifted_columns", 0),
                "total_columns": result["metrics"][1]["result"].get("number_of_columns", 0),
            }

            if report_path:
                report.save_html(report_path)

            if drift_summary["drift_detected"]:
                logger.warning("data_drift_detected", **drift_summary)
                self._trigger_alert(drift_summary)

            return drift_summary

        except ImportError:
            logger.warning("evidently not installed — drift detection skipped")
            return {"drift_detected": False, "drift_share": 0.0}
        except Exception as exc:
            logger.error("drift_detection_failed", error=str(exc))
            return {"drift_detected": False, "error": str(exc)}

    def _trigger_alert(self, drift_summary: Dict) -> None:
        """Send alert via configured channel (Slack / PagerDuty / email)."""
        # Placeholder — wire to alertmanager or notification service
        logger.critical("ALERT: data drift detected", **drift_summary)
