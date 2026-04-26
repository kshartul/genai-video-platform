"""
mlops/tracking/wandb_logger.py — Weights & Biases experiment tracking wrapper.
mlops/tracking/mlflow_logger.py — MLflow logging wrapper.

Both loggers use the same interface so they can be swapped or run in parallel.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ── W&B Logger ───────────────────────────────────────────────────────────────
class WandbLogger:
    def __init__(
        self,
        project: str,
        name: str,
        entity: Optional[str] = None,
        config: Optional[Dict] = None,
        tags: Optional[List[str]] = None,
    ):
        self.project = project
        self.name = name
        self.entity = entity
        self.config = config or {}
        self.tags = tags or []
        self._run = None

    def start(self) -> None:
        try:
            import wandb
            from core.config import get_settings
            settings = get_settings()
            if settings.WANDB_API_KEY:
                wandb.login(key=settings.WANDB_API_KEY.get_secret_value())
            self._run = wandb.init(
                project=self.project,
                entity=self.entity or settings.WANDB_ENTITY,
                name=self.name,
                config=self.config,
                tags=self.tags,
                resume="allow",
            )
            logger.info("wandb_run_started", url=self._run.url)
        except ImportError:
            logger.warning("wandb not installed — tracking disabled")
        except Exception as exc:
            logger.error("wandb_start_failed", error=str(exc))

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if self._run:
            self._run.log(metrics, step=step)

    def log_model(self, model_path: str, artifact_name: str, metadata: Dict = None) -> None:
        if self._run:
            import wandb
            artifact = wandb.Artifact(artifact_name, type="model", metadata=metadata or {})
            artifact.add_dir(model_path)
            self._run.log_artifact(artifact)

    def log_video(self, video_path: str, caption: str, step: int) -> None:
        if self._run:
            import wandb
            self._run.log({"generated_video": wandb.Video(video_path, caption=caption)}, step=step)

    def finish(self) -> Optional[str]:
        if self._run:
            self._run.finish()
            return self._run.url
        return None

    @property
    def run_url(self) -> Optional[str]:
        return self._run.url if self._run else None


# ── MLflow Logger ────────────────────────────────────────────────────────────
class MLflowLogger:
    def __init__(
        self,
        experiment_name: str,
        run_name: str,
        tracking_uri: Optional[str] = None,
    ):
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self._run = None

    def start(self) -> None:
        try:
            import mlflow
            from core.config import get_settings
            uri = self.tracking_uri or get_settings().MLFLOW_TRACKING_URI
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(self.experiment_name)
            self._run = mlflow.start_run(run_name=self.run_name)
            logger.info("mlflow_run_started", run_id=self._run.info.run_id)
        except ImportError:
            logger.warning("mlflow not installed — tracking disabled")
        except Exception as exc:
            logger.error("mlflow_start_failed", error=str(exc))

    def log_params(self, params: Dict[str, Any]) -> None:
        if self._run:
            import mlflow
            mlflow.log_params(params)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        if self._run:
            import mlflow
            mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: str) -> None:
        if self._run:
            import mlflow
            mlflow.log_artifact(local_path)

    def register_model(self, model_uri: str, name: str) -> None:
        """Register model in MLflow Model Registry for deployment tracking."""
        try:
            import mlflow
            mlflow.register_model(model_uri=model_uri, name=name)
            logger.info("model_registered", name=name)
        except Exception as exc:
            logger.error("model_registration_failed", name=name, error=str(exc))

    def finish(self) -> None:
        if self._run:
            import mlflow
            mlflow.end_run()
