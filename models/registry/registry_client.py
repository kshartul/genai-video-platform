"""
models/registry/registry_client.py — Unified model registry client.

Wraps both MLflow Model Registry (for versioned production models)
and HuggingFace Hub (for open-source base model management).

Responsibilities:
  - Register newly trained LoRA adapters
  - Promote adapter versions through: Staging → Production
  - Fetch the current production adapter for a given character
  - Track lineage: which training run produced which adapter
  - Rollback: demote a production adapter to archived
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class ModelStage(str, Enum):
    NONE       = "None"
    STAGING    = "Staging"
    PRODUCTION = "Production"
    ARCHIVED   = "Archived"


@dataclass
class AdapterVersion:
    name: str
    version: str
    stage: ModelStage
    run_id: str
    artifact_uri: str
    metrics: Dict[str, float]
    tags: Dict[str, str]
    creation_timestamp: int


class ModelRegistryClient:
    """
    Unified registry client. MLflow is the source of truth for model lineage;
    HuggingFace Hub is used for open base model downloads and caching.
    """

    def __init__(self):
        self._mlflow_client = None

    def _get_mlflow_client(self):
        if self._mlflow_client is None:
            try:
                import mlflow
                mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
                self._mlflow_client = mlflow.MlflowClient()
            except ImportError:
                logger.warning("mlflow not installed — registry operations will be stubbed")
        return self._mlflow_client

    # ── Registration ───────────────────────────────────────────────────────────

    def register_adapter(
        self,
        run_id: str,
        adapter_name: str,
        artifact_path: str = "lora_adapter",
        tags: Optional[Dict[str, str]] = None,
    ) -> Optional[AdapterVersion]:
        """
        Register a LoRA adapter from a completed MLflow run into the registry.
        Returns the registered version or None on failure.
        """
        client = self._get_mlflow_client()
        if client is None:
            logger.warning("mlflow_unavailable", action="register_adapter", name=adapter_name)
            return None

        try:
            model_uri = f"runs:/{run_id}/{artifact_path}"
            mv = client.create_registered_model(adapter_name) if not self._model_exists(adapter_name) else None
            version = client.create_model_version(
                name=adapter_name,
                source=model_uri,
                run_id=run_id,
                tags=tags or {},
            )
            logger.info(
                "adapter_registered",
                name=adapter_name,
                version=version.version,
                run_id=run_id,
            )
            return self._to_adapter_version(version)
        except Exception as exc:
            logger.error("adapter_registration_failed", name=adapter_name, error=str(exc))
            return None

    # ── Stage transitions ──────────────────────────────────────────────────────

    def promote_to_staging(self, name: str, version: str) -> bool:
        return self._transition_stage(name, version, ModelStage.STAGING)

    def promote_to_production(self, name: str, version: str) -> bool:
        """
        Promotes version to Production and archives the previously-production version.
        Ensures only one version is active in Production at any time.
        """
        # Archive current production version first
        current_prod = self.get_production_version(name)
        if current_prod and current_prod.version != version:
            self._transition_stage(name, current_prod.version, ModelStage.ARCHIVED)
            logger.info("previous_production_archived", name=name, version=current_prod.version)

        return self._transition_stage(name, version, ModelStage.PRODUCTION)

    def rollback(self, name: str) -> Optional[AdapterVersion]:
        """
        Rollback: archive current production, promote previous staging version.
        """
        client = self._get_mlflow_client()
        if not client:
            return None

        current_prod = self.get_production_version(name)
        if current_prod:
            self._transition_stage(name, current_prod.version, ModelStage.ARCHIVED)

        staging_versions = self.list_versions(name, stage=ModelStage.STAGING)
        if staging_versions:
            latest_staging = sorted(staging_versions, key=lambda v: int(v.version), reverse=True)[0]
            self._transition_stage(name, latest_staging.version, ModelStage.PRODUCTION)
            logger.warning(
                "adapter_rollback",
                name=name,
                from_version=current_prod.version if current_prod else "?",
                to_version=latest_staging.version,
            )
            return latest_staging
        return None

    # ── Lookup ─────────────────────────────────────────────────────────────────

    def get_production_version(self, name: str) -> Optional[AdapterVersion]:
        """Return the currently-production adapter version."""
        versions = self.list_versions(name, stage=ModelStage.PRODUCTION)
        return versions[0] if versions else None

    def list_versions(
        self, name: str, stage: Optional[ModelStage] = None
    ) -> List[AdapterVersion]:
        client = self._get_mlflow_client()
        if not client:
            return []
        try:
            filter_str = f"name='{name}'"
            if stage:
                filter_str += f" and current_stage='{stage.value}'"
            mvs = client.search_model_versions(filter_str)
            return [self._to_adapter_version(mv) for mv in mvs]
        except Exception as exc:
            logger.error("list_versions_failed", name=name, error=str(exc))
            return []

    def get_artifact_uri(self, name: str, version: str) -> Optional[str]:
        """Return the GCS/S3 path for a specific adapter version."""
        client = self._get_mlflow_client()
        if not client:
            return None
        try:
            mv = client.get_model_version(name, version)
            return mv.source
        except Exception:
            return None

    # ── HuggingFace base model management ──────────────────────────────────────

    def download_base_model(
        self,
        model_id: str,
        revision: str = "main",
        local_dir: Optional[str] = None,
    ) -> str:
        """
        Download a HuggingFace model to the local model cache.
        Uses snapshot_download for atomic, resumable downloads.
        """
        try:
            from huggingface_hub import snapshot_download
            local_path = snapshot_download(
                repo_id=model_id,
                revision=revision,
                cache_dir=local_dir or settings.MODEL_CACHE_DIR,
                ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
            )
            logger.info("base_model_downloaded", model_id=model_id, path=local_path)
            return local_path
        except ImportError:
            raise RuntimeError("huggingface_hub not installed")

    def get_model_card(self, model_id: str) -> Dict[str, Any]:
        """Fetch model card metadata from HuggingFace Hub."""
        try:
            from huggingface_hub import model_info
            info = model_info(model_id)
            return {
                "model_id": model_id,
                "author": info.author,
                "tags": info.tags,
                "pipeline_tag": info.pipeline_tag,
                "downloads": info.downloads,
                "likes": info.likes,
            }
        except Exception as exc:
            logger.warning("model_card_fetch_failed", model_id=model_id, error=str(exc))
            return {}

    # ── Internals ──────────────────────────────────────────────────────────────

    def _transition_stage(self, name: str, version: str, stage: ModelStage) -> bool:
        client = self._get_mlflow_client()
        if not client:
            return False
        try:
            client.transition_model_version_stage(
                name=name, version=version, stage=stage.value
            )
            logger.info("stage_transition", name=name, version=version, stage=stage)
            return True
        except Exception as exc:
            logger.error("stage_transition_failed", name=name, error=str(exc))
            return False

    def _model_exists(self, name: str) -> bool:
        client = self._get_mlflow_client()
        if not client:
            return False
        try:
            client.get_registered_model(name)
            return True
        except Exception:
            return False

    @staticmethod
    def _to_adapter_version(mv) -> AdapterVersion:
        return AdapterVersion(
            name=mv.name,
            version=mv.version,
            stage=ModelStage(mv.current_stage),
            run_id=mv.run_id or "",
            artifact_uri=mv.source or "",
            metrics={},
            tags=dict(mv.tags or {}),
            creation_timestamp=mv.creation_timestamp or 0,
        )


@lru_cache(maxsize=1)
def get_registry_client() -> ModelRegistryClient:
    return ModelRegistryClient()
