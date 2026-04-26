"""
services/repository/job_repository.py — Async repository for generation jobs.

Thin data-access layer: all SQL stays here, services stay SQL-free.
Uses SQLAlchemy 2.x async ORM with typed mapped columns.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import select, update, func
from sqlalchemy.ext.asyncio import AsyncSession

from core.models import GenerationJob, JobStatusDB, InferenceModeDB
from api.schemas.inference import JobStatus, InferenceMode

logger = logging.getLogger(__name__)


def _to_db_status(s: JobStatus) -> JobStatusDB:
    return JobStatusDB(s.value)

def _to_db_mode(m: InferenceMode) -> InferenceModeDB:
    return InferenceModeDB(m.value)


class JobRepository:
    """All database operations for GenerationJob."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(
        self,
        job_id: str,
        user_id: str,
        mode: InferenceMode,
        request_payload: dict,
        celery_task_id: str,
        priority: int = 1,
        prompt: Optional[str] = None,
    ) -> GenerationJob:
        job = GenerationJob(
            id=job_id,
            user_id=user_id,
            celery_task_id=celery_task_id,
            status=JobStatusDB.QUEUED,
            mode=_to_db_mode(mode),
            prompt=prompt,
            request_payload=request_payload,
            priority=priority,
        )
        self._session.add(job)
        await self._session.flush()
        logger.info("job_created", job_id=job_id, mode=mode, user_id=user_id)
        return job

    async def get_by_id(self, job_id: str) -> Optional[GenerationJob]:
        result = await self._session.execute(
            select(GenerationJob).where(GenerationJob.id == job_id)
        )
        return result.scalar_one_or_none()

    async def get_by_id_and_user(
        self, job_id: str, user_id: str
    ) -> Optional[GenerationJob]:
        result = await self._session.execute(
            select(GenerationJob)
            .where(GenerationJob.id == job_id, GenerationJob.user_id == user_id)
        )
        return result.scalar_one_or_none()

    async def list_for_user(
        self,
        user_id: str,
        limit: int = 20,
        offset: int = 0,
        status_filter: Optional[JobStatus] = None,
        mode_filter: Optional[InferenceMode] = None,
    ) -> List[GenerationJob]:
        stmt = (
            select(GenerationJob)
            .where(GenerationJob.user_id == user_id)
            .order_by(GenerationJob.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        if status_filter:
            stmt = stmt.where(GenerationJob.status == _to_db_status(status_filter))
        if mode_filter:
            stmt = stmt.where(GenerationJob.mode == _to_db_mode(mode_filter))
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def update_status(
        self,
        job_id: str,
        status: JobStatus,
        error_message: Optional[str] = None,
    ) -> None:
        values: dict = {"status": _to_db_status(status)}
        if error_message:
            values["error_message"] = error_message
        if status == JobStatus.COMPLETED:
            values["completed_at"] = datetime.now(timezone.utc)
        await self._session.execute(
            update(GenerationJob).where(GenerationJob.id == job_id).values(**values)
        )

    async def update_result(
        self,
        job_id: str,
        output_video_url: str,
        output_thumbnail_url: str,
        processing_time_s: float,
        model_id: Optional[str] = None,
        adapter_id: Optional[str] = None,
        num_frames: Optional[int] = None,
        fps: Optional[int] = None,
    ) -> None:
        await self._session.execute(
            update(GenerationJob)
            .where(GenerationJob.id == job_id)
            .values(
                status=JobStatusDB.COMPLETED,
                output_video_url=output_video_url,
                output_thumbnail_url=output_thumbnail_url,
                processing_time_s=processing_time_s,
                model_id=model_id,
                adapter_id=adapter_id,
                num_frames=num_frames,
                fps=fps,
                completed_at=datetime.now(timezone.utc),
            )
        )

    async def update_eval_metrics(
        self,
        job_id: str,
        clip_score: Optional[float] = None,
        ssim_mean: Optional[float] = None,
        temporal_consistency: Optional[float] = None,
    ) -> None:
        values = {
            k: v for k, v in {
                "clip_score": clip_score,
                "ssim_mean": ssim_mean,
                "temporal_consistency": temporal_consistency,
            }.items() if v is not None
        }
        if values:
            await self._session.execute(
                update(GenerationJob).where(GenerationJob.id == job_id).values(**values)
            )

    async def count_by_status(self, user_id: Optional[str] = None) -> dict:
        """Return counts grouped by status — used for dashboard metrics."""
        stmt = select(GenerationJob.status, func.count().label("n")).group_by(GenerationJob.status)
        if user_id:
            stmt = stmt.where(GenerationJob.user_id == user_id)
        result = await self._session.execute(stmt)
        return {row.status.value: row.n for row in result.all()}

    async def get_queue_depth(self) -> int:
        result = await self._session.execute(
            select(func.count()).where(
                GenerationJob.status.in_([JobStatusDB.QUEUED, JobStatusDB.PROCESSING])
            )
        )
        return result.scalar_one() or 0
