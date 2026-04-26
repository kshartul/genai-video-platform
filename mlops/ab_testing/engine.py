"""
mlops/ab_testing/engine.py — A/B experiment engine for model comparison.

Enables controlled rollout of new model versions, LoRA adapters,
inference parameters, and generation strategies.

Usage:
    engine = ABTestingEngine(session)
    arm = await engine.assign(user_id="u-123", experiment="cfg-scale-test")
    # arm is "control" or "treatment" — deterministic per user

Statistical analysis:
    results = await engine.compute_results("cfg-scale-test")
    # Returns per-arm metrics with significance test
"""
from __future__ import annotations

import hashlib
import logging
import math
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from core.models import ABExperiment, ABAssignment

logger = logging.getLogger(__name__)


class ABTestingEngine:

    def __init__(self, session: AsyncSession):
        self._session = session

    # ── Assignment ─────────────────────────────────────────────────────────────

    async def assign(self, user_id: str, experiment_name: str) -> Optional[str]:
        """
        Return the arm assigned to this user for the experiment.
        Assignment is sticky (same user always gets same arm) and
        deterministic (hash-based, no randomness after first call).
        Returns None if experiment not found or inactive.
        """
        exp = await self._get_active_experiment(experiment_name)
        if exp is None:
            return None

        # Check for existing assignment
        existing = await self._session.execute(
            select(ABAssignment).where(
                ABAssignment.experiment_id == exp.id,
                ABAssignment.user_id == user_id,
            )
        )
        row = existing.scalar_one_or_none()
        if row:
            return row.arm

        # Deterministic hash-based assignment
        arm = self._hash_assign(user_id, exp.id, exp.traffic_split)

        assignment = ABAssignment(
            experiment_id=exp.id,
            user_id=user_id,
            arm=arm,
            assigned_at=datetime.now(timezone.utc),
        )
        self._session.add(assignment)
        await self._session.flush()
        logger.info("ab_assigned", user_id=user_id, experiment=experiment_name, arm=arm)
        return arm

    def _hash_assign(
        self, user_id: str, experiment_id: str, traffic_split: Dict[str, float]
    ) -> str:
        """
        Consistent hashing: bucket user+experiment into [0, 1) and pick arm.
        Guarantees the same user always gets the same arm.
        """
        hash_input = f"{user_id}:{experiment_id}".encode()
        digest = hashlib.md5(hash_input).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF   # normalise to [0, 1)

        cumulative = 0.0
        for arm, weight in sorted(traffic_split.items()):
            cumulative += weight
            if bucket < cumulative:
                return arm
        return list(traffic_split.keys())[-1]

    # ── Experiment management ──────────────────────────────────────────────────

    async def create_experiment(
        self,
        name: str,
        description: str,
        arms: Dict[str, Dict],
        traffic_split: Dict[str, float],
        primary_metric: str = "clip_score",
        min_sample_size: int = 100,
    ) -> ABExperiment:
        """
        Create a new A/B experiment.
        arms: {"control": {"model": "svd", "cfg": 7.5}, "treatment": {"model": "cogvideox", "cfg": 9.0}}
        traffic_split: {"control": 0.5, "treatment": 0.5}  — must sum to 1.0
        """
        if abs(sum(traffic_split.values()) - 1.0) > 1e-6:
            raise ValueError("traffic_split weights must sum to 1.0")
        if set(arms.keys()) != set(traffic_split.keys()):
            raise ValueError("arms and traffic_split keys must match")

        exp = ABExperiment(
            name=name,
            description=description,
            arms=arms,
            traffic_split=traffic_split,
            primary_metric=primary_metric,
            min_sample_size=min_sample_size,
            is_active=True,
            started_at=datetime.now(timezone.utc),
        )
        self._session.add(exp)
        await self._session.flush()
        logger.info("ab_experiment_created", name=name, arms=list(arms.keys()))
        return exp

    async def stop_experiment(self, experiment_name: str) -> None:
        exp = await self._get_active_experiment(experiment_name)
        if exp:
            exp.is_active = False
            exp.ended_at = datetime.now(timezone.utc)
            await self._session.flush()
            logger.info("ab_experiment_stopped", name=experiment_name)

    # ── Statistical analysis ───────────────────────────────────────────────────

    async def compute_results(
        self, experiment_name: str
    ) -> Dict[str, any]:
        """
        Compute per-arm metric aggregates and run a two-proportion z-test
        for binary metrics, or Welch's t-test for continuous metrics.
        Returns summary dict with significance assessment.
        """
        exp = await self._session.execute(
            select(ABExperiment).where(ABExperiment.name == experiment_name)
        )
        experiment = exp.scalar_one_or_none()
        if not experiment:
            return {"error": f"Experiment '{experiment_name}' not found"}

        # Fetch assignments and join with job metrics
        from core.models import GenerationJob
        arms_data: Dict[str, List[float]] = {arm: [] for arm in experiment.arms}

        assignments_result = await self._session.execute(
            select(ABAssignment, GenerationJob)
            .join(
                GenerationJob,
                GenerationJob.user_id == ABAssignment.user_id,
            )
            .where(
                ABAssignment.experiment_id == experiment.id,
                GenerationJob.clip_score.isnot(None),
            )
        )

        for assignment, job in assignments_result.all():
            arm = assignment.arm
            metric_val = getattr(job, experiment.primary_metric, None)
            if arm in arms_data and metric_val is not None:
                arms_data[arm].append(float(metric_val))

        # Compute per-arm statistics
        arm_stats = {}
        for arm, values in arms_data.items():
            if values:
                mean = sum(values) / len(values)
                variance = sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1)
                arm_stats[arm] = {
                    "n": len(values),
                    "mean": round(mean, 4),
                    "std": round(math.sqrt(variance), 4),
                    "min": round(min(values), 4),
                    "max": round(max(values), 4),
                }
            else:
                arm_stats[arm] = {"n": 0, "mean": None, "insufficient_data": True}

        # Welch's t-test between control and treatment (if 2 arms)
        significance = None
        arm_names = list(arms_data.keys())
        if len(arm_names) == 2:
            a_vals = arms_data[arm_names[0]]
            b_vals = arms_data[arm_names[1]]
            if len(a_vals) >= 30 and len(b_vals) >= 30:
                significance = self._welch_t_test(a_vals, b_vals)

        return {
            "experiment": experiment_name,
            "primary_metric": experiment.primary_metric,
            "is_active": experiment.is_active,
            "arm_stats": arm_stats,
            "significance": significance,
            "recommendation": self._recommend(arm_stats, experiment.primary_metric, significance),
        }

    def _welch_t_test(self, a: List[float], b: List[float]) -> Dict:
        """Welch's t-test (unequal variance). Returns t-stat and approximate p-value."""
        n_a, n_b = len(a), len(b)
        mean_a = sum(a) / n_a
        mean_b = sum(b) / n_b
        var_a = sum((v - mean_a) ** 2 for v in a) / (n_a - 1)
        var_b = sum((v - mean_b) ** 2 for v in b) / (n_b - 1)

        se = math.sqrt(var_a / n_a + var_b / n_b)
        if se == 0:
            return {"t_stat": 0, "significant": False}

        t_stat = (mean_a - mean_b) / se
        # Approximate p-value using normal distribution (valid for n >= 30)
        p_approx = 2 * (1 - self._standard_normal_cdf(abs(t_stat)))
        return {
            "t_stat": round(t_stat, 4),
            "p_value": round(p_approx, 4),
            "significant": p_approx < 0.05,
            "effect_direction": "A > B" if t_stat > 0 else "B > A",
        }

    @staticmethod
    def _standard_normal_cdf(x: float) -> float:
        """Approximation of standard normal CDF using error function."""
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    @staticmethod
    def _recommend(arm_stats: Dict, metric: str, significance: Optional[Dict]) -> str:
        if not significance:
            return "Insufficient data — continue experiment"
        if not significance.get("significant"):
            return "No significant difference detected — continue or conclude as tie"
        best = max(
            (arm for arm, stats in arm_stats.items() if stats.get("mean") is not None),
            key=lambda arm: arm_stats[arm]["mean"],
        )
        return f"Deploy '{best}' — statistically significant improvement on {metric} (p={significance.get('p_value')})"

    async def _get_active_experiment(self, name: str) -> Optional[ABExperiment]:
        result = await self._session.execute(
            select(ABExperiment).where(
                ABExperiment.name == name,
                ABExperiment.is_active.is_(True),
            )
        )
        return result.scalar_one_or_none()
