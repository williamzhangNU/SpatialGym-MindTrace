"""Metrics — structured run metrics with scalar/per-env separation.

:class:`TurnRecord` is defined in :mod:`spatial_gym.protocol` and re-exported
here so existing ``from spatial_gym.core.metrics import TurnRecord`` imports
keep working.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spatial_gym.protocol import NOOP, TurnRecord

__all__ = ["BaseTaskMetrics", "RunMetrics", "TurnRecord"]


@dataclass
class RunMetrics:
    """Structured metrics for a run.

    Attributes:
        scalars: Aggregatable numeric metrics (e.g. success_rate, avg_reward).
            These can be blindly averaged across runs by analyze.py.
        per_env: Per-env detail dicts (e.g. action sequences, final errors).
            Not directly aggregatable — used for detailed analysis.
    """

    scalars: dict[str, float] = field(default_factory=dict)
    per_env: list[dict[str, Any]] = field(default_factory=list)


class BaseTaskMetrics:
    """Base metrics calculator. Subclass per task for task-specific metrics.

    Computes metrics purely from trajectory data (list of turn dicts),
    with no env or Isaac Lab dependency — usable offline by analyze.py.
    """

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        """Compute run metrics from trajectory records.

        Args:
            trajectories: Per-env list of turn dicts. Each turn dict has
                at minimum: reward, terminated, truncated.
            task_settings: Static task config (e.g. rotation_step_deg).
            episode_info: Per-env privileged info from env (e.g. shortest_steps).

        Returns:
            RunMetrics with base scalars (avg_reward, success_rate).
        """
        if not trajectories:
            return RunMetrics(scalars={"avg_reward": 0.0, "success_rate": 0.0})

        total_reward = 0.0
        total_steps = 0
        successes = 0
        for traj in trajectories:
            if not traj:
                continue
            traj_reward = sum(t.get("reward", 0.0) for t in traj)
            total_reward += traj_reward
            total_steps += len(traj)
            successes += int(bool(traj[-1].get("success", False)))

        return RunMetrics(
            scalars={
                "avg_reward": total_reward / max(total_steps, 1),
                "success_rate": successes / len(trajectories),
            },
        )

    @staticmethod
    def real_turns(traj: list[dict]) -> list[dict]:
        """Filter ``traj`` to turns whose text parsed into a real action.

        ``BaseMultiTurnVLMEnv`` writes ``NOOP`` for parse failures and as the inactive-env
        filler. Task-level metrics almost always want stats over real actions
        only — call this and never spell ``NOOP`` in subclasses.
        """
        return [t for t in traj if t.get("parsed_action") != NOOP]
