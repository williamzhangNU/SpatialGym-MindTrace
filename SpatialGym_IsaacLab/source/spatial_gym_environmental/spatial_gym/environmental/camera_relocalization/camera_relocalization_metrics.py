"""Camera Relocalization task metrics.

Computes navigation-specific metrics from trajectory data:
- Success rate: exact position + yaw match (from trajectory).
- Done rate: fraction of envs where the agent called ``done``.
- Action efficiency: optimal BFS steps / actual steps taken.

Note:
    Position / heading errors require final agent state, which is not
    available in the current orchestrator data flow (``episode_info`` is
    called at reset, not at episode end). These can be added once the
    orchestrator supports end-of-episode info collection.
"""

from __future__ import annotations

from typing import Any

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics


class CameraRelocalizationMetrics(BaseTaskMetrics):
    """Metrics for the Camera Relocalization task."""

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        """Compute Camera Relocalization metrics from trajectories.

        Args:
            trajectories: Per-env turn dicts. Each turn has ``parsed_action``,
                ``reward``, ``terminated``, ``truncated``, ``success``.
            task_settings: Static task config (unused).
            episode_info: Per-env privileged info with keys
                ``goal_pos``, ``goal_yaw_idx``, ``bfs_distance``.

        Returns:
            Populated :class:`RunMetrics` with per-env entries and aggregate
            scalars.
        """
        result = super().compute(trajectories, task_settings, episode_info)
        if not trajectories:
            return result

        env_infos: list[dict[str, Any]] = (episode_info or {}).get("per_env", [])

        efficiencies: list[float] = []
        done_count = 0

        for i, traj in enumerate(trajectories):
            info = env_infos[i] if i < len(env_infos) else {}

            # Success from trajectory (env computes exact pos + yaw match)
            success = traj[-1].get("success", False) if traj else False

            # Done rate: did the agent call "done"?
            actions = [t.get("parsed_action", "noop") for t in traj]
            called_done = "done" in actions
            if called_done:
                done_count += 1

            # Action efficiency: optimal / actual steps
            bfs_dist = info.get("bfs_distance", 1)
            actual_steps = len(traj)
            efficiency = bfs_dist / max(actual_steps, 1)
            efficiencies.append(efficiency)

            result.per_env.append({
                "success": success,
                "called_done": called_done,
                "bfs_distance": bfs_dist,
                "actual_steps": actual_steps,
                "action_efficiency": round(efficiency, 3),
                "action_sequence": actions,
            })

        n = len(trajectories)
        result.scalars.update({
            "avg_action_efficiency": sum(efficiencies) / n,
            "done_rate": done_count / n,
        })

        return result
