"""Camera Relocalization task metrics.

Computes T6-specific metrics from trajectory data:
- Position error (metres): 2D Euclidean distance from final to goal position
- Heading error (degrees): angular difference between final and goal yaw
- Action efficiency: optimal BFS steps / actual steps
- Success rate: position < 1m AND heading <= 90°
"""

from __future__ import annotations

from typing import Any

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics


class CameraRelocMetrics(BaseTaskMetrics):
    """Metrics for Camera Relocalization (T6)."""

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        """Compute T6 metrics from trajectory records.

        Expected fields in ``episode_info`` per env:
            goal_pos: (x, y) goal position in local metres
            final_pos: (x, y) final agent position in local metres
            goal_yaw_idx: int [0-3] goal yaw index
            final_yaw_idx: int [0-3] final yaw index
            bfs_distance: int optimal BFS steps from init to goal
        """
        base = super().compute(trajectories, task_settings, episode_info)

        if not episode_info or not trajectories:
            return base

        env_infos: list[dict[str, Any]] = episode_info.get("per_env", [])
        if not env_infos:
            return base

        pos_errors: list[float] = []
        heading_errors: list[float] = []
        efficiencies: list[float] = []
        successes = 0
        per_env: list[dict[str, Any]] = []

        for i, info in enumerate(env_infos):
            gx, gy = info.get("goal_pos", (0.0, 0.0))
            fx, fy = info.get("final_pos", (0.0, 0.0))
            g_yaw = info.get("goal_yaw_idx", 0)
            f_yaw = info.get("final_yaw_idx", 0)
            bfs_dist = info.get("bfs_distance", 1)

            # Position error: 2D Euclidean
            pos_err = ((fx - gx) ** 2 + (fy - gy) ** 2) ** 0.5
            pos_errors.append(pos_err)

            # Heading error: min angular diff with 4 directions (0°, 90°, 180°, 270°)
            yaw_diff = abs(g_yaw - f_yaw) % 4
            heading_err = min(yaw_diff, 4 - yaw_diff) * 90.0  # degrees
            heading_errors.append(heading_err)

            # Action efficiency
            actual_steps = len(trajectories[i]) if i < len(trajectories) else 1
            efficiency = bfs_dist / max(actual_steps, 1)
            efficiencies.append(efficiency)

            # Success: position < 1m AND heading <= 90°
            success = pos_err < 1.0 and heading_err <= 90.0
            if success:
                successes += 1

            per_env.append({
                "position_error_m": round(pos_err, 3),
                "heading_error_deg": heading_err,
                "action_efficiency": round(efficiency, 3),
                "success": success,
                "bfs_distance": bfs_dist,
                "actual_steps": actual_steps,
            })

        n = len(env_infos)
        scalars = {
            **base.scalars,
            "avg_position_error_m": sum(pos_errors) / n,
            "avg_heading_error_deg": sum(heading_errors) / n,
            "avg_action_efficiency": sum(efficiencies) / n,
            "success_rate": successes / n,
        }

        return RunMetrics(scalars=scalars, per_env=per_env)
