"""Camera Relocalization task metrics.

Computes navigation-specific metrics from trajectory data:
- Position error (metres): 2D Euclidean distance from final to goal position
- Heading error (degrees): angular difference between final and goal yaw
- Action efficiency: optimal BFS steps / actual steps taken
- Submit rate: fraction of envs where agent called submit
- Success rate: exact position + yaw match (computed by env, read from trajectory)
"""

from __future__ import annotations

from typing import Any

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics


class CameraRelocMetrics(BaseTaskMetrics):
    """Metrics for the Camera Relocalization task."""

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        """Compute Camera Relocalization metrics from trajectories.

        Args:
            trajectories: Per-env turn dicts. Each turn has parsed_action,
                reward, terminated, truncated, success.
            task_settings: Static task config (unused).
            episode_info: Per-env privileged info with keys:
                goal_pos, final_pos, goal_yaw_idx, final_yaw_idx, bfs_distance.
        """
        result = super().compute(trajectories, task_settings, episode_info)
        if not trajectories:
            return result

        env_infos: list[dict[str, Any]] = (episode_info or {}).get("per_env", [])

        pos_errors: list[float] = []
        heading_errors: list[float] = []
        efficiencies: list[float] = []
        submit_count = 0

        for i, traj in enumerate(trajectories):
            info = env_infos[i] if i < len(env_infos) else {}

            # Position error: 2D Euclidean
            gx, gy = info.get("goal_pos", (0.0, 0.0))
            fx, fy = info.get("final_pos", (0.0, 0.0))
            pos_err = ((fx - gx) ** 2 + (fy - gy) ** 2) ** 0.5
            pos_errors.append(pos_err)

            # Heading error: min angular diff across 4 cardinal directions
            g_yaw = info.get("goal_yaw_idx", 0)
            f_yaw = info.get("final_yaw_idx", 0)
            yaw_diff = abs(g_yaw - f_yaw) % 4
            heading_err = min(yaw_diff, 4 - yaw_diff) * 90.0
            heading_errors.append(heading_err)

            # Success from trajectory (env computes exact pos + yaw match)
            success = traj[-1].get("success", False) if traj else False

            # Submit rate: did agent call "submit"?
            actions = [t.get("parsed_action", "noop") for t in traj]
            submitted = "submit" in actions
            if submitted:
                submit_count += 1

            # Action efficiency: optimal / actual steps
            bfs_dist = info.get("bfs_distance", 1)
            actual_steps = len(traj)
            efficiency = bfs_dist / max(actual_steps, 1)
            efficiencies.append(efficiency)

            result.per_env.append({
                "position_error_m": round(pos_err, 3),
                "heading_error_deg": heading_err,
                "action_efficiency": round(efficiency, 3),
                "success": success,
                "submitted": submitted,
                "bfs_distance": bfs_dist,
                "actual_steps": actual_steps,
                "action_sequence": actions,
            })

        n = len(trajectories)
        result.scalars.update({
            "avg_position_error_m": sum(pos_errors) / n,
            "avg_heading_error_deg": sum(heading_errors) / n,
            "avg_action_efficiency": sum(efficiencies) / n,
            "submit_rate": submit_count / n,
        })

        return result
