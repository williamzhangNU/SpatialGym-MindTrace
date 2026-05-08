"""Camera Relocalization task metrics — extends base with navigation stats."""

from __future__ import annotations

from typing import Any

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics

from .constants import ACTION_RE


class CameraRelocalizationMetrics(BaseTaskMetrics):
    """Metrics for the Camera Relocalization task.

    Adds scalars: avg_num_actions, avg_cost, done_rate, avg_efficiency,
                  avg_fov_iou.
    Adds per_env: action_sequence, num_actions, total_cost, submitted_done,
                  success, bfs_distance, fov_iou, summary.

    Consumes ``episode_info`` keys (provided by ``CameraRelocalizationEnv.episode_info``):
        | Key | Type | Meaning |
        |---|---|---|
        | ``per_env`` | ``list[dict]`` | One dict per env with the keys below. |
        | ``per_env[i].goal_pos`` | ``tuple[float, float]`` | Goal ``(x, y)`` in metres. |
        | ``per_env[i].goal_yaw_idx`` | ``int`` | Goal yaw bucket (0–3). |
        | ``per_env[i].bfs_distance`` | ``int`` | Optimal grid-step count from initial → goal pose. |
        | ``per_env[i].fov_iou`` | ``float`` | Weighted-FOV overlap at episode end (mutated in place by ``_get_dones``). |
    """

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        """Compute Camera Relocalization metrics from trajectories.

        Args:
            trajectories: Per-env turn dicts. Each turn has raw_text,
                parsed_action, reward, terminated, truncated, success.
            task_settings: Static task config (unused).
            episode_info: Per-env privileged info (e.g. bfs_distance, fov_iou).
        """
        result = super().compute(trajectories, task_settings, episode_info)
        if not trajectories:
            return result

        env_infos: list[dict[str, Any]] = (episode_info or {}).get("per_env", [])

        action_counts: list[int] = []
        total_cost: list[int] = []
        successes: list[bool] = []
        fov_ious: list[float] = []
        done_count = 0

        for i, traj in enumerate(trajectories):
            info = env_infos[i] if i < len(env_infos) else {}
            actions = [t["parsed_action"] for t in traj]
            real = self.real_turns(traj)
            nav_turns = [t for t in real if t["parsed_action"] != "done"]
            action_counts.append(len(nav_turns))

            # Cost = sum of |multiplier| over nav actions
            # (move_forward N = N; rotations = 1).
            env_cost = 0
            for t in nav_turns:
                m = ACTION_RE.search(t.get("raw_text", ""))
                env_cost += abs(int(m.group(2))) if m and m.group(2) else 1
            total_cost.append(env_cost)

            submitted_done = any(t["parsed_action"] == "done" for t in real)
            if submitted_done:
                done_count += 1

            success = submitted_done and traj[-1].get("success", False)
            successes.append(success)

            # fov_iou is written in-place into env_infos[i] by the env's
            # _get_dones at end-of-episode (mutable-reference pattern).
            fov_iou = float(info.get("fov_iou", 0.0))
            fov_ious.append(fov_iou)

            result.per_env.append({
                "env_id": i,
                "action_sequence": actions,
                "num_actions": len(nav_turns),
                "total_cost": env_cost,
                "submitted_done": submitted_done,
                "success": success,
                "bfs_distance": info.get("bfs_distance"),
                "fov_iou": fov_iou,
                "summary": {
                    "actions": len(nav_turns),
                    "cost": env_cost,
                    "optimal": info.get("bfs_distance"),
                    "fov_iou": f"{fov_iou:.2f}",
                },
            })

        n = len(trajectories)
        result.scalars["avg_num_actions"] = sum(action_counts) / n
        result.scalars["avg_cost"] = sum(total_cost) / n
        result.scalars["done_rate"] = done_count / n
        result.scalars["avg_fov_iou"] = sum(fov_ious) / n

        # Efficiency: optimal BFS cost / actual total cost, only for successful
        # envs with a recorded shortest path (1.0 = perfect).
        efficiencies = [
            env_infos[i]["bfs_distance"] / total_cost[i]
            for i in range(n)
            if successes[i]
            and i < len(env_infos)
            and env_infos[i].get("bfs_distance") is not None
            and total_cost[i] > 0
        ]
        result.scalars["avg_efficiency"] = (
            sum(efficiencies) / len(efficiencies) if efficiencies else 0.0
        )

        return result
