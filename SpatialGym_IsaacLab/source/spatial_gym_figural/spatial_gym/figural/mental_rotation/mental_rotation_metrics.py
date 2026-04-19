"""Mental Rotation task metrics — extends base with rotation-specific stats."""

from __future__ import annotations

import re

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics

_MULTIPLIER_RE = re.compile(r'(?:turntable|tilt|roll)[+-]\s*(\d+)?', re.IGNORECASE)


class MentalRotationMetrics(BaseTaskMetrics):
    """Metrics for the Mental Rotation task.

    Adds scalars: avg_num_actions, done_rate, noop_rate.
    Adds per_env: action_sequence, num_actions, submitted_done.
    """

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        """Compute Mental Rotation metrics from trajectories.

        Args:
            trajectories: Per-env turn dicts. Each turn has parsed_action,
                reward, terminated, truncated.
            task_settings: Static task config (e.g. rotation_step_deg).
            episode_info: Per-env privileged info (e.g. shortest_steps).
        """
        result = super().compute(trajectories, task_settings, episode_info)
        if not trajectories:
            return result

        shortest_steps = (episode_info or {}).get("shortest_steps", [])
        assert len(shortest_steps) == len(trajectories), "episode_info shortest_steps length must match trajectories"

        action_counts: list[int] = []
        total_cost: list[int] = []
        successes: list[bool] = []
        done_count = 0
        noop_count = 0
        total_actions = 0

        for env_idx, traj in enumerate(trajectories):
            actions = [t.get("parsed_action", "noop") for t in traj]
            rotation_actions = [a for a in actions if a not in ("noop", "done")]
            action_counts.append(len(rotation_actions))
            total_actions += len(traj)

            # Cost = sum of multipliers for rotation actions (each unit step = 1 cost)
            env_cost = 0
            for t in traj:
                a = t.get("parsed_action", "noop")
                if a not in ("noop", "done"):
                    m = _MULTIPLIER_RE.search(t.get("raw_text", ""))
                    env_cost += int(m.group(1)) if m and m.group(1) else 1
            total_cost.append(env_cost)

            noops = sum(1 for a in actions if a == "noop")
            noop_count += noops

            submitted_done = any(a == "done" for a in actions)
            if submitted_done:
                done_count += 1

            success = submitted_done and traj[-1].get("success", False)
            successes.append(success)

            per_env_record: dict = {
                "env_id": env_idx,
                "action_sequence": actions,
                "num_actions": len(rotation_actions),
                "total_cost": env_cost,
                "submitted_done": submitted_done,
                "success": success,
                "shortest_steps": shortest_steps[env_idx],
            }
            result.per_env.append(per_env_record)

        n = len(trajectories)
        result.scalars["avg_num_actions"] = sum(action_counts) / n
        result.scalars["avg_cost"] = sum(total_cost) / n
        result.scalars["done_rate"] = done_count / n
        result.scalars["noop_rate"] = noop_count / max(total_actions, 1)

        # Efficiency: optimal / actual cost, only for successful envs (1.0 = perfect)
        efficiencies = [
            shortest_steps[i] / total_cost[i]
            for i in range(n)
            if successes[i] and total_cost[i] > 0
        ]
        result.scalars["avg_efficiency"] = (
            sum(efficiencies) / len(efficiencies) if efficiencies else 0.0
        )

        return result
