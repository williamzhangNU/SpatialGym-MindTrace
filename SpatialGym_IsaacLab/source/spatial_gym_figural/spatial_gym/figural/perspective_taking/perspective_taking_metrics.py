"""Perspective Taking task metrics — extends base with action-count and efficiency stats."""

from __future__ import annotations

import re

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics

_MULTIPLIER_RE = re.compile(r'[+-](?:az|el)\s*(\d+)?', re.IGNORECASE)


class PerspectiveTakingMetrics(BaseTaskMetrics):
    """Metrics for the Perspective Taking task.

    Adds scalars: avg_num_actions, avg_cost, done_rate, avg_efficiency.
    Adds per_env: action_sequence, num_actions, total_cost, submitted_done, shortest_steps.
    """

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        """Compute Perspective Taking metrics from trajectories.

        Args:
            trajectories: Per-env turn dicts with parsed_action, raw_text, etc.
            task_settings: Static task config (e.g. difficulty, step_deg).
            episode_info: Per-env privileged info (e.g. shortest_steps).
        """
        result = super().compute(trajectories, task_settings, episode_info)
        if not trajectories:
            return result

        shortest_steps = (episode_info or {}).get("shortest_steps", [])
        assert len(shortest_steps) == len(trajectories), (
            "episode_info shortest_steps length must match trajectories"
        )

        action_counts: list[int] = []
        total_costs: list[int] = []
        successes: list[bool] = []
        done_count = 0

        for env_idx, traj in enumerate(trajectories):
            actions = [t.get("parsed_action", "") for t in traj]
            moves = [a for a in actions if a != "done"]
            action_counts.append(len(moves))

            # Cost = sum of unit-step multipliers over move actions
            env_cost = 0
            for t in traj:
                a = t.get("parsed_action", "")
                if a == "done":
                    continue
                m = _MULTIPLIER_RE.search(t.get("raw_text", ""))
                env_cost += int(m.group(1)) if m and m.group(1) else 1
            total_costs.append(env_cost)

            submitted_done = any(a == "done" for a in actions)
            if submitted_done:
                done_count += 1
            success = submitted_done and traj[-1].get("success", False)
            successes.append(success)

            result.per_env.append({
                "env_id": env_idx,
                "action_sequence": actions,
                "num_actions": len(moves),
                "total_cost": env_cost,
                "submitted_done": submitted_done,
                "success": success,
                "shortest_steps": shortest_steps[env_idx],
            })

        n = len(trajectories)
        result.scalars["avg_num_actions"] = sum(action_counts) / n
        result.scalars["avg_cost"] = sum(total_costs) / n
        result.scalars["done_rate"] = done_count / n

        # Efficiency: shortest_steps / (cost + 1 done), only for successful envs
        efficiencies = [
            shortest_steps[i] / (total_costs[i] + 1)
            for i in range(n)
            if successes[i]
        ]
        result.scalars["avg_efficiency"] = (
            sum(efficiencies) / len(efficiencies) if efficiencies else 0.0
        )

        return result
