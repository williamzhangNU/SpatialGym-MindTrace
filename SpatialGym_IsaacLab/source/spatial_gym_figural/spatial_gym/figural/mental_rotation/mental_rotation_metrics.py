"""Mental Rotation task metrics — extends base with rotation-specific stats."""

from __future__ import annotations

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics

from .constants import ACTION_RE


class MentalRotationMetrics(BaseTaskMetrics):
    """Metrics for the Mental Rotation task.

    Adds scalars: avg_num_actions, avg_cost, done_rate, avg_efficiency.
    Adds per_env: action_sequence, num_actions, total_cost, submitted_done,
                  success, shortest_steps, summary.

    Consumes ``episode_info`` keys (provided by ``MentalRotationEnv.episode_info``):
        | Key | Type | Meaning |
        |---|---|---|
        | ``shortest_steps`` | ``list[int]`` | Optimal grid-step count from initial → goal pose. |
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
        assert len(shortest_steps) == len(trajectories), (
            "episode_info shortest_steps length must match trajectories"
        )

        action_counts: list[int] = []
        total_cost: list[int] = []
        successes: list[bool] = []
        done_count = 0

        for env_idx, traj in enumerate(trajectories):
            actions = [t["parsed_action"] for t in traj]
            real = self.real_turns(traj)
            rotation_turns = [t for t in real if t["parsed_action"] != "done"]
            action_counts.append(len(rotation_turns))

            # Cost = sum of |multiplier| over rotation actions (each unit = 1 cost).
            env_cost = 0
            for t in rotation_turns:
                m = ACTION_RE.search(t.get("raw_text", ""))
                env_cost += abs(int(m.group(2))) if m and m.group(2) else 1
            total_cost.append(env_cost)

            submitted_done = any(t["parsed_action"] == "done" for t in real)
            if submitted_done:
                done_count += 1

            success = submitted_done and traj[-1].get("success", False)
            successes.append(success)

            result.per_env.append({
                "env_id": env_idx,
                "action_sequence": actions,
                "num_actions": len(rotation_turns),
                "total_cost": env_cost,
                "submitted_done": submitted_done,
                "success": success,
                "shortest_steps": shortest_steps[env_idx],
                "summary": {
                    "actions": len(rotation_turns),
                    "cost": env_cost,
                    "optimal": shortest_steps[env_idx],
                },
            })

        n = len(trajectories)
        result.scalars["avg_num_actions"] = sum(action_counts) / n
        result.scalars["avg_cost"] = sum(total_cost) / n
        result.scalars["done_rate"] = done_count / n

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
