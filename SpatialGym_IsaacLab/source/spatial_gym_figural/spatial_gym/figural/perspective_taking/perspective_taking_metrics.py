"""Perspective Taking task metrics — extends base with action-count and efficiency stats."""

from __future__ import annotations

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics

from .constants import ACTION_RE


class PerspectiveTakingMetrics(BaseTaskMetrics):
    """Metrics for the Perspective Taking task.

    Adds scalars: avg_num_actions, avg_cost, done_rate, avg_efficiency.
    Adds per_env: action_sequence, num_actions, total_cost, submitted_done,
                  success, shortest_steps, summary.

    Consumes ``episode_info`` keys (provided by ``PerspectiveTakingEnv.episode_info``):
        | Key | Type | Meaning |
        |---|---|---|
        | ``target_az_deg`` | ``list[float]`` | Goal azimuth (agent-visible degrees). |
        | ``target_el_deg`` | ``list[float]`` | Goal elevation (agent-visible degrees). |
        | ``initial_agent_az_deg`` | ``list[float]`` | Agent's start azimuth. |
        | ``initial_agent_el_deg`` | ``list[float]`` | Agent's start elevation. |
        | ``shortest_steps`` | ``list[int]`` | Manhattan(az, el) + 1 for the ``done`` action. |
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
            actions = [t["parsed_action"] for t in traj]
            real = self.real_turns(traj)
            move_turns = [t for t in real if t["parsed_action"] != "done"]
            action_counts.append(len(move_turns))

            # Cost = sum of |multiplier| over move actions (each unit = 1 cell).
            env_cost = 0
            for t in move_turns:
                m = ACTION_RE.search(t.get("raw_text", ""))
                env_cost += abs(int(m.group(2))) if m and m.group(2) else 1
            total_costs.append(env_cost)

            submitted_done = any(t["parsed_action"] == "done" for t in real)
            if submitted_done:
                done_count += 1
            success = submitted_done and traj[-1].get("success", False)
            successes.append(success)

            result.per_env.append({
                "env_id": env_idx,
                "action_sequence": actions,
                "num_actions": len(move_turns),
                "total_cost": env_cost,
                "submitted_done": submitted_done,
                "success": success,
                "shortest_steps": shortest_steps[env_idx],
                "summary": {
                    "actions": len(move_turns),
                    "cost": env_cost,
                    "optimal": shortest_steps[env_idx],
                },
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
