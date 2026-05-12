"""Spatial Relation task metrics — constraint satisfaction and action efficiency."""

from __future__ import annotations

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics


class SpatialRelationMetrics(BaseTaskMetrics):
    """Metrics for the Spatial Relation task.

    Scalars: constraint_satisfaction_rate, full_solve_rate, avg_num_place,
             avg_efficiency, done_rate.
    Per-env: action_sequence, num_place, constraints_satisfied,
             total_constraints, submitted_done, success, summary.

    Consumes ``episode_info`` keys (provided by ``SpatialRelationEnv.episode_info``):
        | Key | Type | Meaning |
        |---|---|---|
        | ``constraint_texts`` | ``list[list[str]]`` | Natural-language constraints per env. |
        | ``num_constraints`` | ``list[int]`` | Number of constraints per env. |
    """

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        """Compute Spatial Relation metrics from trajectories."""
        result = super().compute(trajectories, task_settings, episode_info)
        if not trajectories:
            return result

        num_constraints_list = (episode_info or {}).get("num_constraints", [])

        place_counts: list[int] = []
        done_count = 0
        total_satisfied = 0
        total_constraints = 0

        for env_idx, traj in enumerate(trajectories):
            actions = [t["parsed_action"] for t in traj]
            real_actions = [t["parsed_action"] for t in self.real_turns(traj)]
            num_place = sum(1 for a in real_actions if a == "place")
            place_counts.append(num_place)

            submitted_done = "done" in real_actions
            if submitted_done:
                done_count += 1

            success = submitted_done and traj[-1].get("success", False)

            # Constraint satisfaction at episode end (from step info or all-or-nothing)
            n_total = num_constraints_list[env_idx] if env_idx < len(num_constraints_list) else 0
            last_status = traj[-1].get("constraint_satisfaction", None) if traj else None
            if last_status and env_idx < len(last_status):
                n_satisfied = sum(1 for s in last_status[env_idx] if s)
            else:
                n_satisfied = n_total if success else 0
            total_satisfied += n_satisfied
            total_constraints += n_total

            result.per_env.append({
                "env_id": env_idx,
                "action_sequence": actions,
                "num_place": num_place,
                "constraints_satisfied": n_satisfied,
                "total_constraints": n_total,
                "submitted_done": submitted_done,
                "success": success,
                "summary": {
                    "placements": num_place,
                    "satisfied": f"{n_satisfied}/{n_total}",
                },
            })

        n = len(trajectories)
        result.scalars["avg_num_place"] = sum(place_counts) / n
        result.scalars["done_rate"] = done_count / n
        result.scalars["constraint_satisfaction_rate"] = (
            total_satisfied / max(total_constraints, 1)
        )
        result.scalars["full_solve_rate"] = result.scalars["success_rate"]

        successful_counts = [
            place_counts[i] for i in range(n)
            if result.per_env[i]["success"] and place_counts[i] > 0
        ]
        result.scalars["avg_efficiency"] = (
            1.0 / (sum(successful_counts) / len(successful_counts))
            if successful_counts else 0.0
        )

        return result
