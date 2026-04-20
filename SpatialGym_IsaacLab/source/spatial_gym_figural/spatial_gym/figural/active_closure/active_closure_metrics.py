"""Active Closure task metrics — identification accuracy and information-seeking behavior."""

from __future__ import annotations

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics


class ActiveClosureMetrics(BaseTaskMetrics):
    """Metrics for the Active Closure task.

    Scalars: accuracy, done_rate, avg_num_views, avg_num_reveals,
             view_diversity, avg_actions_to_done.
    Per-env: action_sequence, views_visited, num_reveals, submitted_done, correct, gt_category.
    """

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        """Compute Active Closure metrics from trajectories."""
        result = super().compute(trajectories, task_settings, episode_info)
        if not trajectories:
            return result

        episode_info = episode_info or {}
        gt_categories = episode_info.get("gt_category", ["unknown"] * len(trajectories))

        total_views = 0
        total_reveals = 0
        total_view_diversity = 0.0
        done_count = 0
        correct_count = 0
        actions_to_done: list[int] = []

        for env_idx, traj in enumerate(trajectories):
            actions = [t.get("parsed_action", "noop") for t in traj]

            num_views = sum(1 for a in actions if a == "view")
            num_reveals = sum(1 for a in actions if a == "reveal")
            views_visited = {
                t.get("raw_text", ""): True
                for t, a in zip(traj, actions) if a == "view"
            }
            submitted_done = any(a == "done" for a in actions)
            success = submitted_done and traj[-1].get("success", False)

            total_views += num_views
            total_reveals += num_reveals
            total_view_diversity += min(len(views_visited), 6) / 6.0

            if submitted_done:
                done_count += 1
                actions_to_done.append(next(i for i, a in enumerate(actions) if a == "done"))
                if success:
                    correct_count += 1

            result.per_env.append({
                "env_id": env_idx,
                "action_sequence": actions,
                "views_visited": num_views,
                "num_reveals": num_reveals,
                "submitted_done": submitted_done,
                "correct": success,
                "gt_category": gt_categories[env_idx] if env_idx < len(gt_categories) else "unknown",
            })

        n = len(trajectories)
        result.scalars["accuracy"] = correct_count / max(done_count, 1)
        result.scalars["done_rate"] = done_count / n
        result.scalars["avg_num_views"] = total_views / n
        result.scalars["avg_num_reveals"] = total_reveals / n
        result.scalars["view_diversity"] = total_view_diversity / n
        result.scalars["avg_actions_to_done"] = (
            sum(actions_to_done) / len(actions_to_done) if actions_to_done else 0.0
        )

        return result
