"""FD-MC metrics — per-action accuracy on top of the base metrics."""

from __future__ import annotations

from ...metrics import BaseTaskMetrics, RunMetrics


class ForwardDynamicsMCMetrics(BaseTaskMetrics):
    """Per-action accuracy on top of base success_rate / avg_reward; drops ``valid=False`` envs before all rate calculations."""

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        info = episode_info or {}
        valid = info.get("valid", [True] * len(trajectories))
        keep = [i for i, v in enumerate(valid) if v]
        n_invalid = len(trajectories) - len(keep)
        if n_invalid:
            trajectories = [trajectories[i] for i in keep]
            info = {k: [v[i] for i in keep] for k, v in info.items()}

        run = super().compute(trajectories, task_settings, info)
        run.scalars["n_invalid_envs"] = n_invalid
        action_names = info.get("action_name", [])

        per_action: dict[str, list[int]] = {}     # name -> [n_correct, n_total]
        per_env_rows: list[dict] = []
        for i, traj in enumerate(trajectories):
            if not traj:
                continue
            success = bool(traj[-1].get("success", False))
            name = action_names[i] if i < len(action_names) else "unknown"
            counts = per_action.setdefault(name, [0, 0])
            counts[0] += int(success)
            counts[1] += 1
            per_env_rows.append({
                "env_idx": keep[i],
                "action": name,
                "success": success,
                "raw_text": traj[-1].get("raw_text", ""),
                "parsed_action": traj[-1].get("parsed_action", ""),
            })

        run.per_env = per_env_rows
        for name, (correct, total) in per_action.items():
            run.scalars[f"acc_{name}"] = correct / total if total else 0.0
        return run
