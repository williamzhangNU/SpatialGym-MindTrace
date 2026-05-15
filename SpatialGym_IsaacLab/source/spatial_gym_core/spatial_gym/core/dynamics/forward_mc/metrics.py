"""FD-MC metrics — per-action accuracy on top of the base metrics."""

from __future__ import annotations

import string

from ...metrics import BaseTaskMetrics, RunMetrics


class ForwardDynamicsMCMetrics(BaseTaskMetrics):
    """Metrics for the Forward-Dynamics MCQ task form.

    Adds scalars: ``acc_<action_name>`` (per-action accuracy), ``n_invalid_envs``.
    Adds per_env: action, success, correct_answer, parsed_action, raw_text,
                  valid, summary.

    Drops ``valid=False`` envs before all rate calculations (success_rate /
    avg_reward / acc_*).

    Consumes ``episode_info`` keys (provided by ``ForwardDynamicsMCEnv.episode_info``):
        | Key | Type | Meaning |
        |---|---|---|
        | ``correct_index`` | ``list[int]`` | GT index in the shuffled candidates list (translated to a letter via ``string.ascii_uppercase``). |
        | ``action_name`` | ``list[str]`` | Human-readable label for the rolled-out action path. |
        | ``num_choices`` | ``list[int]`` | Candidates per env (1 + num_distractors). |
        | ``valid`` | ``list[bool]`` | ``False`` if rollout failed mid-path; row dropped from rate calculations. |
    """

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        all_info = episode_info or {}
        valid = list(all_info.get("valid", [True] * len(trajectories)))
        keep = [i for i, v in enumerate(valid) if v]
        n_invalid = len(trajectories) - len(keep)
        kept_trajectories = [trajectories[i] for i in keep]
        kept_info = {k: [v[i] for i in keep] for k, v in all_info.items()}

        # Scalar aggregation (success_rate, avg_reward, acc_*) excludes invalid envs.
        run = super().compute(kept_trajectories, task_settings, kept_info)
        run.scalars["n_invalid_envs"] = n_invalid

        action_names = all_info.get("action_name", [])
        correct_indices = all_info.get("correct_index", [])
        per_action: dict[str, list[int]] = {}  # name -> [n_correct, n_total]
        per_env_rows: list[dict] = []
        for i, traj in enumerate(trajectories):
            name = action_names[i] if i < len(action_names) else "unknown"
            correct_letter = (
                string.ascii_uppercase[correct_indices[i]]
                if i < len(correct_indices) else "?"
            )
            success = bool(traj[-1].get("success", False)) if traj else False
            raw_text = traj[-1].get("raw_text", "") if traj else ""
            parsed = traj[-1].get("parsed_action", "") if traj else ""
            if valid[i] and traj:
                counts = per_action.setdefault(name, [0, 0])
                counts[0] += int(success)
                counts[1] += 1
            per_env_rows.append({
                "env_idx": i,
                "valid": bool(valid[i]),
                "action": name,
                "success": success,
                "correct_answer": correct_letter,
                "parsed_action": parsed,
                "raw_text": raw_text,
                "summary": {
                    "action": name,
                    "correct": correct_letter,
                    "picked": parsed or "?",
                },
            })

        run.per_env = per_env_rows
        for name, (correct, total) in per_action.items():
            run.scalars[f"acc_{name}"] = correct / total if total else 0.0
        return run
