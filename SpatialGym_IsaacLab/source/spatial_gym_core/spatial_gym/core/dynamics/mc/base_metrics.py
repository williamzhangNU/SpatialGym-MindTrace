"""Shared metrics base for MC dynamics forms (FD-MC, ID-MC).

Concrete subclasses just override label-naming class attributes; the
drop-invalid + per-action-accuracy + per-env-row logic is identical across
forms and lives here.
"""

from __future__ import annotations

import string
from typing import ClassVar

from ...metrics import BaseTaskMetrics, RunMetrics


class BaseDynamicsMCMetrics(BaseTaskMetrics):
    """Drop-invalid + acc_<action> + per-env rows. Form-specific naming via class vars.

    Consumes from ``episode_info``:
        - ``valid: list[bool]`` — invalid envs dropped from scalar rates.
        - ``correct_index: list[int]`` — GT slot per env.
        - ``<info_action_key>: list[str]`` — GT action / path name per env.

    Adds scalars: ``success_rate / avg_reward / n_invalid_envs / acc_<name>``.
    """

    #: episode_info key holding the GT action/path name.
    info_action_key: ClassVar[str] = "action_name"
    #: per_env row field for the GT action/path name.
    per_env_action_field: ClassVar[str] = "action"
    #: per_env row field for the GT letter.
    per_env_correct_field: ClassVar[str] = "correct_answer"
    #: per_env row field for the picked letter.
    per_env_picked_field: ClassVar[str] = "parsed_action"
    #: summary sub-dict field name (mirrors per_env_action_field by default).
    summary_action_field: ClassVar[str] = "action"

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

        # Base scalars (success_rate, avg_reward) exclude invalid envs.
        run = super().compute(kept_trajectories, task_settings, kept_info)
        run.scalars["n_invalid_envs"] = n_invalid

        action_names = all_info.get(self.info_action_key, [])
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
            picked = traj[-1].get("parsed_action", "") if traj else ""
            if valid[i] and traj:
                counts = per_action.setdefault(name, [0, 0])
                counts[0] += int(success)
                counts[1] += 1
            per_env_rows.append({
                "env_idx": i,
                "valid": bool(valid[i]),
                self.per_env_action_field: name,
                "success": success,
                self.per_env_correct_field: correct_letter,
                self.per_env_picked_field: picked,
                "raw_text": raw_text,
                "summary": {
                    self.summary_action_field: name,
                    "correct": correct_letter,
                    "picked": picked or "?",
                },
            })

        run.per_env = per_env_rows
        for name, (correct, total) in per_action.items():
            run.scalars[f"acc_{name}"] = correct / total if total else 0.0
        return run
