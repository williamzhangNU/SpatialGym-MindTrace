"""Novel Path Discovery task metrics.

Score formula::

    score = success
          × (L_opt / used_steps)            # path efficiency, capped at 1.0
          × 1 / (1 + α · (turn_count − 1))  # turn efficiency, α = 0.05

Path-efficiency rewards shorter-than-demo solutions; turn-efficiency rewards
multi-action chaining over per-action turns.
"""

from __future__ import annotations

from typing import Any

from spatial_gym.core.metrics import BaseTaskMetrics, RunMetrics
from spatial_gym.core.utils.answer_tag import extract_answer_tag

from .constants import TURN_PENALTY_ALPHA


class NovelPathDiscoveryMetrics(BaseTaskMetrics):
    """Metrics for the Novel Path Discovery task.

    Adds scalars: avg_score, avg_path_eff, avg_turn_eff, avg_steps, avg_turns,
                  success_rate.
    Adds per_env: success, steps, turns, path_eff, turn_eff, score,
                  L_opt, L_demo, action_sequence, summary.

    Consumes ``episode_info["per_env"][i]``: ``L_opt``, ``L_demo``. Reads per-
    turn ``step_count`` / ``turn_count`` from the trajectory's ``extras`` subdict
    (env emits them via ``_step_info["extras"]``).
    """

    def compute(
        self,
        trajectories: list[list[dict]],
        task_settings: dict | None = None,
        episode_info: dict | None = None,
    ) -> RunMetrics:
        result = super().compute(trajectories, task_settings, episode_info)
        if not trajectories:
            return result

        env_infos: list[dict[str, Any]] = (episode_info or {}).get("per_env", [])

        scores: list[float] = []
        path_effs: list[float] = []
        turn_effs: list[float] = []
        steps_list: list[int] = []
        turns_list: list[int] = []
        successes: list[bool] = []

        for i, traj in enumerate(trajectories):
            info = env_infos[i] if i < len(env_infos) else {}
            L_opt = int(info.get("L_opt", 0))
            L_demo = int(info.get("L_demo", 0))

            action_sequence = [
                extract_answer_tag(t.get("raw_text", "")) or t.get("raw_text", "")
                for t in traj
            ]
            last_extras = traj[-1].get("extras", {}) if traj else {}
            # turn_count from env extras counts NOOP / parse-fail turns;
            # use ``len(traj)`` as the fallback (also includes every turn) so
            # the fallback matches that semantics. ``real_turns`` would filter
            # NOOP / parse-fail turns and inflate ``turn_eff``.
            turns = int(last_extras.get("turn_count", len(traj)))
            used_steps = int(last_extras.get("step_count", 0))
            success = bool(traj[-1].get("success", False)) if traj else False

            if success and used_steps > 0 and L_opt > 0:
                path_eff = min(L_opt / used_steps, 1.0)
            else:
                path_eff = 0.0
            turn_eff = 1.0 / (1.0 + TURN_PENALTY_ALPHA * max(turns - 1, 0))
            score = (1.0 if success else 0.0) * path_eff * turn_eff

            scores.append(score)
            path_effs.append(path_eff)
            turn_effs.append(turn_eff)
            steps_list.append(used_steps)
            turns_list.append(turns)
            successes.append(success)

            result.per_env.append({
                "env_id": i,
                "success": success,
                "steps": used_steps,
                "turns": turns,
                "path_eff": round(path_eff, 4),
                "turn_eff": round(turn_eff, 4),
                "score": round(score, 4),
                "L_opt": L_opt,
                "L_demo": L_demo,
                "action_sequence": action_sequence,
                "summary": {
                    "score": round(score, 3),
                    "steps": used_steps,
                    "turns": turns,
                    "L_opt": L_opt,
                    "L_demo": L_demo,
                },
            })

        n = len(trajectories)
        result.scalars["avg_score"] = sum(scores) / n
        result.scalars["avg_path_eff"] = sum(path_effs) / n
        result.scalars["avg_turn_eff"] = sum(turn_effs) / n
        result.scalars["avg_steps"] = sum(steps_list) / n
        result.scalars["avg_turns"] = sum(turns_list) / n
        result.scalars["success_rate"] = sum(successes) / n
        return result
