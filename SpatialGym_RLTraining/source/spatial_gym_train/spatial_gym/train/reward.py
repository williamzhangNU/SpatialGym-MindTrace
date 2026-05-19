"""Trajectory-level reward composition.

Pure functions over turn dicts (``TurnRecord`` schema, produced by both the
orchestrator and the rollout collector). Composes four terms via weights —
new shaping = one field + one term.

Forbidden imports: verl / openrlhf / trl / ray / spatial_gym.core (must stay
pure Python; the only cross-package dep is :mod:`spatial_gym.protocol`).
"""

from __future__ import annotations

from dataclasses import dataclass

from spatial_gym.protocol import NOOP

_STEP_PENALTY_PER_TURN: float = 0.01
_FORMAT_PENALTY_PER_TURN: float = 0.1


@dataclass
class TrainRewardCfg:
    """Weights for :func:`compute_trajectory_reward`. Adding a variant = adding a field.

    Attributes:
        w_env: Sum of env-side per-turn rewards. 0 = sparse mode.
        w_success: +1 bonus if terminal turn is success.
        w_step: Per-real-turn step penalty (magnitude ``_STEP_PENALTY_PER_TURN``).
        w_format: Per-parse-failure penalty (magnitude ``_FORMAT_PENALTY_PER_TURN``).

    NOTE:
        ``w_env > 0`` and ``w_success > 0`` can double-count success when the
        env's recipe already rewards it on the terminal turn (e.g. sparse mode).
        Typical pairings: sparse env → ``w_env=1, w_success=0``; dense env →
        both ``1``.
    """

    w_env: float = 1.0
    w_success: float = 0.0
    w_step: float = 0.0
    w_format: float = 0.0


def compute_trajectory_reward(turns: list[dict], cfg: TrainRewardCfg) -> float:
    """Weighted sum of env atom + 3 trajectory shaping terms.

    In:  ``turns`` = list of TurnRecord dicts. Inactive-env null-action filler
         turns are already filtered out upstream (collector only appends turns
         for envs that were active that step), so every ``parsed_action ==
         NOOP`` here is a genuine VLM parse failure — safe to penalise.
    Out: scalar reward for the whole rollout.
    """
    if not turns:
        return 0.0

    env_atom = sum(t.get("reward", 0.0) for t in turns)
    last = turns[-1]
    success_bonus = 1.0 if (last.get("success") and last.get("terminated")) else 0.0
    real_turns = sum(1 for t in turns if t.get("parsed_action") != NOOP)
    format_failures = len(turns) - real_turns

    return (
        cfg.w_env * env_atom
        + cfg.w_success * success_bonus
        - cfg.w_step * _STEP_PENALTY_PER_TURN * real_turns
        - cfg.w_format * _FORMAT_PENALTY_PER_TURN * format_failures
    )
