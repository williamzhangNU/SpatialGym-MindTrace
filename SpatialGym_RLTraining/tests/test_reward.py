"""Tests for ``train/reward.py`` — trajectory-level reward composition.

See docs/training/02-directory-structure.md §3 ``reward.py`` for the two-layer
design: env-side atoms (per-task registry, surfaced via ``turn.reward``) + this
file's trajectory-level shaping (success bonus / step penalty / format penalty).
"""

from __future__ import annotations

from spatial_gym.train import TrainRewardCfg, compute_trajectory_reward


def _turn(parsed_action: str = "act", reward: float = 0.0, **overrides) -> dict:
    """Build a turn dict matching ``dataclasses.asdict(TurnRecord)`` shape.

    Inlined rather than imported so this test stays Isaac-Lab-free — importing
    ``spatial_gym.core.metrics`` triggers ``spatial_gym.core.__init__`` which
    transitively imports ``isaaclab`` via ``utils.preview``.
    """
    return {
        "turn": overrides.get("turn", 0),
        "raw_text": overrides.get("raw_text", "act 1"),
        "parsed_action": parsed_action,
        "reward": reward,
        "terminated": overrides.get("terminated", False),
        "truncated": overrides.get("truncated", False),
        "success": overrides.get("success", False),
    }


def test_default_cfg_zero_weights_yields_env_atom_only():
    """``w_env=1`` default with all shaping weights 0 means total = sum env atoms."""
    cfg = TrainRewardCfg()  # all shaping weights default 0; w_env default 1
    turns = [_turn(reward=0.1), _turn(reward=0.2), _turn(reward=0.7, success=True, terminated=True)]
    total = compute_trajectory_reward(turns, cfg)
    assert abs(total - 1.0) < 1e-6


def test_success_bonus_added_once_at_terminal():
    cfg = TrainRewardCfg(w_env=0.0, w_success=1.0)
    turns = [_turn(reward=99), _turn(reward=99, success=True, terminated=True)]
    # env atoms masked by w_env=0; only the success bonus on the terminal turn fires.
    total = compute_trajectory_reward(turns, cfg)
    assert total == 1.0


def test_step_penalty_per_real_turn():
    """Step penalty is paid per real-action turn (parsed_action != NOOP)."""
    cfg = TrainRewardCfg(w_env=0.0, w_step=1.0)  # penalty is signed: positive w_step → -w_step per real turn
    turns = [_turn(parsed_action="act"), _turn(parsed_action="noop"), _turn(parsed_action="act")]
    total = compute_trajectory_reward(turns, cfg)
    assert total == -2 * 0.01  # 2 real turns × step_penalty_per_turn=0.01


def test_format_penalty_per_unparseable_turn():
    cfg = TrainRewardCfg(w_env=0.0, w_format=1.0)
    turns = [_turn(parsed_action="noop", raw_text="garbage"), _turn(parsed_action="act")]
    total = compute_trajectory_reward(turns, cfg)
    assert total == -0.1  # 1 noop × format_penalty_per_turn=0.1


def test_mask_env_atom_via_w_env_zero():
    """``w_env=0`` is the same code path as 'sparse' — guards against split impls."""
    cfg = TrainRewardCfg(w_env=0.0, w_success=1.0)
    turns = [_turn(reward=42), _turn(reward=42, success=True, terminated=True)]
    total = compute_trajectory_reward(turns, cfg)
    assert total == 1.0


def test_weighted_combination():
    """Weighted sum of all four components matches the spec on paper."""
    cfg = TrainRewardCfg(w_env=1.0, w_success=0.5, w_step=2.0, w_format=1.0)
    turns = [
        _turn(parsed_action="act", reward=0.1),                    # +0.1, -0.02
        _turn(parsed_action="noop", reward=0.0, raw_text="garb"),  # -0.1 format
        _turn(parsed_action="act", reward=0.4, success=True, terminated=True),  # +0.4, -0.02, +0.5
    ]
    expected = (0.1 + 0.0 + 0.4) - 2 * 0.02 - 0.1 + 0.5
    total = compute_trajectory_reward(turns, cfg)
    assert abs(total - expected) < 1e-6


def test_empty_trajectory_returns_zero():
    cfg = TrainRewardCfg()
    assert compute_trajectory_reward([], cfg) == 0.0


def test_success_bonus_not_applied_on_truncation():
    """Truncated (max-turn cutoff) is not a success — no bonus."""
    cfg = TrainRewardCfg(w_env=0.0, w_success=1.0)
    turns = [_turn(reward=0.0, truncated=True, success=False)]
    assert compute_trajectory_reward(turns, cfg) == 0.0
