"""Tests for ``train/wandb_logging.py`` — shared rollout logger.

Pure parts only: scalar aggregates, env selection, table column shape.
``log_rollouts`` is exercised in its no-wandb-run path (silent no-op).
"""

from __future__ import annotations

from spatial_gym.train import Rollout, log_rollouts, summarize_rollouts
from spatial_gym.train.wandb_logging import (
    GALLERY_TABLE_COLUMNS,
    TRAJECTORY_TABLE_COLUMNS,
    TURN_TABLE_COLUMNS,
    build_image_gallery_table,
    build_trajectory_table,
    build_turn_table,
    select_diverse,
)


def _turn(*, turn: int = 0, parsed_action: str = "act", reward: float = 0.0,
          terminated: bool = False, truncated: bool = False, success: bool = False) -> dict:
    return {
        "turn": turn, "raw_text": f"raw-{turn}", "parsed_action": parsed_action,
        "reward": reward, "terminated": terminated, "truncated": truncated, "success": success,
    }


def _rollout(env_idx: int, variation_id: int, turns: list[dict], reward: float, success: bool) -> Rollout:
    return Rollout(
        env_idx=env_idx, variation_id=variation_id, conversation=[],
        turns=turns, reward=reward, success=success, turn_count=len(turns),
    )


def _fake_image():
    """Minimal PIL.Image stand-in (1×1 RGB) for table tests."""
    from PIL import Image
    return Image.new("RGB", (1, 1))


def test_summarize_empty_returns_empty_dict():
    """No rollouts → no keys (callers must not see NaN-producing 0/0)."""
    assert summarize_rollouts([]) == {}


def test_summarize_aggregates_match_hand_calc():
    rollouts = [
        _rollout(0, 0, [_turn(success=True, terminated=True)], reward=1.0, success=True),
        _rollout(1, 0, [_turn(parsed_action=""), _turn(success=False)], reward=0.0, success=False),
        _rollout(2, 1, [_turn(success=True, terminated=True)], reward=1.0, success=True),
    ]
    s = summarize_rollouts(rollouts)
    assert s["rollout/success_rate"] == 2 / 3
    assert s["rollout/mean_turns"] == 4 / 3
    assert s["rollout/max_turns"] == 2
    assert s["rollout/mean_reward"] == 2 / 3
    assert s["rollout/format_failure_rate"] == 1 / 4
    assert s["rollout/success_at_first"] == 2 / 3


def test_log_rollouts_noop_without_wandb_run(monkeypatch):
    """Caller must be able to drop ``if wandb.run:`` guards."""
    import wandb
    monkeypatch.setattr(wandb, "run", None)
    log_rollouts(
        [_rollout(0, 0, [_turn(success=True)], reward=1.0, success=True)],
        step=0, log_tables=True, log_gallery=True,
    )


def test_select_diverse_picks_one_per_variation():
    """K=2 B=4 → 8 rollouts; max_envs=2 → first rollout of each variation."""
    rollouts = [
        _rollout(i, variation_id=i // 4, turns=[_turn()], reward=0.0, success=False)
        for i in range(8)
    ]
    picked = select_diverse(rollouts, max_envs=2)
    assert [r.variation_id for _, r in picked] == [0, 1]
    assert [orig for orig, _ in picked] == [0, 4]   # original indices preserved


def test_select_diverse_caps_at_num_variations():
    """max_envs > num_variations: returns ≤ num_variations rows (no duplication)."""
    rollouts = [_rollout(i, variation_id=i // 4, turns=[_turn()], reward=0.0, success=False) for i in range(8)]
    picked = select_diverse(rollouts, max_envs=100)
    assert len(picked) == 2


def test_turn_table_shape_and_diversity():
    rollouts = [
        _rollout(0, 0, [_turn(turn=0), _turn(turn=1, success=True, terminated=True)],
                 reward=1.0, success=True),
        _rollout(1, 0, [_turn(turn=0)], reward=0.0, success=False),
        _rollout(2, 1, [_turn(turn=0)], reward=0.0, success=False),
    ]
    table = build_turn_table(rollouts, step=7, max_envs=4)
    assert table.columns == TURN_TABLE_COLUMNS
    # Diversity pick: env 0 (2 turns) + env 2 (1 turn) = 3 rows; env 1 dropped (same variation as env 0).
    assert len(table.data) == 3


def test_trajectory_table_caps_by_max_envs():
    rollouts = [
        _rollout(i, variation_id=0, turns=[_turn()], reward=0.5, success=False)
        for i in range(4)
    ]
    table = build_trajectory_table(rollouts, step=0, images_per_rollout=None, max_envs=4)
    assert table.columns == TRAJECTORY_TABLE_COLUMNS
    assert len(table.data) == 1   # all same variation → 1 row


def test_image_gallery_one_row_per_image():
    """Two envs × different image counts → row count = sum of image counts."""
    rollouts = [
        _rollout(0, 0, [_turn()], reward=0.0, success=False),
        _rollout(1, 1, [_turn()], reward=0.0, success=False),
    ]
    images = [[_fake_image(), _fake_image(), _fake_image()], [_fake_image(), _fake_image()]]
    table = build_image_gallery_table(rollouts, step=0, images_per_rollout=images, max_envs=4)
    assert table.columns == GALLERY_TABLE_COLUMNS
    assert len(table.data) == 5    # 3 + 2
