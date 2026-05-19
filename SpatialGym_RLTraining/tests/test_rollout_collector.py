"""Tests for ``RolloutCollector`` — drives multi-turn rollouts → list[Rollout].

Uses a deterministic ``policy_fn`` (no VLM, no tokenizer) so the test runs in
milliseconds without Isaac Lab or HF.
"""

from __future__ import annotations

import random

from spatial_gym.train import (
    Rollout,
    RolloutCollector,
    SpatialGymVecEnv,
    TrainRewardCfg,
)


def _const_policy(action: str):
    """Return a policy that emits ``action`` for every conversation in the batch."""
    def fn(conversations):
        return [action] * len(conversations)
    return fn


def _random_policy(seed: int):
    rng = random.Random(seed)
    def fn(conversations):
        return [
            rng.choice(["act 1", "act 2", "done"]) for _ in conversations
        ]
    return fn


def test_collect_returns_one_rollout_per_env(fake_env):
    env = SpatialGymVecEnv(fake_env)
    collector = RolloutCollector(env, TrainRewardCfg())
    rollouts = collector.collect(_random_policy(seed=42), max_turns=4)
    assert len(rollouts) == env.num_envs
    assert all(isinstance(r, Rollout) for r in rollouts)


def test_variation_ids_grouped_by_num_repeats(fake_env):
    """B repeats per variation → envs 0..B-1 share variation_id 0, etc."""
    env = SpatialGymVecEnv(fake_env)  # 2 variations × 4 repeats
    collector = RolloutCollector(env, TrainRewardCfg())
    rollouts = collector.collect(_const_policy("done"), max_turns=2)

    var_ids = [r.variation_id for r in rollouts]
    # envs 0..3 → variation 0; envs 4..7 → variation 1
    assert var_ids == [0, 0, 0, 0, 1, 1, 1, 1]


def test_success_propagates_to_rollout(fake_env):
    """When the policy plays a winning sequence, ``rollout.success`` is True."""
    env = SpatialGymVecEnv(fake_env)
    collector = RolloutCollector(env, TrainRewardCfg(w_env=1.0))

    # Two-step deterministic policy: turn 0 → "act 1" everywhere, turn 1 → "done"
    step = {"n": 0}
    def policy(conversations):
        a = "act 1" if step["n"] == 0 else "done"
        step["n"] += 1
        return [a] * len(conversations)

    rollouts = collector.collect(policy, max_turns=4)
    # variation 0 goal=1 → envs 0..3 succeed; variation 1 goal=2 → envs 4..7 fail
    assert all(r.success for r in rollouts[:4])
    assert not any(r.success for r in rollouts[4:])
    # rewards via TrainRewardCfg(w_env=1.0) reflect env-side atom (1.0 on success)
    assert all(r.reward == 1.0 for r in rollouts[:4])
    assert all(r.reward == 0.0 for r in rollouts[4:])


def test_done_envs_dont_extend_conversation(fake_env):
    """Once an env terminates, its conversation length is frozen."""
    env = SpatialGymVecEnv(fake_env)
    collector = RolloutCollector(env, TrainRewardCfg())

    # Send "done" at turn 0 from env 0 only (others stay active).
    plan = [
        ["done"] + ["act 1"] * 7,  # turn 0
        ["act 1"] * 8,             # turn 1 (env 0 is inactive)
        ["act 1"] * 8,             # turn 2
    ]
    idx = {"i": 0}
    def policy(conversations):
        # SpatialGymVecEnv passes only active conversations; reconstruct from plan via active count.
        turn_plan = plan[idx["i"]]
        idx["i"] += 1
        return turn_plan[: len(conversations)]

    rollouts = collector.collect(policy, max_turns=3)
    # env 0 took 1 real turn before done; others took up to 3.
    assert rollouts[0].turn_count == 1
    assert all(r.turn_count >= 2 for r in rollouts[1:])


def test_turns_match_turnrecord_schema(fake_env):
    """Each turn dict has the keys produced by ``dataclasses.asdict(TurnRecord)``."""
    env = SpatialGymVecEnv(fake_env)
    collector = RolloutCollector(env, TrainRewardCfg())
    rollouts = collector.collect(_const_policy("done"), max_turns=1)
    assert rollouts[0].turns, "Expected at least one turn"
    keys = set(rollouts[0].turns[0].keys())
    expected = {"turn", "raw_text", "parsed_action", "reward", "terminated", "truncated", "success"}
    assert expected <= keys


def test_conversation_grows_with_turns(fake_env):
    """conversation length: 2 (system + user) + 2 per assistant turn (assistant + next user),
    minus the final next-user (omitted on terminal turn)."""
    env = SpatialGymVecEnv(fake_env)
    collector = RolloutCollector(env, TrainRewardCfg())
    rollouts = collector.collect(_const_policy("act 1"), max_turns=3)
    r = rollouts[0]
    # Matches orchestrator semantics: system + first user + (assistant + next user) × max_turns,
    # since the fake env's natural truncation happens at turn 5 (> 3) so none of the 3 turns
    # ends the episode. The dangling final-user message is harmless for loss (no assistant
    # follows it) and worth keeping for parity with eval-time conversation logs.
    assert len(r.conversation) == 1 + 1 + 3 + 3


def test_reward_uses_train_reward_cfg(fake_env):
    """The collector applies ``cfg`` to compute per-rollout reward."""
    env = SpatialGymVecEnv(fake_env)
    cfg = TrainRewardCfg(w_env=0.0, w_step=1.0)  # only step penalty fires
    collector = RolloutCollector(env, cfg)
    rollouts = collector.collect(_const_policy("act 1"), max_turns=3)
    # 3 real turns × 0.01 step penalty = -0.03
    assert abs(rollouts[0].reward + 0.03) < 1e-6
