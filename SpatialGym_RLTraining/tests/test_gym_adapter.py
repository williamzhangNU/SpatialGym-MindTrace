"""Tests for ``SpatialGymVecEnv`` — the BaseVLMEnv → batched vec-env adapter."""

from __future__ import annotations

import torch

from spatial_gym.train import SpatialGymVecEnv


def test_reset_returns_batched_obs(fake_env):
    env = SpatialGymVecEnv(fake_env)
    obs, info = env.reset()

    assert env.num_envs == 8
    assert len(obs["text"]) == 8
    assert len(obs["image"]) == 8
    # All envs active right after reset
    assert env.active_mask == [True] * 8
    assert "valid" in info


def test_step_returns_per_env_rewards(fake_env):
    env = SpatialGymVecEnv(fake_env)
    env.reset()

    obs, rewards, terminated, truncated, info = env.step(["act 1"] * env.num_envs)
    assert rewards.shape == (env.num_envs,)
    assert terminated.shape == (env.num_envs,)
    assert truncated.shape == (env.num_envs,)
    assert len(obs["text"]) == env.num_envs


def test_active_mask_updates_on_done(fake_env):
    """Envs that terminate via ``done`` are deactivated; remaining envs stay active."""
    env = SpatialGymVecEnv(fake_env)
    env.reset()

    # variation 0 goal = 1; envs 0..3 share that goal.
    # Send "done" only from env 0; counter is still 0 ≠ goal → terminated, no reward.
    actions = [env.null_action] * env.num_envs
    actions[0] = "done"
    _, _, terminated, _, _ = env.step(actions)
    assert bool(terminated[0]) is True
    assert env.active_mask[0] is False
    assert all(env.active_mask[1:]) is True


def test_inactive_envs_receive_null_action(fake_env):
    """After an env is deactivated, subsequent steps treat its action as a noop.

    Guards against double-counting if the caller forgets to send null_action for
    finished envs — the wrapper must mirror the orchestrator behaviour.
    """
    env = SpatialGymVecEnv(fake_env)
    env.reset()
    actions = [env.null_action] * env.num_envs
    actions[0] = "done"
    env.step(actions)
    # Now env 0 is inactive. Pretend the caller sends "act 5" anyway.
    actions = [env.null_action] * env.num_envs
    actions[0] = "act 5"
    obs, rewards, terminated, truncated, info = env.step(actions)
    # No reward, env 0 stays terminated (latched), counter shouldn't have advanced.
    assert bool(terminated[0]) is True
    assert "counter 0" in obs["text"][0]


def test_system_prompt_exposed(fake_env):
    env = SpatialGymVecEnv(fake_env)
    assert "<answer>" in env.system_prompt


def test_same_variation_same_initial_state(fake_env):
    """GRPO invariant: B repeats of one variation must start identical.

    The real Mental Rotation env has a randomised goal; this test pins that the
    wrapper does not introduce any per-env divergence on top of what the env
    provides. (For the real env, the same test lives as an integration test.)
    """
    env = SpatialGymVecEnv(fake_env)
    obs, _ = env.reset()
    # repeats=4, so envs 0..3 are variation 0, envs 4..7 are variation 1.
    assert obs["text"][0] == obs["text"][1] == obs["text"][2] == obs["text"][3]
    assert obs["text"][4] != obs["text"][0]


def test_correct_done_yields_reward(fake_env):
    """Sanity: the fake env actually rewards a correct ``done`` — protects later tests."""
    env = SpatialGymVecEnv(fake_env)
    env.reset()
    # variation 0 goal = 1: act 1 then done.
    env.step(["act 1"] * env.num_envs)
    _, rewards, _, _, _ = env.step(["done"] * env.num_envs)
    # Envs 0..3 (variation 0, goal 1) should get reward; envs 4..7 (var 1, goal 2) not.
    assert torch.allclose(rewards[:4], torch.ones(4))
    assert torch.allclose(rewards[4:], torch.zeros(4))
