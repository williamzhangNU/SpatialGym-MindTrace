"""Shared pytest fixtures — Isaac Lab-free fakes for unit tests.

These fakes implement only the ``BaseVLMEnv`` surface area that the training
layer actually uses (reset / step / num_envs / null_action / system_prompt /
sample_random_action). They MUST NOT import isaaclab — so unit tests run without
``AppLauncher``. Integration tests against the real Mental Rotation env live
elsewhere.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

# Make the in-repo extension importable without `pip install -e .`
_TRAIN_SRC = Path(__file__).resolve().parents[1] / "source" / "spatial_gym_train"
if str(_TRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(_TRAIN_SRC))

# Make spatial_gym.core importable
_CORE_SRC = (
    Path(__file__).resolve().parents[2]
    / "SpatialGym_IsaacLab" / "source" / "spatial_gym_core"
)
if str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))


@dataclass
class _FakeEnvCfg:
    """Stand-in for the ``cfg`` attribute that ``BaseSpatialEnv`` would expose."""
    num_variations: int = 2
    num_repeats: int = 4
    camera_height: int = 8
    camera_width: int = 8


class _FakeSpatialEnv:
    """Stand-in for ``BaseSpatialEnv`` — exposes ``num_envs`` + ``cfg``.

    Mirrors the real attribute layout (``vlm_env.env.cfg.num_repeats`` etc.) so
    ``SpatialGymVecEnv`` doesn't need to special-case the fake.
    """

    def __init__(self, cfg: _FakeEnvCfg) -> None:
        self.cfg = cfg
        self.num_envs = cfg.num_variations * cfg.num_repeats


@dataclass
class _FakeVLMEnvCfg:
    """Stand-in for ``VLMEnvCfg`` — only the fields the training layer touches."""
    action_set: list[str]
    system_prompt_template: str = "Take an action."


class FakeVLMEnv:
    """Deterministic VLM env stub mimicking ``BaseMultiTurnVLMEnv``.

    - K×B parallel envs (``num_variations × num_repeats``).
    - Per-env hidden goal int (depends only on ``variation_id`` → repeats share goal).
    - Action ``"act <n>"`` adds ``n`` to a per-env counter; ``"done"`` terminates.
    - Reward = 1.0 on the step that submits the correct counter via ``"done"``;
      else 0.0. Truncates at ``max_turns``.
    """

    def __init__(
        self, num_variations: int = 2, num_repeats: int = 4, max_turns: int = 5,
    ) -> None:
        self.env = _FakeSpatialEnv(_FakeEnvCfg(
            num_variations=num_variations, num_repeats=num_repeats,
        ))
        self.cfg = _FakeVLMEnvCfg(action_set=["act", "done"])
        self._max_turns = max_turns
        self._goals = [v + 1 for v in range(num_variations)]  # variation 0 → 1, var 1 → 2, …
        self._device = torch.device("cpu")
        self._reset_state()

    # -- BaseVLMEnv surface --

    @property
    def num_envs(self) -> int:
        return self.env.num_envs  # type: ignore[attr-defined]

    @property
    def null_action(self) -> str:
        return "noop"

    @property
    def action_set(self) -> list[str]:
        return ["noop", "act", "done"]

    def get_system_prompt(self) -> str:
        return self.cfg.system_prompt_template + "\nReply <answer>act N</answer> or <answer>done</answer>."

    def reset(self) -> tuple[dict, dict]:
        self._reset_state()
        obs = self._obs()
        info: dict = {"valid": [True] * self.num_envs}
        self.active_mask = list(info["valid"])
        return obs, info

    def step(self, text_actions: list[str]) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        assert len(text_actions) == self.num_envs
        # Inactive slots → null_action (mirrors BaseMultiTurnVLMEnv).
        sanitised = [a if self.active_mask[i] else self.null_action for i, a in enumerate(text_actions)]
        rewards = torch.zeros(self.num_envs)
        parsed: list[str] = []
        for i, a in enumerate(sanitised):
            tok = a.strip().lower()
            if tok.startswith("act"):
                rest = tok[3:].strip()
                try:
                    self._counter[i] += int(rest) if rest else 1
                    parsed.append("act")
                except ValueError:
                    parsed.append("noop")
            elif tok == "done":
                self._done[i] = True
                parsed.append("done")
                variation_id = i // self.env.cfg.num_repeats
                if self._counter[i] == self._goals[variation_id]:
                    rewards[i] = 1.0
            else:
                parsed.append("noop")

        self._turn += 1
        if self._turn >= self._max_turns:
            self._truncated[:] = [not d for d in self._done]
        terminated = torch.tensor(self._done, dtype=torch.bool)
        truncated = torch.tensor(self._truncated, dtype=torch.bool)
        done = [t or tr for t, tr in zip(self._done, self._truncated)]
        self.active_mask = [a and not d for a, d in zip(self.active_mask, done)]
        info = {
            "parsed_actions": parsed,
            "success": terminated & (rewards > 0),
        }
        return self._obs(), rewards, terminated, truncated, info

    def sample_random_action(self, env_idx: int, rng: random.Random) -> str:
        n = rng.choice([1, 2, 3])
        return rng.choice([f"act {n}", "done"])

    # -- internal --

    def _reset_state(self) -> None:
        n = self.num_envs
        self._counter = [0] * n
        self._done = [False] * n
        self._truncated = [False] * n
        self.active_mask = [True] * n
        self._turn = 0

    def _obs(self) -> dict:
        h, w = self.env.cfg.camera_height, self.env.cfg.camera_width
        text = [
            f"variation {i // self.env.cfg.num_repeats} counter {self._counter[i]}"
            for i in range(self.num_envs)
        ]
        image = [[np.zeros((h, w, 3), dtype=np.uint8)] for _ in range(self.num_envs)]
        return {"text": text, "image": image}


@pytest.fixture
def fake_env() -> FakeVLMEnv:
    """Default 2×4 = 8-env fake (num_variations=2, num_repeats=4)."""
    return FakeVLMEnv(num_variations=2, num_repeats=4)
