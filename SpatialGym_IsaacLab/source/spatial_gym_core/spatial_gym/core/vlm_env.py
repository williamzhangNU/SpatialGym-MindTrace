"""BaseVLMEnv — text/image VLM wrapper around a tensor-based BaseSpatialEnv."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import torch

from .utils.seed import derive_seed
from .vlm_env_cfg import NOOP, VLMEnvCfg

if TYPE_CHECKING:
    from .base_env import BaseSpatialEnv

IMAGE_PLACEHOLDER = "<IMAGE>"


class BaseVLMEnv:
    """Text/image VLM wrapper around a tensor-based ``BaseSpatialEnv``.

    A hidden ``NOOP`` sits at index 0 of :pyattr:`action_set`. It serves as
    the ``null_action`` filler for inactive envs and as the parse-failure
    fallback. Agents are never told about ``NOOP`` and should never emit it.

    Subclass hooks: ``parse_action``, ``format_observation``,
    ``sample_random_action``. ``_extract_images`` is also overridable for
    envs that emit multiple images per step.
    """

    def __init__(self, env: BaseSpatialEnv, cfg: VLMEnvCfg) -> None:
        self.env = env
        self.cfg = cfg
        self._parse_ok: list[bool] = [True] * self.num_envs
        # Seeded RNG for sample_random_action — reproducible across runs.
        self._rng = random.Random(derive_seed(env.cfg.seed, "sample_random_action"))

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def action_set(self) -> list[str]:
        """``NOOP`` at index 0, then task actions."""
        return [NOOP, *self.cfg.action_set]

    @property
    def null_action(self) -> str:
        return NOOP

    @property
    def task_name(self) -> str:
        spec = getattr(self.env, "spec", None)
        if spec is not None and spec.id:
            return spec.id
        return self.env.__class__.__name__

    def reset(self) -> tuple[dict, dict]:
        """Reset env — first obs has no parse history, so always uses ``format_observation``."""
        obs, info = self.env.reset()
        self._parse_ok = [True] * self.num_envs
        return {
            "image": self._extract_images(obs),
            "text": [self.format_observation(i, info) for i in range(self.num_envs)],
        }, info

    def step(
        self, text_actions: list[str],
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        tensor, parsed_actions = self._text_to_tensor(text_actions)
        obs, rewards, terminated, truncated, info = self.env.step(tensor)
        info["parsed_actions"] = parsed_actions
        vlm_obs = {
            "image": self._extract_images(obs),
            "text": [self._text_for_env(i, info) for i in range(self.num_envs)],
        }
        return vlm_obs, rewards, terminated, truncated, info

    def _text_to_tensor(self, text_actions: list[str]) -> tuple[torch.Tensor, list[str]]:
        """Convert text actions → ``(tensor, parsed_names)``; fall back to noop on parse failure."""
        action_set = self.action_set
        rows: list[list[float]] = []
        parsed_actions: list[str] = []
        for i, t in enumerate(text_actions):
            parsed = self.parse_action(t, i)
            action = parsed.get("action")
            if action in action_set:
                self._parse_ok[i] = True
                rows.append([float(action_set.index(action)), *map(float, parsed.get("extras", []))])
                parsed_actions.append(action)
            else:
                self._parse_ok[i] = False
                rows.append([0.0] * self.env.cfg.action_space)
                parsed_actions.append(NOOP)
        return torch.tensor(rows, device=self.env.device, dtype=torch.float32), parsed_actions

    def _text_for_env(self, env_idx: int, info: dict) -> str:
        """Pick observation text vs. fail prompt based on this env's last parse."""
        if self._parse_ok[env_idx]:
            return self.format_observation(env_idx, info)
        return self.get_fail_prompt(env_idx, info)

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """Per-env images from ``obs["image"]`` ``(N, M, H, W, 3)``."""
        batch = obs["image"]
        if batch.is_floating_point():
            batch = (batch.clamp(0, 1) * 255).to(torch.uint8)
        return [
            [batch[i, j].cpu().numpy() for j in range(batch.shape[1])]
            for i in range(self.num_envs)
        ]

    # -- Subclass hooks --

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Parse VLM text → ``{"action": str | None, "extras": list[float]}``.

        ``extras`` (length ``action_space - 1``) fills the tensor columns
        after the action index. Return ``{"action": None}`` on parse failure.
        """
        raise NotImplementedError

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Format info into a text prompt. Called only for parse-ok envs."""
        raise NotImplementedError

    def get_fail_prompt(self, env_idx: int, info: dict) -> str:
        return "Unparseable. Reply with exactly one valid action."

    def get_system_prompt(self) -> str:
        return self.cfg.system_prompt_template

    def sample_random_action(self, env_idx: int) -> str:
        raise NotImplementedError
