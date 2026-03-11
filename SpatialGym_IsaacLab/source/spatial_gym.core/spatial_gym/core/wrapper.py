"""BaseVLMWrapper — bridges tensor env with text/image VLM interface."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .base_env import BaseSpatialEnv
    from .wrapper_cfg import WrapperCfg


class BaseVLMWrapper:
    """Base wrapper that converts tensor obs/actions to text/image for VLM agents.

    Subclasses implement parse_action, format_observation, get_system_prompt,
    and sample_random_action for each task.
    """

    def __init__(self, env: BaseSpatialEnv, cfg: WrapperCfg) -> None:
        self.env = env
        self.cfg = cfg

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    def reset(self) -> tuple[list[torch.Tensor], list[str], dict]:
        """Reset env and return (images, prompts, info) per env.

        Returns:
            Tuple of (images list, prompt strings, info dict).
        """
        obs, info = self.env.reset()
        images = self._render()
        prompts = [self.format_observation(i, obs) for i in range(self.num_envs)]
        return images, prompts, info

    def step(self, text_actions: list[str]) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Parse text actions, step env, return (images, rewards, terminated, truncated, info).

        Args:
            text_actions: One text action string per env.

        Returns:
            Tuple of (images, rewards, terminated, truncated, info).
        """
        tensor_actions = self._text_to_tensor(text_actions)
        obs, rewards, terminated, truncated, info = self.env.step(tensor_actions)
        images = self._render()
        return images, rewards, terminated, truncated, info

    def _render(self) -> list[torch.Tensor]:
        """Render camera observations for all envs."""
        # TODO: implement camera rendering via Isaac Lab tiled camera API
        return [torch.zeros(self.cfg.render.image_height, self.cfg.render.image_width, 3) for _ in range(self.num_envs)]

    def _text_to_tensor(self, text_actions: list[str]) -> torch.Tensor:
        """Convert text actions to tensor via parse_action."""
        parsed = [self.parse_action(t) for t in text_actions]
        # Default: stack into single-dim tensor. Subclasses may override.
        indices = []
        for p in parsed:
            idx = self.cfg.action_set.index(p.get("action", "")) if p.get("action") in self.cfg.action_set else 0
            indices.append(idx)
        return torch.tensor(indices, device=self.env.device, dtype=torch.float32).unsqueeze(-1)

    # -- Subclass hooks --

    def parse_action(self, text: str) -> dict:
        """Parse a text action string into a structured dict.

        Args:
            text: Raw text action from VLM agent.

        Returns:
            Dict with at least an "action" key.
        """
        raise NotImplementedError

    def format_observation(self, env_idx: int, obs: dict) -> str:
        """Format env observation as text prompt for VLM.

        Args:
            env_idx: Index of the environment.
            obs: Raw observation dict from env.

        Returns:
            Formatted observation string.
        """
        raise NotImplementedError

    def get_system_prompt(self) -> str:
        """Return the system prompt for this task."""
        return self.cfg.system_prompt_template

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random valid text action for debugging.

        Args:
            env_idx: Index of the environment.

        Returns:
            A random action string.
        """
        raise NotImplementedError
