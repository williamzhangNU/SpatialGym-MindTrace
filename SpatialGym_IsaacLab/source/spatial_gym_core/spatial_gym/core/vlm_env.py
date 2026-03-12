"""BaseVLMEnv — VLM-facing environment that converts between text and tensor interfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .base_env import BaseSpatialEnv
    from .vlm_env_cfg import VLMEnvCfg


class BaseVLMEnv:
    """VLM-facing environment bridging text/image VLM interface with tensor-based env.

    Converts VLM text actions to tensor actions for the underlying DirectRLEnv,
    and converts tensor observations (including camera images) to numpy images
    and text prompts for VLM agents.

    Subclasses must implement:
        parse_action, format_observation, get_system_prompt, sample_random_action.
    """

    def __init__(self, env: BaseSpatialEnv, cfg: VLMEnvCfg) -> None:
        self.env = env
        self.cfg = cfg

    @property
    def num_envs(self) -> int:
        """Number of parallel environments."""
        return self.env.num_envs

    def reset(self) -> tuple[list[np.ndarray], list[str], dict]:
        """Reset env, extract images and prompts.

        Returns:
            images: Per-env numpy images (H, W, 3), uint8.
            prompts: Per-env text prompts for the VLM.
            info: Additional info dict from the env.
        """
        obs, info = self.env.reset()
        images = self._extract_images(obs)
        prompts = [self.format_observation(i, obs) for i in range(self.num_envs)]
        return images, prompts, info

    def step(self, text_actions: list[str]) -> tuple[list[np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Parse text actions, step env, extract images.

        Args:
            text_actions: Per-env text action strings from the VLM agent.

        Returns:
            images: Per-env numpy images (H, W, 3), uint8.
            rewards: Per-env reward tensor.
            terminated: Per-env termination flags.
            truncated: Per-env truncation flags.
            info: Additional info dict from the env.
        """
        tensor_actions = self._text_to_tensor(text_actions)
        obs, rewards, terminated, truncated, info = self.env.step(tensor_actions)
        images = self._extract_images(obs)
        return images, rewards, terminated, truncated, info

    def _extract_images(self, obs: dict) -> list[np.ndarray]:
        """Extract per-env images from obs dict, convert to numpy uint8.

        Args:
            obs: Observation dict with optional ``"image"`` tensor (N, H, W, 3).

        Returns:
            List of numpy arrays (H, W, 3), uint8.
        """
        if "image" in obs:
            batch = obs["image"]  # (N, H, W, 3)
            if batch.is_floating_point():
                batch = (batch.clamp(0, 1) * 255).to(torch.uint8)
            return [batch[i].cpu().numpy() for i in range(self.num_envs)]
        # Fallback for skeleton envs
        h, w = self.cfg.vlm_image.image_height, self.cfg.vlm_image.image_width
        return [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(self.num_envs)]

    def _text_to_tensor(self, text_actions: list[str]) -> torch.Tensor:
        """Convert text actions to action index tensor (num_envs, 1)."""
        action_set = self.cfg.action_set
        indices = []
        for t in text_actions:
            parsed = self.parse_action(t)
            action = parsed.get("action", "")
            indices.append(action_set.index(action) if action in action_set else 0)
        return torch.tensor(indices, device=self.env.device, dtype=torch.float32).unsqueeze(-1)

    # -- Subclass hooks --

    def parse_action(self, text: str) -> dict:
        """Parse VLM text response into ``{"action": ...}`` dict."""
        raise NotImplementedError

    def format_observation(self, env_idx: int, obs: dict) -> str:
        """Format env observation as text prompt for VLM."""
        raise NotImplementedError

    def get_system_prompt(self) -> str:
        """Return the system prompt for this task."""
        return self.cfg.system_prompt_template

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random valid text action for debugging."""
        raise NotImplementedError
