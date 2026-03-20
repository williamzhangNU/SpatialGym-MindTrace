"""BaseVLMEnv — wrapper that bridges text/image VLM interface with tensor-based env."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .base_env import BaseSpatialEnv
    from .vlm_env_cfg import VLMEnvCfg

IMAGE_PLACEHOLDER = "<IMAGE>"


class BaseVLMEnv:
    """Wrapper: text/image VLM interface around a tensor-based ``BaseSpatialEnv``.

    Subclasses must implement: ``parse_action``, ``format_observation``,
    ``sample_random_action``.
    """

    def __init__(self, env: BaseSpatialEnv, cfg: VLMEnvCfg) -> None:
        self.env = env
        self.cfg = cfg

    @property
    def num_envs(self) -> int:
        """Number of parallel environments."""
        return self.env.num_envs

    @property
    def task_name(self) -> str:
        """Task name derived from the gym env spec."""
        spec = getattr(self.env, "spec", None)
        if spec is not None and spec.id:
            return spec.id
        return self.env.__class__.__name__

    @property
    def null_action(self) -> str:
        """No-op action text (first entry in action_set)."""
        return self.cfg.action_set[0]

    def reset(self) -> tuple[dict, dict]:
        """Reset env. Returns ``(obs, info)`` where obs has ``"image"`` and ``"text"`` keys.

        ``obs["image"]`` is ``list[list[np.ndarray]]`` — outer=env, inner=images per env.
        At reset, inner length may be >1 (e.g. goal + initial images).
        """
        obs, info = self.env.reset()
        vlm_obs = {
            "image": self._extract_images(obs),
            "text": [self.format_observation(i, info) for i in range(self.num_envs)],
        }
        return vlm_obs, info

    def step(self, text_actions: list[str]) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step env. Returns ``(obs, rewards, terminated, truncated, info)``."""
        tensor_actions, parsed_actions = self._text_to_tensor(text_actions)
        obs, rewards, terminated, truncated, info = self.env.step(tensor_actions)
        info["parsed_actions"] = parsed_actions
        vlm_obs = {
            "image": self._extract_images(obs),
            "text": [self.format_observation(i, info) for i in range(self.num_envs)],
        }
        return vlm_obs, rewards, terminated, truncated, info

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """Extract per-env images from obs dict, convert to numpy uint8.

        Handles three formats:
        - Rank 4 tensor ``(N, H, W, 3)`` → 1 image per env (backward-compatible).
        - Rank 5 tensor ``(N, M, H, W, 3)`` → M images per env.
        - Pre-built ``list[list[...]]`` → variable image count per env (pass through).

        Args:
            obs: Observation dict with optional ``"image"`` key.

        Returns:
            ``list[list[np.ndarray]]`` — outer=env, inner=images (H, W, 3) uint8.
        """
        if "image" not in obs:
            h, w = self.cfg.vlm_image.image_height, self.cfg.vlm_image.image_width
            return [[np.zeros((h, w, 3), dtype=np.uint8)] for _ in range(self.num_envs)]

        raw = obs["image"]

        # Pre-built list-of-lists (variable-length images per env)
        if isinstance(raw, list):
            return [
                [self._to_uint8_numpy(img) for img in env_imgs]
                for env_imgs in raw
            ]

        # Tensor path — normalize to rank 5: (N, M, H, W, 3)
        batch = raw
        if batch.is_floating_point():
            batch = (batch.clamp(0, 1) * 255).to(torch.uint8)
        batch = batch.unsqueeze(1) if batch.ndim == 4 else batch  # (N, H, W, 3) → (N, 1, H, W, 3)
        return [
            [batch[i, j].cpu().numpy() for j in range(batch.shape[1])]
            for i in range(self.num_envs)
        ]

    @staticmethod
    def _to_uint8_numpy(img: torch.Tensor | np.ndarray) -> np.ndarray:
        """Convert a single image tensor or array to uint8 numpy."""
        if isinstance(img, torch.Tensor):
            if img.is_floating_point():
                img = (img.clamp(0, 1) * 255).to(torch.uint8)
            return img.cpu().numpy()
        return img

    def _text_to_tensor(self, text_actions: list[str]) -> tuple[torch.Tensor, list[str]]:
        """Convert text actions to ``(tensor, parsed_actions)``.

        Returns:
            Tuple of action index tensor ``(num_envs, 1)`` and list of
            parsed action strings (one per env).
        """
        action_set = self.cfg.action_set
        indices: list[int] = []
        parsed_actions: list[str] = []
        for t in text_actions:
            parsed = self.parse_action(t)
            action = parsed.get("action", "")
            idx = action_set.index(action) if action in action_set else 0
            indices.append(idx)
            parsed_actions.append(action_set[idx])
        tensor = torch.tensor(indices, device=self.env.device, dtype=torch.float32).unsqueeze(-1)
        return tensor, parsed_actions

    # -- Subclass hooks --

    def parse_action(self, text: str) -> dict:
        """Parse VLM text response into ``{"action": ...}`` dict."""
        raise NotImplementedError

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Format info from env into a text prompt for the VLM."""
        raise NotImplementedError

    def get_system_prompt(self) -> str:
        """Return the system prompt for this task."""
        return self.cfg.system_prompt_template

    def sample_random_action(self, env_idx: int) -> str:
        """Sample a random valid text action for debugging."""
        raise NotImplementedError
