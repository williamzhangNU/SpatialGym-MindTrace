"""VLM env wrappers — minimal abstract base + multi-turn tensor-step base.

Two abstract bases live here:

* :class:`BaseVLMEnv` — orchestrator-facing protocol shared by every VLM
  wrapper (multi-turn task envs, single-turn FD-MC, etc.).
* :class:`BaseMultiTurnVLMEnv` — multi-turn flow over a tensor-step
  :class:`BaseSpatialEnv`. Tasks subclass this.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from spatial_gym.protocol import IMAGE_PLACEHOLDER, NOOP  # noqa: F401  — re-exported for back-compat

from .utils.answer_tag import with_answer_tag
from .utils.env_meta import resolve_task_name
from .utils.image import to_uint8_rgb
from .vlm_env_cfg import VLMEnvCfg

if TYPE_CHECKING:
    from .base_env import BaseSpatialEnv


def make_act_idx(actions: tuple[str, ...] | list[str]) -> dict[str, int]:
    """Map task action names to their tensor indices (1-based; ``NOOP`` occupies 0)."""
    return {a: i + 1 for i, a in enumerate(actions)}


@dataclass(frozen=True)
class SampledAction:
    """Random-action sample — ``text`` (baselines/logging) + ``tensor`` (``env.step``), kept consistent via a single parse."""

    text: str
    tensor: tuple[float, ...]


class BaseVLMEnv(ABC):
    """Minimal abstract base for any VLM-facing env wrapper.

    Defines the orchestrator protocol; provides default ``num_envs`` /
    ``task_name`` proxies and ``<answer>`` auto-append. Subclasses implement
    ``action_set`` / ``null_action`` / ``reset`` / ``step`` /
    ``sample_random_action``, and are responsible for maintaining
    :attr:`active_mask` — rearm it in ``reset`` from ``info["valid"]`` and
    latch True → False in ``step`` for each terminate/truncate slot.
    Subclasses with a more specific cfg type should redeclare ``cfg`` at
    class scope (e.g. ``cfg: MyVLMEnvCfg``).
    """

    env: object
    cfg: VLMEnvCfg

    def __init__(self, env: object, cfg: VLMEnvCfg) -> None:
        self.env = env
        self.cfg = cfg
        # Monotone per-env active flag (True → False on terminate/truncate).
        # Subclass reset/step maintain it; orchestrator/collector read-only.
        self.active_mask: list[bool] = [True] * self.num_envs

    @property
    def num_envs(self) -> int:
        return self.env.num_envs  # type: ignore[attr-defined]

    @property
    def task_name(self) -> str:
        """Best-effort task id: gym ``spec.id`` → nested ``task_name`` → class name."""
        return resolve_task_name(self.env)

    def get_system_prompt(self) -> str:
        """Return system prompt with the shared ``<answer>...</answer>`` instruction appended.

        Subclasses needing per-instance values should ``super().get_system_prompt().format(...)``;
        the appended instruction has no ``{}`` placeholders, so it survives ``.format``.
        """
        return with_answer_tag(self.cfg.system_prompt_template)

    @property
    @abstractmethod
    def action_set(self) -> list[str]: ...

    @property
    @abstractmethod
    def null_action(self) -> str: ...

    @abstractmethod
    def reset(self) -> tuple[dict, dict]: ...

    @abstractmethod
    def step(
        self, text_actions: list[str],
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]: ...

    @abstractmethod
    def sample_random_action(self, env_idx: int, rng: random.Random) -> str: ...


class BaseMultiTurnVLMEnv(BaseVLMEnv):
    """Multi-turn VLM wrapper around a tensor-step ``BaseSpatialEnv``.

    Hidden ``NOOP`` at action index 0 — both ``null_action`` for inactive envs
    and the parse-failure fallback. Agents never see / emit it.

    Subclass hooks: ``parse_action``, ``format_observation``,
    ``sample_random_action``; ``_extract_images`` is overridable for envs that
    emit multiple images per step.
    """

    def __init__(self, env: BaseSpatialEnv, cfg: VLMEnvCfg) -> None:
        super().__init__(env, cfg)
        self._parse_ok: list[bool] = [True] * self.num_envs

    @property
    def action_set(self) -> list[str]:
        return [NOOP, *self.cfg.action_set]

    @property
    def null_action(self) -> str:
        return NOOP

    def reset(self) -> tuple[dict, dict]:
        obs, info = self.env.reset()
        self._parse_ok = [True] * self.num_envs
        self.active_mask = list(info.get("valid", [True] * self.num_envs))
        return {
            "image": self._extract_images(obs),
            "text": [self.format_observation(i, info) for i in range(self.num_envs)],
        }, info

    def step(
        self, text_actions: list[str],
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        assert len(text_actions) == self.num_envs, (
            f"Expected {self.num_envs} actions, got {len(text_actions)}"
        )
        # Inactive slots → NOOP so callers can leave any garbage there.
        sanitised = [a if self.active_mask[i] else NOOP for i, a in enumerate(text_actions)]
        tensor, parsed_actions = self._text_to_tensor(sanitised)
        obs, rewards, terminated, truncated, info = self.env.step(tensor)
        info["parsed_actions"] = parsed_actions
        vlm_obs = {
            "image": self._extract_images(obs),
            "text": [self._text_for_env(i, info) for i in range(self.num_envs)],
        }
        done = (terminated | truncated).tolist()
        self.active_mask = [a and not d for a, d in zip(self.active_mask, done)]
        return vlm_obs, rewards, terminated, truncated, info

    def _parse_to_row(
        self, text: str, env_idx: int,
    ) -> tuple[list[float], str | None]:
        """Parse one text action → ``(action_row, action_name | None)``; ``None`` row is all-zero NOOP. Side-effect free — callers own ``_parse_ok``."""
        action_set = self.action_set
        parsed = self.parse_action(text, env_idx)
        action_name = parsed.get("action")
        if action_name in action_set:
            return (
                [float(action_set.index(action_name)),
                 *map(float, parsed.get("extras", []))],
                action_name,
            )
        return [0.0] * self.env.cfg.action_space, None

    def _text_to_tensor(self, text_actions: list[str]) -> tuple[torch.Tensor, list[str]]:
        """Convert text actions → ``(tensor, parsed_names)``; fall back to noop on parse failure."""
        action_rows: list[list[float]] = []
        parsed_actions: list[str] = []
        for i, t in enumerate(text_actions):
            action_row, action_name = self._parse_to_row(t, i)
            self._parse_ok[i] = action_name is not None
            action_rows.append(action_row)
            parsed_actions.append(action_name if action_name is not None else NOOP)
        return torch.tensor(action_rows, device=self.env.device, dtype=torch.float32), parsed_actions

    def sample_random_action_with_tensor(
        self, env_idx: int, rng: random.Random,
    ) -> SampledAction:
        """Default: text from :meth:`sample_random_action` + tensor via :meth:`_parse_to_row`. Raises ``RuntimeError`` on unparseable text — tasks own one sampler, baseline & FD share it."""
        text = self.sample_random_action(env_idx, rng)
        action_row, action_name = self._parse_to_row(text, env_idx)
        assert action_name is not None, f"sample_random_action produced unparseable text: {text!r}"
        return SampledAction(text=text, tensor=tuple(action_row))

    def _text_for_env(self, env_idx: int, info: dict) -> str:
        if self._parse_ok[env_idx]:
            return self.format_observation(env_idx, info)
        return self.get_fail_prompt(env_idx, info)

    def _extract_images(self, obs: dict) -> list[list[np.ndarray]]:
        """Per-env images from ``obs["image"]`` ``(N, M, H, W, 3)``."""
        batch = to_uint8_rgb(obs["image"])
        return [
            [batch[i, j].cpu().numpy() for j in range(batch.shape[1])]
            for i in range(self.num_envs)
        ]

    # -- Subclass hooks --

    def parse_action(self, text: str, env_idx: int) -> dict:
        """Parse VLM text → ``{"action": str | None, "extras": list[float]}``.

        ``extras`` (length ``action_space - 1``) fills the tensor columns after
        the action index. Return ``{"action": None}`` on parse failure.
        """
        raise NotImplementedError

    def format_observation(self, env_idx: int, info: dict) -> str:
        """Format info into a text prompt. Called only for parse-ok envs."""
        raise NotImplementedError

    def get_fail_prompt(self, env_idx: int, info: dict) -> str:
        return "Unparseable. Reply with exactly one valid action."

    def sample_random_action(self, env_idx: int, rng: random.Random) -> str:
        raise NotImplementedError
