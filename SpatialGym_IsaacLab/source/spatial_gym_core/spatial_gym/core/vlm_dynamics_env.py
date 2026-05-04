"""VLMDynamicsEnv — single-turn multiple-choice VLM wrapper around a *DynamicsEnv.

Reuses :class:`MultiTurnOrchestrator` with ``max_turns=1``: the VLM is shown
the initial scene, the action label, and ``K+1`` candidate images, and replies
with one letter (``A``/``B``/``C``/``D``...).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from .utils.seed import derive_seed
from .vlm_env import IMAGE_PLACEHOLDER

if TYPE_CHECKING:
    from .dynamics import FDQuery, ForwardDynamicsEnv


# Single capital letter at start of the response.
_LETTER_RE: re.Pattern = re.compile(r"\b([A-Z])\b")


@dataclass
class VLMDynamicsEnvCfg:
    """Config for VLMDynamicsEnv (independent — does not nest other cfgs)."""

    system_prompt_template: str = (
        "You will see an INITIAL scene image, an ACTION description, and several "
        "CANDIDATE images labeled A, B, C, ... Pick the candidate that shows the "
        "scene AFTER the action is executed.\n"
        "Reply with exactly one capital letter (e.g. 'A')."
    )
    letters: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")


class VLMDynamicsEnv:
    """Single-turn MCQ VLM wrapper.

    Conforms to the :class:`MultiTurnOrchestrator` interface (``num_envs``,
    ``null_action``, ``action_set``, ``task_name``, ``get_system_prompt``,
    ``reset``, ``step``).

    The wrapped env is :class:`ForwardDynamicsEnv`, not the underlying
    ``BaseSpatialEnv`` — orchestrator's ``vlm_env.env.{create_metrics,
    episode_info, cfg.task_settings, task_name}`` calls reach FD-aware
    proxies on the FD wrapper.
    """

    def __init__(self, dyn_env: ForwardDynamicsEnv, cfg: VLMDynamicsEnvCfg) -> None:
        self.env = dyn_env
        self.cfg = cfg
        self._queries: list[FDQuery] = []
        self._rng = random.Random(
            derive_seed(dyn_env.env.cfg.seed, "sample_random_action")
        )
        self._validate_letters()

    def _validate_letters(self) -> None:
        n_choices = self.env.cfg.sampler_cfg.num_distractors + 1
        if len(self.cfg.letters) < n_choices:
            raise ValueError(
                f"VLMDynamicsEnvCfg.letters has {len(self.cfg.letters)} entries "
                f"but {n_choices} are needed (1 GT + {n_choices - 1} distractors)."
            )

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def task_name(self) -> str:
        return self.env.task_name

    @property
    def null_action(self) -> str:
        """Filler for inactive envs. Single-turn: never actually used."""
        return ""

    @property
    def action_set(self) -> list[str]:
        """Letters used for this run, sized to ``num_distractors + 1``."""
        n = self.env.cfg.sampler_cfg.num_distractors + 1
        return list(self.cfg.letters[:n])

    def get_system_prompt(self) -> str:
        return self.cfg.system_prompt_template

    def sample_random_action(self, env_idx: int) -> str:
        """Random letter from current ``action_set`` (used by ``RandomProxyAgent``)."""
        return self._rng.choice(self.action_set)

    # -- Interaction --

    def reset(self) -> tuple[dict, dict]:
        """Build queries via the FD env and format them as VLM observations."""
        queries = self.env.reset()
        self._queries = queries

        letters = self.action_set
        images: list[list[np.ndarray]] = []
        texts: list[str] = []
        for q in queries:
            imgs = [q.initial_image, *q.candidate_images]
            images.append(imgs)
            texts.append(self._format_query(q, letters))

        info: dict = {
            "correct_index": [q.correct_index for q in queries],
            "action_name": [q.action.name for q in queries],
        }
        return {"image": images, "text": texts}, info

    def step(
        self, text_actions: list[str],
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Score letter choices against ground truth. Single-turn: always terminates."""
        n = self.num_envs
        letters = self.action_set
        device = self.env.env.device

        parsed: list[str] = []
        success_list: list[bool] = []
        for i, text in enumerate(text_actions):
            choice = self._parse_letter(text, letters)
            parsed.append(choice if choice is not None else self.null_action)
            success_list.append(
                choice is not None and letters.index(choice) == self._queries[i].correct_index
            )

        rewards = torch.tensor([1.0 if s else 0.0 for s in success_list], device=device)
        terminated = torch.ones(n, dtype=torch.bool, device=device)
        truncated = torch.zeros(n, dtype=torch.bool, device=device)
        info: dict = {
            "parsed_actions": parsed,
            "success": torch.tensor(success_list, dtype=torch.bool, device=device),
        }
        # Post-end obs: empty (orchestrator won't append a new user turn).
        obs = {
            "image": [[] for _ in range(n)],
            "text": ["" for _ in range(n)],
        }
        return obs, rewards, terminated, truncated, info

    # -- Helpers --

    @staticmethod
    def _parse_letter(text: str, letters: list[str]) -> str | None:
        """Return the first single-letter token in ``text`` that's in ``letters``, else ``None``."""
        if not text:
            return None
        for m in _LETTER_RE.finditer(text):
            letter = m.group(1)
            if letter in letters:
                return letter
        return None

    @staticmethod
    def _format_query(q: FDQuery, letters: list[str]) -> str:
        """Build the user-turn text with one ``<IMAGE>`` placeholder per image slot."""
        parts = [
            f"INITIAL scene: {IMAGE_PLACEHOLDER}",
            f"ACTION: {q.action.name}",
            "Which CANDIDATE shows the scene AFTER the action?",
        ]
        for i, _ in enumerate(q.candidate_images):
            parts.append(f"{letters[i]}: {IMAGE_PLACEHOLDER}")
        parts.append("Reply with exactly one letter.")
        return " ".join(parts)
