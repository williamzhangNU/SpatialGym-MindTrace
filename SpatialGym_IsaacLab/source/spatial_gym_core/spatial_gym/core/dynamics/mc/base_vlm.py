"""Shared VLM-layer base for MC dynamics forms (FD-MC, ID-MC).

Single-turn MCQ scaffold: letter-set derivation, system prompt formatting,
random-letter sampling, letter parsing + reward computation. Subclasses
provide the payload-specific bits — image list, question text, reset info.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

import torch

from ...vlm_env import BaseVLMEnv
from .letter import parse_letter

if TYPE_CHECKING:
    from ..base import BaseDynamicsEnv


class BaseDynamicsMCVLMEnv(BaseVLMEnv):
    """Single-turn MC over a sim-layer dynamics env.

    Subclass contract: implement :meth:`_question_images`,
    :meth:`_format_question`, :meth:`_reset_info`. Everything else (system
    prompt, action set, letter parsing, reward) is form-agnostic.
    """

    def __init__(self, dyn_env: BaseDynamicsEnv, cfg: Any) -> None:
        super().__init__(dyn_env, cfg)
        self._questions: list = []
        self._validate_letters()

    def _validate_letters(self) -> None:
        n_choices = self.env.cfg.sampler_cfg.num_distractors + 1
        if len(self.cfg.letters) < n_choices:
            raise ValueError(
                f"{type(self.cfg).__name__}.letters has {len(self.cfg.letters)} entries "
                f"but {n_choices} are needed (1 GT + {n_choices - 1} distractors)."
            )

    # -- Orchestrator interface --

    @property
    def null_action(self) -> str:
        return ""  # single-turn — never sent to step()

    @property
    def action_set(self) -> list[str]:
        n = self.env.cfg.sampler_cfg.num_distractors + 1
        return list(self.cfg.letters[:n])

    def get_system_prompt(self) -> str:
        """Inject ``{letters} / {n_choices} / {action_help}``; base appends ``<answer>``."""
        letters = self.action_set
        help_text = getattr(self.env.task_graph, "action_help", "") or ""
        block = f"Action vocabulary:\n{help_text.rstrip()}\n\n" if help_text.strip() else ""
        return super().get_system_prompt().format(
            letters=", ".join(letters),
            n_choices=len(letters),
            action_help=block,
        )

    def sample_random_action(self, env_idx: int, rng: random.Random) -> str:
        return rng.choice(self.action_set)

    def reset(self) -> tuple[dict, dict]:
        """Build questions via the sim env, format as VLM observations."""
        questions = self.env.reset()
        self._questions = questions
        letters = self.action_set
        info = self._reset_info(questions)
        self.active_mask = list(info.get("valid", [True] * self.num_envs))
        return (
            {
                "image": [self._question_images(q) for q in questions],
                "text": [self._format_question(q, letters) for q in questions],
            },
            info,
        )

    def step(
        self, text_actions: list[str],
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Score letter choices inline. Unlike :class:`BaseMultiTurnVLMEnv`, MC step does not call into the sim env — the question was fully built in :meth:`reset`, so we just parse + grade. Always terminates ⇒ ``active_mask = [False] * n`` (shortcut for the standard ``a and not done`` latch)."""
        n = self.num_envs
        letters = self.action_set
        device = self.env.env.device

        parsed: list[str] = []
        success_list: list[bool] = []
        for i, text in enumerate(text_actions):
            choice = parse_letter(text, letters)
            parsed.append(choice if choice is not None else self.null_action)
            success_list.append(
                choice is not None and letters.index(choice) == self._questions[i].correct_index
            )

        rewards = torch.tensor([1.0 if s else 0.0 for s in success_list], device=device)
        terminated = torch.ones(n, dtype=torch.bool, device=device)
        truncated = torch.zeros(n, dtype=torch.bool, device=device)
        info = {
            "parsed_actions": parsed,
            "success": torch.tensor(success_list, dtype=torch.bool, device=device),
        }
        # All envs terminate this step — latch active_mask to all-False.
        self.active_mask = [False] * n
        # Post-end obs: empty (orchestrator won't append a follow-up user turn).
        obs = {"image": [[] for _ in range(n)], "text": ["" for _ in range(n)]}
        return obs, rewards, terminated, truncated, info

    # -- Subclass hooks --

    def _question_images(self, q: Any) -> list:
        """Per-env image list for this payload (e.g. ``[initial, *candidates]`` for FD)."""
        raise NotImplementedError

    def _format_question(self, q: Any, letters: list[str]) -> str:
        """User-turn text. Use ``IMAGE_PLACEHOLDER`` for each image slot."""
        raise NotImplementedError

    def _reset_info(self, questions: list) -> dict:
        """Info dict returned from :meth:`reset`. Must include ``valid``."""
        raise NotImplementedError
