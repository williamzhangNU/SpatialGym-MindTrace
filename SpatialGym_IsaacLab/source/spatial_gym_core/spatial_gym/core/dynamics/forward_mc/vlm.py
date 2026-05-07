"""VLM-layer FD-MC env — single-turn MCQ over :class:`MCQuestion` payloads."""

from __future__ import annotations

import re

import torch

from ...utils.answer_tag import extract_answer_tag
from ...utils.rng import make_per_env_python_rngs
from ...vlm_env import IMAGE_PLACEHOLDER, BaseVLMEnv
from ..base import MCQuestion
from .cfg import VLMForwardDynamicsMCEnvCfg
from .sim import ForwardDynamicsMCEnv

# Match a single capital letter as a standalone token.
_LETTER_RE: re.Pattern = re.compile(r"\b([A-Z])\b")


class VLMForwardDynamicsMCEnv(BaseVLMEnv):
    """VLM-layer FD-MC wrapper — single-turn MCQ over :class:`MCQuestion`.

    Inherits :class:`BaseVLMEnv` for the orchestrator boilerplate; single-turn
    flow: ``reset`` builds :class:`MCQuestion` payloads, ``step`` scores letter
    choices.
    """

    cfg: VLMForwardDynamicsMCEnvCfg

    def __init__(
        self,
        dyn_env: ForwardDynamicsMCEnv,
        cfg: VLMForwardDynamicsMCEnvCfg,
    ) -> None:
        super().__init__(dyn_env, cfg)
        self._questions: list[MCQuestion] = []
        # Keyed by variation_id (matches FD env) — B repeats share a seed.
        self._rngs = make_per_env_python_rngs(dyn_env.env, "sample_random_action")
        self._validate_letters()

    def _validate_letters(self) -> None:
        n_choices = self.env.cfg.sampler_cfg.num_distractors + 1
        if len(self.cfg.letters) < n_choices:
            raise ValueError(
                f"VLMForwardDynamicsMCEnvCfg.letters has {len(self.cfg.letters)} entries "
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
        """Inject ``{letters}`` / ``{n_choices}`` / ``{action_help}``; base appends ``<answer>`` instruction."""
        letters = self.action_set
        help_text = getattr(self.env.task_graph, "action_help", "") or ""
        block = f"Action vocabulary:\n{help_text.rstrip()}\n\n" if help_text.strip() else ""
        return super().get_system_prompt().format(
            letters=", ".join(letters),
            n_choices=len(letters),
            action_help=block,
        )

    def sample_random_action(self, env_idx: int) -> str:
        """Random letter from ``action_set`` (used by ``RandomProxyAgent``)."""
        return self._rngs[env_idx].choice(self.action_set)

    def reset(self) -> tuple[dict, dict]:
        """Build questions via the FD env, format as VLM observations."""
        questions = self.env.reset()
        self._questions = questions
        letters = self.action_set
        return (
            {
                "image": [[q.initial_image, *q.candidate_images] for q in questions],
                "text": [_format_question(q, letters) for q in questions],
            },
            {
                "correct_index": [q.correct_index for q in questions],
                "action_name": [q.action.name for q in questions],
                "valid": [q.valid for q in questions],
            },
        )

    def step(
        self, text_actions: list[str],
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Score letter choices. Single-turn: always terminates."""
        n = self.num_envs
        letters = self.action_set
        device = self.env.env.device

        parsed: list[str] = []
        success_list: list[bool] = []
        for i, text in enumerate(text_actions):
            choice = _parse_letter(text, letters)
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
        # Post-end obs: empty (orchestrator won't append a follow-up user turn).
        obs = {"image": [[] for _ in range(n)], "text": ["" for _ in range(n)]}
        return obs, rewards, terminated, truncated, info


# ---------------------------------------------------------------------------
# Module-private helpers
# ---------------------------------------------------------------------------


def _parse_letter(text: str, letters: list[str]) -> str | None:
    """Return the chosen letter — prefers ``<answer>X</answer>``, falls back to bare standalone letter."""
    if not text:
        return None
    for source in (extract_answer_tag(text), text):
        if not source:
            continue
        token = source.strip().upper()
        if token in letters:
            return token
        for m in _LETTER_RE.finditer(source):
            if m.group(1) in letters:
                return m.group(1)
    return None


def _format_question(q: MCQuestion, letters: list[str]) -> str:
    """Build user-turn text with one ``<IMAGE>`` placeholder per slot."""
    candidate_lines = "\n".join(
        f"  {letters[i]}: {IMAGE_PLACEHOLDER}" for i in range(len(q.candidate_images))
    )
    return (
        f"INITIAL scene:\n  {IMAGE_PLACEHOLDER}\n\n"
        f"ACTION: {q.action.name}\n\n"
        f"CANDIDATES (which one shows the scene AFTER the action?):\n"
        f"{candidate_lines}"
    )
