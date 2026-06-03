"""Cfg dataclasses for the FD-MC sim and VLM layers."""

from __future__ import annotations

import string
from dataclasses import dataclass, field

from ...vlm_env_cfg import VLMEnvCfg
from ..mc import DistractorSamplerCfg
from .distractors import RandomStateDistractorSampler, StateDistractorSampler


@dataclass
class ForwardDynamicsMCCfg:
    """Sim-layer FD-MC cfg. Independent of EnvCfg / VLMEnvCfg / AgentCfg.

    ``path_length_range`` is ``(min, max)`` inclusive; each env samples its
    own length uniformly. Default ``(1, 1)`` reproduces single-step MCQ.
    """

    sampler_cfg: DistractorSamplerCfg = field(default_factory=DistractorSamplerCfg)
    sampler_cls: type[StateDistractorSampler] = RandomStateDistractorSampler
    path_length_range: tuple[int, int] = (1, 1)

    def __post_init__(self) -> None:
        lo, hi = self.path_length_range
        if lo < 1 or hi < lo:
            raise ValueError(
                f"path_length_range must satisfy 1 <= min <= max, got {self.path_length_range}"
            )

    def task_settings(self) -> dict:
        """Returned to the orchestrator for run-metadata logging."""
        return {
            "form": "forward_mc",
            "num_distractors": self.sampler_cfg.num_distractors,
            "sampler_max_resamples": self.sampler_cfg.max_resamples,
            "sampler_cls": self.sampler_cls.__name__,
            "path_length_range": list(self.path_length_range),
        }


@dataclass
class VLMForwardDynamicsMCEnvCfg(VLMEnvCfg):
    """VLM-layer FD-MC cfg.

    Template placeholders ``{letters}``, ``{n_choices}``, ``{action_help}`` are
    filled at runtime by ``VLMForwardDynamicsMCEnv.get_system_prompt``; the
    ``<answer>`` instruction is appended by the base. ``action_set`` (from base)
    is unused — letters are derived from ``letters[:num_distractors + 1]``.
    """

    system_prompt_template: str = (
        "You are answering a forward-dynamics multiple-choice question about a "
        "3D scene.\n\n"
        "You will see:\n"
        "  - one INITIAL scene image,\n"
        "  - an ACTION (or a sequence of actions joined by '→') applied to it,\n"
        "  - {n_choices} CANDIDATE images labeled {letters}.\n\n"
        "Exactly one candidate shows the scene AFTER the action(s) are executed; "
        "the others are distractors. Pick exactly one of {letters}. You may "
        "briefly think step by step before answering.\n\n"
        "{action_help}"
    )
    # All 26 letters by default; ``action_set`` (env property) slices to ``num_distractors + 1``.
    letters: tuple[str, ...] = tuple(string.ascii_uppercase)
