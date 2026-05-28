"""VLM-layer FD-MC env — single-turn MCQ over :class:`ForwardMCQuestion` payloads.

Inherits orchestrator scaffolding from :class:`BaseDynamicsMCVLMEnv`; only the
payload-specific hooks (image list / question text / reset info) live here.
"""

from __future__ import annotations

from ...vlm_env import IMAGE_PLACEHOLDER
from ..mc import BaseDynamicsMCVLMEnv, ForwardMCQuestion
from .cfg import VLMForwardDynamicsMCEnvCfg
from .sim import ForwardDynamicsMCEnv


class VLMForwardDynamicsMCEnv(BaseDynamicsMCVLMEnv):
    """Single-turn MCQ — agent sees INITIAL image + ACTION text + D+1 candidate images."""

    cfg: VLMForwardDynamicsMCEnvCfg

    def __init__(
        self,
        dyn_env: ForwardDynamicsMCEnv,
        cfg: VLMForwardDynamicsMCEnvCfg,
    ) -> None:
        super().__init__(dyn_env, cfg)

    def _question_images(self, q: ForwardMCQuestion) -> list:
        return [q.initial_image, *q.candidate_images]

    def _format_question(self, q: ForwardMCQuestion, letters: list[str]) -> str:
        candidate_lines = "\n".join(
            f"  {letters[i]}: {IMAGE_PLACEHOLDER}" for i in range(len(q.candidate_images))
        )
        return (
            f"INITIAL scene:\n  {IMAGE_PLACEHOLDER}\n\n"
            f"ACTION: {q.action.name}\n\n"
            f"CANDIDATES (which one shows the scene AFTER the action?):\n"
            f"{candidate_lines}"
        )

    def _reset_info(self, questions: list[ForwardMCQuestion]) -> dict:
        return {
            "correct_index": [q.correct_index for q in questions],
            "action_name": [q.action.name for q in questions],
            "valid": [q.valid for q in questions],
        }
