"""VLM-layer ID-MC env — single-turn MCQ over :class:`InverseMCQuestion` payloads.

Inherits orchestrator scaffolding from :class:`BaseDynamicsMCVLMEnv`; only the
payload-specific hooks (image list / question text / reset info) live here.
"""

from __future__ import annotations

from ...vlm_env import IMAGE_PLACEHOLDER
from ..mc import BaseDynamicsMCVLMEnv, InverseMCQuestion
from .cfg import VLMInverseDynamicsMCEnvCfg
from .sim import InverseDynamicsMCEnv

# Shown when a distractor slot failed to fill (``valid=False`` env). The
# orchestrator masks these envs out before turn 0, so the agent never sees it.
_MISSING_PATH_TEXT: str = "(unavailable)"


class VLMInverseDynamicsMCEnv(BaseDynamicsMCVLMEnv):
    """Single-turn MCQ — agent sees INITIAL + FINAL images and D+1 candidate action paths."""

    cfg: VLMInverseDynamicsMCEnvCfg

    def __init__(
        self,
        dyn_env: InverseDynamicsMCEnv,
        cfg: VLMInverseDynamicsMCEnvCfg,
    ) -> None:
        super().__init__(dyn_env, cfg)

    def _question_images(self, q: InverseMCQuestion) -> list:
        return [q.initial_image, q.final_image]

    def _format_question(self, q: InverseMCQuestion, letters: list[str]) -> str:
        candidate_lines = "\n".join(
            f"  {letters[i]}: {(p.name if p is not None else _MISSING_PATH_TEXT)}"
            for i, p in enumerate(q.candidate_paths)
        )
        return (
            f"INITIAL scene:\n  {IMAGE_PLACEHOLDER}\n\n"
            f"FINAL scene (after a sequence of actions):\n  {IMAGE_PLACEHOLDER}\n\n"
            f"CANDIDATES (which action sequence transforms INITIAL into FINAL?):\n"
            f"{candidate_lines}"
        )

    def _reset_info(self, questions: list[InverseMCQuestion]) -> dict:
        # GT path slot is always populated (even for invalid envs, the sim
        # layer keeps the last failed attempt) — no None check needed; mirrors
        # ``InverseDynamicsMCEnv.episode_info``.
        return {
            "correct_index": [q.correct_index for q in questions],
            "gt_path_name": [q.candidate_paths[q.correct_index].name for q in questions],
            "valid": [q.valid for q in questions],
        }
