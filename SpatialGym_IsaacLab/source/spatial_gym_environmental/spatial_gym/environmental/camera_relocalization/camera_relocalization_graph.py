"""``BaseTaskGraph`` adapter for the Camera Relocalization task + hard-negative sampler.

State node = SE(2) pose ``(pos_ix, pos_iy, yaw_idx)`` on the variation's
walkable grid. ``move_forward`` can fail when blocked; the env flags
``info["action_failed"]`` for those, FD drops them from metrics.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from spatial_gym.core.dynamics import (
    BaseTaskGraph,
    DistractorSamplerCfg,
    StateDistractorSampler,
    StateNode,
)

from .camera_relocalization_env import CameraRelocalizationEnv
from .constants import ACTION_HELP_TEMPLATE, PoseState
from .scene_utils import VisibilityData


class CameraRelocalizationGraph(BaseTaskGraph):
    """``BaseTaskGraph`` for :class:`CameraRelocalizationEnv`.

    ``sample_action`` inherited (full vocab, state-independent; blocked moves
    handled downstream via ``info["action_failed"]``). Override to subset the
    vocab or condition on state — see :class:`ActiveClosureGraph`.
    """

    def __init__(self, env: CameraRelocalizationEnv) -> None:
        super().__init__(env)
        self.action_help: str = ACTION_HELP_TEMPLATE.format(
            step=env.cfg.move_step,
        )

    def sample_state(self, env_idx: int, rng: random.Random) -> PoseState:
        """Sample a uniformly random ``(walkable cell, yaw_idx)`` for this env's variation."""
        env: CameraRelocalizationEnv = self.env  # type: ignore[assignment]
        var_id = int(env.variation_ids[env_idx].item())
        cells = env.variation_walkable_cells[var_id]
        if not cells:
            raise RuntimeError(
                f"CameraRelocalizationGraph: variation {var_id} has no walkable cells."
            )
        ix, iy = rng.choice(list(cells))
        return PoseState(pos_ix=ix, pos_iy=iy, yaw_idx=rng.randrange(4))


# ---------------------------------------------------------------------------
# Hard-negative sampler (opt-in)
# ---------------------------------------------------------------------------


def fov_score_neighbors(
    visibility: VisibilityData,
    gt: PoseState,
    score_range: tuple[float, float],
) -> list[PoseState]:
    """All reachable poses whose FOV-IoU score to ``gt`` lies in ``[lo, hi]`` (exclusive of GT itself).

    Uses the same ``VisibilityData.score`` metric the env uses for the
    success/fov_iou reward, so distractors are "visually similar but wrong".
    """
    lo, hi = score_range
    gt_key = (gt.pos_ix, gt.pos_iy, gt.yaw_idx)
    out: list[PoseState] = []
    for (ix, iy, yaw_idx) in visibility.state_to_idx:
        if (ix, iy, yaw_idx) == gt_key:
            continue
        score = visibility.score(gt_key, (ix, iy, yaw_idx))
        if lo <= score <= hi:
            out.append(PoseState(pos_ix=ix, pos_iy=iy, yaw_idx=yaw_idx))
    return out


@dataclass
class CameraRelocalizationNeighborStateDistractorSamplerCfg(DistractorSamplerCfg):
    """Adds ``score_range`` (inclusive FOV-IoU window around GT) to base cfg."""

    score_range: tuple[float, float] = (0.3, 0.8)


class CameraRelocalizationNeighborStateDistractorSampler(StateDistractorSampler):
    """Hard negatives: poses whose FOV-IoU to GT lies in ``cfg.score_range``."""

    cfg: CameraRelocalizationNeighborStateDistractorSamplerCfg

    def sample(
        self,
        task_graph: BaseTaskGraph,
        env_idx: int,
        s: StateNode,
        gt_state: StateNode,
        rng: random.Random,
    ) -> list[StateNode]:
        if not isinstance(task_graph, CameraRelocalizationGraph):
            raise TypeError(
                f"{type(self).__name__} only supports CameraRelocalizationGraph, "
                f"got {type(task_graph).__name__}."
            )
        env = task_graph.env
        var_id = int(env.variation_ids[env_idx].item())
        visibility = env._visibility.get(var_id)
        if visibility is None:
            raise RuntimeError(
                f"{type(self).__name__}: variation {var_id} has no visibility.json — "
                "rerun preprocessing or fall back to the default RandomStateDistractorSampler."
            )
        candidates = [c for c in fov_score_neighbors(
            visibility, gt_state, self.cfg.score_range,
        ) if c != s]
        if len(candidates) < self.cfg.num_distractors:
            raise RuntimeError(
                f"{type(self).__name__}: only {len(candidates)} poses within "
                f"score_range={self.cfg.score_range} for variation {var_id} "
                f"(need {self.cfg.num_distractors}). Widen the range."
            )
        rng.shuffle(candidates)
        return candidates[: self.cfg.num_distractors]
