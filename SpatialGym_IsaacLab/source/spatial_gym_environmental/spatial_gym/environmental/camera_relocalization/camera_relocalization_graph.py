"""``BaseTaskGraph`` adapter for the Camera Relocalization task + hard-negative sampler.

State node = SE(2) pose ``(pos_ix, pos_iy, yaw_idx)`` on the variation's
walkable grid. ``move_forward`` can fail when blocked; the env flags
``info["action_failed"]`` for those, FD drops them from metrics.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from spatial_gym.core.dynamics import (
    ActionEdge,
    BaseTaskGraph,
    DistractorSamplerCfg,
    StateDistractorSampler,
    StateNode,
)

from spatial_gym.environmental.constants import ACTION_HELP_TEMPLATE, PoseState
from spatial_gym.environmental.utils.scene import VisibilityData

from .camera_relocalization_env import CameraRelocalizationEnv


# FD-MC excludes turn_back: 180° flip has zero visual overlap with INITIAL,
# so the MC question collapses to pure pose matching against random distractors.
_FDMC_EXCLUDED_ACTIONS: frozenset[str] = frozenset({"turn_back"})

# Per-env render of ``ACTION_HELP_TEMPLATE`` with the excluded actions stripped.
# Used in :class:`CameraRelocalizationGraph.action_help` (FD-MC prompt only —
# plain task still sees the full vocab).
_FDMC_ACTION_HELP_TEMPLATE: str = "\n".join(
    line for line in ACTION_HELP_TEMPLATE.splitlines()
    if not any(f"  {a}" in line for a in _FDMC_EXCLUDED_ACTIONS)
)


class CameraRelocalizationGraph(BaseTaskGraph):
    """``BaseTaskGraph`` for :class:`CameraRelocalizationEnv`.

    FD-MC variant excludes ``turn_back`` from random path sampling and from the
    prompt's action vocabulary block — 180° flips degrade the MC question into
    pure visual matching against random distractors (no spatial anchor in the
    INITIAL view). The plain task still uses the full action set; only this
    graph (used by ``SpatialGym-CameraRelocalization-FD-MC-v0``) sees the
    restricted variant.
    """

    def __init__(self, env: CameraRelocalizationEnv) -> None:
        super().__init__(env)
        self.action_help: str = _FDMC_ACTION_HELP_TEMPLATE.format(
            step=env.cfg.move_step,
        )

    def sample_action(self, env_idx: int, rng: random.Random) -> ActionEdge:
        """Default sampler with ``turn_back`` filtered out (FD-MC quality)."""
        for _ in range(64):
            edge = super().sample_action(env_idx, rng)
            if edge.name not in _FDMC_EXCLUDED_ACTIONS:
                return edge
        raise RuntimeError(
            f"CameraRelocalizationGraph.sample_action: 64 retries all hit "
            f"{_FDMC_EXCLUDED_ACTIONS} — action_set may have collapsed."
        )

    def sample_state(self, env_idx: int, rng: random.Random) -> PoseState:
        """Sample a uniformly random pose from phase-1's omni-filtered + best-yaw set.

        Uses :attr:`CameraRelocalizationEnv.variation_valid_states` (one state per
        walkable cell that passed ``omni_vis ≥ 150``, with ``argmax_y W_sums`` yaw)
        so FD-MC init poses don't land in dead corners or face walls.
        """
        env: CameraRelocalizationEnv = self.env  # type: ignore[assignment]
        var_id = int(env.variation_ids[env_idx].item())
        valid = env.variation_valid_states[var_id]
        if not valid:
            raise RuntimeError(
                f"CameraRelocalizationGraph: variation {var_id} has no valid states "
                f"in pair_candidates.json (omni filter dropped everything)."
            )
        ix, iy, yaw_idx = rng.choice(valid)
        return PoseState(pos_ix=ix, pos_iy=iy, yaw_idx=yaw_idx)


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
class CameraRelocalizationNeighborDistractorSamplerCfg(DistractorSamplerCfg):
    """Adds ``score_range`` (inclusive FOV-IoU window around GT) to base cfg."""

    score_range: tuple[float, float] = (0.3, 0.8)


class CameraRelocalizationNeighborDistractorSampler(StateDistractorSampler):
    """Hard negatives: poses whose FOV-IoU to GT lies in ``cfg.score_range``."""

    cfg: CameraRelocalizationNeighborDistractorSamplerCfg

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
