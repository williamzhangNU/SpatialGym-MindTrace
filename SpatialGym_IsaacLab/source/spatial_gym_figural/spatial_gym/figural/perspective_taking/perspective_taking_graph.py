"""``BaseTaskGraph`` adapter for the Perspective Taking task + hard-negative sampler.

State node = agent ``(az_idx, el_idx)`` on the spherical grid (target stays
fixed across steps so it's not part of the FD state).

``el`` moves can fail when the proposed cell is out of ``[0, 90°]``; the env
flags ``info["action_failed"]`` for those, FD drops them from metrics.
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

from .constants import ACTION_HELP_TEMPLATE, PerspectiveState
from .perspective_taking_env import PerspectiveTakingEnv


class PerspectiveTakingGraph(BaseTaskGraph):
    """``BaseTaskGraph`` for :class:`PerspectiveTakingEnv`.

    ``sample_action`` inherited (full vocab, state-independent). Override to
    subset the vocab or condition on state — see :class:`ActiveClosureGraph`.
    """

    def __init__(self, env: PerspectiveTakingEnv) -> None:
        super().__init__(env)
        self.action_help: str = ACTION_HELP_TEMPLATE.format(
            step_deg=int(env.cfg.step_deg),
        )

    def sample_state(self, env_idx: int, rng: random.Random) -> PerspectiveState:
        """Sample a uniformly random ``(az_idx, el_idx)`` cell."""
        env: PerspectiveTakingEnv = self.env  # type: ignore[assignment]
        return PerspectiveState(
            agent_az_idx=rng.randrange(env.num_az_steps),
            agent_el_idx=rng.randrange(env.num_el_steps),
        )


# ---------------------------------------------------------------------------
# Hard-negative sampler (opt-in)
# ---------------------------------------------------------------------------


def grid_neighbors(
    gt: PerspectiveState, num_az: int, num_el: int, radius: int,
) -> list[PerspectiveState]:
    """``(az, el)`` cells within Manhattan ``radius`` of ``gt`` (az wraps, el is bounded), excluding ``gt`` itself."""
    return [
        PerspectiveState((gt.agent_az_idx + da) % num_az, gt.agent_el_idx + de)
        for da in range(-radius, radius + 1)
        for de in range(-radius, radius + 1)
        if 0 < abs(da) + abs(de) <= radius
        and 0 <= gt.agent_el_idx + de < num_el
    ]


@dataclass
class PerspectiveNeighborStateDistractorSamplerCfg(DistractorSamplerCfg):
    """Adds ``radius`` (Manhattan grid distance from GT) to base cfg."""

    radius: int = 2


class PerspectiveTakingNeighborStateDistractorSampler(StateDistractorSampler):
    """Hard negatives: cells within ``radius`` grid steps of GT (visually close)."""

    cfg: PerspectiveNeighborStateDistractorSamplerCfg

    def sample(
        self, task_graph: BaseTaskGraph, env_idx: int,
        s: StateNode, gt_state: StateNode, rng: random.Random,
    ) -> list[StateNode]:
        if not isinstance(task_graph, PerspectiveTakingGraph):
            raise TypeError(
                f"{type(self).__name__} only supports PerspectiveTakingGraph, "
                f"got {type(task_graph).__name__}."
            )
        env = task_graph.env
        candidates = [
            c for c in grid_neighbors(
                gt_state, env.num_az_steps, env.num_el_steps, self.cfg.radius,
            ) if c != s
        ]
        if len(candidates) < self.cfg.num_distractors:
            raise RuntimeError(
                f"{type(self).__name__}: only {len(candidates)} neighbors within "
                f"radius={self.cfg.radius} (need {self.cfg.num_distractors})."
            )
        rng.shuffle(candidates)
        return candidates[: self.cfg.num_distractors]
