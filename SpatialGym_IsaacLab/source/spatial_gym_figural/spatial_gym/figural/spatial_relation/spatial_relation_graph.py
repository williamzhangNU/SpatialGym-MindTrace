"""``BaseTaskGraph`` adapter for the Spatial Relation task.

State node = tuple of ``(col, row) | None`` per active target slot. The
``sample_action`` default (text-sampler-driven) covers ``place(...)`` because
:class:`SpatialRelationVLMEnv.sample_random_action` already excludes ``done``.
``sample_state`` produces a fully-placed layout with all active targets at
distinct cells — exercises the constraint surface FD-MC needs to discriminate.
"""

from __future__ import annotations

import random

from spatial_gym.core.dynamics import BaseTaskGraph

from .constants import ACTION_HELP_TEMPLATE, PlacementState
from .spatial_relation_env import SpatialRelationEnv


class SpatialRelationGraph(BaseTaskGraph):
    """``BaseTaskGraph`` for :class:`SpatialRelationEnv`."""

    action_help: str = ACTION_HELP_TEMPLATE

    def sample_state(self, env_idx: int, rng: random.Random) -> PlacementState:
        """Sample a fully-placed layout: each active target at a distinct cell."""
        env: SpatialRelationEnv = self.env  # type: ignore[assignment]
        nt = int(env._num_targets[env_idx].item())
        gs = env.cfg.grid_size
        cells = [(c, r) for c in range(gs) for r in range(gs)]
        if nt > len(cells):
            raise ValueError(
                f"num_targets ({nt}) exceeds grid capacity ({len(cells)}) for grid_size={gs}"
            )
        rng.shuffle(cells)
        return PlacementState(cells=tuple(cells[:nt]))
