"""Constants for the Spatial Relation task — grid-based constraint satisfaction."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from spatial_gym.core import StateNode, make_act_idx


# Shared action help; the env adds ``done`` (episode terminator) to its own help.
ACTION_HELP_TEMPLATE: str = (
    "  place(<description>, <cell>) — place a target on a grid cell, "
    "e.g. place(red cube, D5)."
)


@dataclass(frozen=True)
class PlacementState(StateNode):
    """Per-env placements: tuple of ``(col, row) | None`` per active target slot.

    Length matches the env's ``_num_targets`` (constant across an episode), so
    equality / hashing is well-defined per env. ``None`` means the slot is
    unplaced (sitting in the staging area).

    Overrides :meth:`StateNode.to_tensors` / :meth:`from_tensors` since the
    ragged ``cells`` field with ``None`` slots can't be expressed by the
    default per-field dtype inference. The canonical packed view uses three
    keys: ``cells_xy`` (N, max_T, 2), ``placed`` (N, max_T), ``num_targets``
    (N,) — pad rows match each env's actual slot count.
    """

    cells: tuple[tuple[int, int] | None, ...]

    @classmethod
    def to_tensors(
        cls, states: Sequence[PlacementState], device: torch.device,
    ) -> dict[str, torch.Tensor]:
        n = len(states)
        max_t = max((len(s.cells) for s in states), default=0)
        cells_xy = torch.zeros(n, max_t, 2, device=device, dtype=torch.long)
        placed = torch.zeros(n, max_t, device=device, dtype=torch.bool)
        num_targets = torch.zeros(n, device=device, dtype=torch.long)
        for i, s in enumerate(states):
            num_targets[i] = len(s.cells)
            for t, cell in enumerate(s.cells):
                if cell is not None:
                    cells_xy[i, t, 0] = cell[0]
                    cells_xy[i, t, 1] = cell[1]
                    placed[i, t] = True
        return {"cells_xy": cells_xy, "placed": placed, "num_targets": num_targets}

    @classmethod
    def from_tensors(
        cls, buffers: Mapping[str, torch.Tensor], ids: torch.Tensor,
    ) -> list[PlacementState]:
        if len(ids) == 0:
            return []
        cells_xy = buffers["cells_xy"]
        placed = buffers["placed"]
        num_targets = buffers["num_targets"]
        out: list[PlacementState] = []
        for i in ids.tolist():
            nt = int(num_targets[i].item())
            slots: list[tuple[int, int] | None] = []
            for t in range(nt):
                if bool(placed[i, t].item()):
                    slots.append((
                        int(cells_xy[i, t, 0].item()),
                        int(cells_xy[i, t, 1].item()),
                    ))
                else:
                    slots.append(None)
            out.append(cls(cells=tuple(slots)))
        return out

# ---------------------------------------------------------------------------
# Grid geometry
# ---------------------------------------------------------------------------

CELL_SIZE = 0.10  # metres per cell
TABLE_HEIGHT = 0.004  # grid table surface thickness; objects sit at this z

CAMERA_EYE = (0.0, -0.8, 1.0)  # ~40° overhead from south
CAMERA_TARGET = (0.0, -0.05, 0.0)  # shifted south to centre on grid + staging area

# Fixed buffer sizes for tensor state
N_MAX_TARGETS = 4
N_MAX_BGS = 4


# ---------------------------------------------------------------------------
# Action set (tensor encoding: column 0 of the (N, 3) action tensor)
# ---------------------------------------------------------------------------

# Agent-facing actions (``NOOP`` auto-prepended by BaseMultiTurnVLMEnv at index 0).
ACTIONS: tuple[str, ...] = ("place", "done")
# Action name → tensor index (matches BaseMultiTurnVLMEnv's [NOOP, *cfg.action_set]).
ACT_IDX: dict[str, int] = make_act_idx(ACTIONS)

# Single regex: ``place(desc, cell)`` or ``done``.
# group(1) = action name; for ``place``, group(2) = desc, group(3) = cell.
# Cell column is matched as any letter — ``name_to_cell`` enforces ``grid_size``
# bounds, so this regex stays correct regardless of ``grid_size``.
ACTION_RE: re.Pattern = re.compile(
    rf"\b({'|'.join(ACTIONS)})(?:\s*\(\s*(.+?)\s*,\s*([A-Za-z]\d+)\s*\))?",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Difficulty configs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DifficultyConfig:
    """Per-difficulty constraint generation parameters."""

    num_constraints: tuple[int, int]  # (min, max)
    max_episode_steps: int


DIFFICULTY_CONFIGS: dict[int, DifficultyConfig] = {
    1: DifficultyConfig(num_constraints=(2, 2), max_episode_steps=10),
    2: DifficultyConfig(num_constraints=(3, 4), max_episode_steps=15),
    3: DifficultyConfig(num_constraints=(4, 6), max_episode_steps=20),
}


# ---------------------------------------------------------------------------
# Cell ↔ world coordinate utilities
# ---------------------------------------------------------------------------

def cell_to_world(
    col: int, row: int,
    grid_size: int, cell_size: float = CELL_SIZE,
) -> tuple[float, float]:
    """Convert 0-based (col, row) to env-local (x, y) at cell centre.

    Col 0 = west edge (column A).  Row 0 = south edge (row 1).
    """
    half = grid_size * cell_size / 2
    return (-half + (col + 0.5) * cell_size,
            -half + (row + 0.5) * cell_size)


def world_to_cell(
    x: float, y: float,
    grid_size: int, cell_size: float = CELL_SIZE,
) -> tuple[int, int]:
    """Inverse of :func:`cell_to_world` — round to the nearest grid cell."""
    half = grid_size * cell_size / 2
    return (
        int(round((x + half) / cell_size - 0.5)),
        int(round((y + half) / cell_size - 0.5)),
    )


def cell_name(col: int, row: int) -> str:
    """0-based (col, row) → chess-style name, e.g. ``'D5'``."""
    return chr(ord("A") + col) + str(row + 1)


def name_to_cell(
    name: str, grid_size: int,
) -> tuple[int, int] | None:
    """Chess-style ``'D5'`` → 0-based ``(col, row)``.  ``None`` if invalid."""
    name = name.strip()
    if len(name) < 2:
        return None
    col_char = name[0].upper()
    row_str = name[1:]
    if not col_char.isalpha() or not row_str.isdigit():
        return None
    col = ord(col_char) - ord("A")
    row = int(row_str) - 1
    if 0 <= col < grid_size and 0 <= row < grid_size:
        return col, row
    return None


def staging_area_y(grid_size: int, cell_size: float = CELL_SIZE) -> float:
    """Y coordinate of the staging area centre (south of the grid)."""
    return -(grid_size * cell_size / 2) - cell_size * 1.5
