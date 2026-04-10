"""Constants for the Spatial Relation task — grid-based constraint satisfaction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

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
# Action types (tensor encoding: column 0 of the (N, 3) action tensor)
# ---------------------------------------------------------------------------

class ActionType(IntEnum):
    NOOP = 0
    PLACE = 1
    DONE = 2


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
