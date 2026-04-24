"""Walkable grid pre-computation and visualization for navigation scenes."""

from .fov import weighted_visible_cells
from .geometry import Footprint, Obstacle
from .grid import (
    compute_components,
    compute_walkable_grid,
    find_scene_dirs,
    load_walkable_cells,
    main,
    process_scene,
    write_walkable_cells,
)
from .render import render_walkable_png

__all__ = [
    "Footprint",
    "Obstacle",
    "compute_components",
    "compute_walkable_grid",
    "find_scene_dirs",
    "load_walkable_cells",
    "main",
    "process_scene",
    "render_walkable_png",
    "weighted_visible_cells",
    "write_walkable_cells",
]
