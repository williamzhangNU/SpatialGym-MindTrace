"""Walkable grid pre-computation for navigation scenes.

Public API
----------
- ``process_scene``: Generate walkable_cells.json for one scene directory.
- ``load_walkable_cells``: Load walkable_cells.json into Python objects.
- ``compute_walkable_grid``: Core grid computation from polygons + obstacles.
- ``weighted_visible_cells``: 3D ray casting visibility.
- ``compute_fov_difficulty``: FOV-based difficulty metrics along a BFS path.
- ``compute_components``: Connected component detection on grid adjacency.
- ``find_scene_dirs``: Find scene directories under a dataset root.
"""

from .geometry import Footprint, Obstacle
from .grid import (
    compute_components,
    compute_fov_difficulty,
    compute_walkable_grid,
    find_scene_dirs,
    load_walkable_cells,
    main,
    process_scene,
    weighted_visible_cells,
    write_walkable_cells,
)

__all__ = [
    "Footprint",
    "Obstacle",
    "compute_components",
    "compute_fov_difficulty",
    "compute_walkable_grid",
    "find_scene_dirs",
    "load_walkable_cells",
    "main",
    "process_scene",
    "weighted_visible_cells",
    "write_walkable_cells",
]
