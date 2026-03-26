"""Walkable grid pre-computation for navigation scenes.

Generates a ``walkable_cells.json`` file per scene that encodes which
discrete grid cells (ix, iy) are inside navigable room polygons.
Loading this file at runtime replaces expensive physics raycasting or
USD geometry traversal.

Data format (walkable_cells.json)
----------------------------------
{
    "step":  0.5,          # grid cell size in metres
    "cells": [[ix, iy], ...]  # integer cell indices; world pos = (ix*step, iy*step)
}

Notes
-----
- Cell coordinates are relative to the scene origin (the USD is assumed to be
  placed at world origin (0, 0) when loaded into Isaac Lab env_0).
- The point-in-polygon test uses ``rooms.json`` room polygon data.
- Balconies and unknown/outdoor room types are excluded by default.
- Works without Isaac Sim; pure Python geometry.

Usage
-----
    python walkable_grid.py --scene-dir /path/to/scene_dir [--step 0.5] [--no-filter-outdoor]

    # Or process multiple scenes:
    python walkable_grid.py --dataset-dir /path/to/dataset [--step 0.5]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Room types to EXCLUDE from walkable area (camera should not navigate here)
_OUTDOOR_TYPES: set[str] = {"balcony", "terrace", "unknown", "outdoor", "exterior"}


def _point_in_polygon(px: float, py: float, polygon: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon test.

    Args:
        px, py: Query point.
        polygon: List of [x, y] vertices (closed or open; last edge is implicit).

    Returns:
        True if (px, py) is strictly inside the polygon.
    """
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def compute_walkable_cells(
    rooms_json: Path,
    step: float = 0.5,
    filter_outdoor: bool = True,
) -> list[tuple[int, int]]:
    """Compute integer grid cells that lie inside navigable room polygons.

    Args:
        rooms_json: Path to rooms.json for this scene.
        step: Grid cell size in metres.
        filter_outdoor: If True, exclude balcony/unknown/outdoor room types.

    Returns:
        List of (ix, iy) integer grid indices. World position = (ix*step, iy*step).
    """
    with open(rooms_json) as f:
        rooms = json.load(f)

    # Collect walkable polygons
    polygons: list[list[list[float]]] = []
    for room in rooms:
        room_type = room.get("room_type", "").lower()
        if filter_outdoor and any(t in room_type for t in _OUTDOOR_TYPES):
            continue
        poly = room.get("polygon", [])
        if len(poly) >= 3:
            polygons.append(poly)

    if not polygons:
        return []

    # Compute bounding box of all polygons
    all_x = [p[0] for poly in polygons for p in poly]
    all_y = [p[1] for poly in polygons for p in poly]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)

    # Grid cell range: snap to step
    import math
    ix_min = math.floor(xmin / step)
    ix_max = math.ceil(xmax / step)
    iy_min = math.floor(ymin / step)
    iy_max = math.ceil(ymax / step)

    # Test each cell centre against all polygons
    walkable: list[tuple[int, int]] = []
    for ix in range(ix_min, ix_max + 1):
        for iy in range(iy_min, iy_max + 1):
            wx = ix * step
            wy = iy * step
            for poly in polygons:
                if _point_in_polygon(wx, wy, poly):
                    walkable.append((ix, iy))
                    break

    return walkable


def write_walkable_cells(
    out_path: Path,
    cells: list[tuple[int, int]],
    step: float,
) -> None:
    """Write walkable_cells.json.

    Args:
        out_path: Destination file path.
        cells: List of (ix, iy) grid cell indices.
        step: Grid cell size in metres.
    """
    data = {
        "step": step,
        "cells": [[ix, iy] for ix, iy in cells],
    }
    with open(out_path, "w") as f:
        json.dump(data, f, separators=(",", ":"))


def load_walkable_cells(
    walkable_json: Path,
) -> tuple[float, set[tuple[int, int]]]:
    """Load walkable_cells.json.

    Args:
        walkable_json: Path to walkable_cells.json.

    Returns:
        (step, walkable_set) where walkable_set is a set of (ix, iy) tuples.
    """
    with open(walkable_json) as f:
        data = json.load(f)
    step: float = data["step"]
    cells: set[tuple[int, int]] = {(c[0], c[1]) for c in data["cells"]}
    return step, cells


def process_scene(scene_dir: Path, step: float, filter_outdoor: bool) -> int:
    """Generate walkable_cells.json for one scene directory.

    Args:
        scene_dir: Directory containing rooms.json (and the scene USD).
        step: Grid cell size in metres.
        filter_outdoor: Whether to exclude outdoor room types.

    Returns:
        Number of walkable cells generated, or -1 if rooms.json not found.
    """
    rooms_json = scene_dir / "rooms.json"
    if not rooms_json.exists():
        print(f"  [skip] no rooms.json in {scene_dir}")
        return -1

    cells = compute_walkable_cells(rooms_json, step=step, filter_outdoor=filter_outdoor)
    out_path = scene_dir / "walkable_cells.json"
    write_walkable_cells(out_path, cells, step)
    print(f"  {scene_dir.name}: {len(cells)} walkable cells → {out_path.name}")
    return len(cells)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate walkable_cells.json from rooms.json")
    parser.add_argument(
        "--scene-dir", type=Path, default=None,
        help="Process a single scene directory containing rooms.json.",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=None,
        help="Process all scene directories (recursively) under this dataset root.",
    )
    parser.add_argument(
        "--step", type=float, default=0.5,
        help="Grid cell size in metres (default: 0.5).",
    )
    parser.add_argument(
        "--no-filter-outdoor", action="store_true",
        help="Include balcony/unknown/outdoor room types in walkable area.",
    )
    args = parser.parse_args()

    if args.scene_dir is None and args.dataset_dir is None:
        parser.error("Provide --scene-dir or --dataset-dir.")

    filter_outdoor = not args.no_filter_outdoor

    if args.scene_dir:
        process_scene(args.scene_dir.resolve(), args.step, filter_outdoor)
    else:
        dataset_dir = args.dataset_dir.resolve()
        # Find all directories that contain a rooms.json
        scene_dirs = sorted({p.parent for p in dataset_dir.rglob("rooms.json")})
        if not scene_dirs:
            print(f"No rooms.json found under {dataset_dir}")
            return
        total_cells = 0
        for sd in scene_dirs:
            n = process_scene(sd, args.step, filter_outdoor)
            if n > 0:
                total_cells += n
        print(f"\nDone. {len(scene_dirs)} scene(s) processed, {total_cells} total walkable cells.")


if __name__ == "__main__":
    main()
