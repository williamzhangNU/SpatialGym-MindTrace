"""Walkable grid computation, I/O, and CLI."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, deque
from pathlib import Path

from . import dataset_interioragent, dataset_internscenes, dataset_scenesmith
from .geometry import (
    NAV_HEIGHT,
    OBSTACLE_MARGIN,
    WALL_MARGIN,
    Footprint,
    Obstacle,
    point_in_polygon,
    shrink_polygon,
)


# -- Core computation --

def compute_walkable_grid(
    polygons: list[list[list[float]]],
    step: float = 0.5,
    obstacles: list[Obstacle] | list[Footprint] | None = None,
    door_positions: list[tuple[float, float]] | None = None,
) -> tuple[
    list[tuple[int, int]],
    dict[tuple[int, int], list[int]],
    dict[tuple[int, int], list[int]],
    list[list[int]],
    dict[tuple[int, int], float],
    list[tuple[int, int]],
]:
    """Compute walkable cells, room IDs, adjacency, height map, and room cells.

    Args:
        polygons: List of room polygons (each a list of [x, y] vertices).
        step: Grid cell size in metres.
        obstacles: Object footprints to exclude from walkable cells.
        door_positions: Door XY positions for bridge cells.

    Returns:
        Tuple of (cells, room_ids, adjacency, components, height_map, room_cells).
    """
    if not polygons:
        return [], {}, {}, [], {}, []

    shrunk_polys = [shrink_polygon(poly, WALL_MARGIN) for poly in polygons]
    shrunk_polys = [p for p in shrunk_polys if len(p) >= 3]

    all_x = [p[0] for poly in polygons for p in poly]
    all_y = [p[1] for poly in polygons for p in poly]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)

    ix_min = math.floor(xmin / step) - 1
    ix_max = math.ceil(xmax / step) + 1
    iy_min = math.floor(ymin / step) - 1
    iy_max = math.ceil(ymax / step) + 1

    # Step 1: Determine walkability and room membership
    cell_rooms: dict[tuple[int, int], list[int]] = {}
    for ix in range(ix_min, ix_max + 1):
        for iy in range(iy_min, iy_max + 1):
            wx = ix * step
            wy = iy * step
            in_shrunk = any(point_in_polygon(wx, wy, sp) for sp in shrunk_polys)
            if not in_shrunk:
                continue
            rooms: list[int] = []
            for ri, poly in enumerate(polygons):
                if point_in_polygon(wx, wy, poly):
                    rooms.append(ri)
            if not rooms:
                continue
            cell_rooms[(ix, iy)] = rooms

    room_cells_pre = set(cell_rooms.keys())

    # Step 2: Build height_map and remove cells blocked by furniture
    height_map: dict[tuple[int, int], float] = {}
    if obstacles:
        blocked = set()
        m = OBSTACLE_MARGIN
        for ix, iy in cell_rooms:
            wx = ix * step
            wy = iy * step
            for obs in obstacles:
                if (obs.x_min - m <= wx <= obs.x_max + m
                        and obs.y_min - m <= wy <= obs.y_max + m):
                    blocked.add((ix, iy))
                    z_top = obs.z_top if isinstance(obs, Obstacle) else NAV_HEIGHT
                    if (ix, iy) not in height_map or z_top > height_map[(ix, iy)]:
                        height_map[(ix, iy)] = z_top
        for cell in blocked:
            del cell_rooms[cell]

    # Step 3: Add door bridge cells
    if door_positions:
        dx_dirs = [1, 0, -1, 0]
        dy_dirs = [0, 1, 0, -1]

        for dx, dy in door_positions:
            dix = round(dx / step)
            diy = round(dy / step)

            room_counts = Counter()
            for ddx in range(-3, 4):
                for ddy in range(-3, 4):
                    nb = (dix + ddx, diy + ddy)
                    if nb in cell_rooms:
                        for r in cell_rooms[nb]:
                            room_counts[r] += 1
            door_rooms = sorted([r for r, _ in room_counts.most_common(2)])
            if len(door_rooms) < 2:
                continue

            for ddx in range(-1, 2):
                for ddy in range(-1, 2):
                    cell = (dix + ddx, diy + ddy)
                    if cell in cell_rooms:
                        continue
                    has_neighbor = any(
                        (cell[0] + dx_dirs[d], cell[1] + dy_dirs[d]) in cell_rooms
                        for d in range(4)
                    )
                    if has_neighbor:
                        cell_rooms[cell] = door_rooms

    all_room_cells = sorted(room_cells_pre | set(cell_rooms.keys()))

    # Step 4: Build cell list and room_ids dict
    cells = sorted(cell_rooms.keys())
    room_ids = cell_rooms
    walkable_set = set(cells)

    # Step 5: Compute adjacency
    dx_dirs = [1, 0, -1, 0]
    dy_dirs = [0, 1, 0, -1]

    adjacency: dict[tuple[int, int], list[int]] = {}
    for ix, iy in cells:
        my_rooms = set(room_ids[(ix, iy)])
        adj = [0, 0, 0, 0]
        for d in range(4):
            nix = ix + dx_dirs[d]
            niy = iy + dy_dirs[d]
            if (nix, niy) in walkable_set:
                neighbor_rooms = set(room_ids[(nix, niy)])
                if my_rooms & neighbor_rooms:
                    adj[d] = 1
        adjacency[(ix, iy)] = adj

    # Step 6: Compute connected components
    components = compute_components(cells, adjacency)

    return cells, room_ids, adjacency, components, height_map, all_room_cells


def compute_components(
    cells: list[tuple[int, int]],
    adjacency: dict[tuple[int, int], list[int]],
) -> list[list[int]]:
    """Find connected components using adjacency.

    Returns list of components (each a list of indices into ``cells``),
    sorted by size descending.
    """
    dx_dirs = [1, 0, -1, 0]
    dy_dirs = [0, 1, 0, -1]
    cell_set = set(cells)
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    visited: set[tuple[int, int]] = set()
    components: list[list[int]] = []

    for cell in cells:
        if cell in visited:
            continue
        comp: list[int] = []
        queue = deque([cell])
        while queue:
            c = queue.popleft()
            if c in visited:
                continue
            visited.add(c)
            comp.append(cell_to_idx[c])
            adj = adjacency.get(c, [0, 0, 0, 0])
            for d in range(4):
                if adj[d]:
                    n = (c[0] + dx_dirs[d], c[1] + dy_dirs[d])
                    if n in cell_set and n not in visited:
                        queue.append(n)
        components.append(comp)

    components.sort(key=len, reverse=True)
    return components


# -- I/O --

def write_walkable_cells(
    out_path: Path,
    cells: list[tuple[int, int]],
    step: float,
    room_ids: dict[tuple[int, int], list[int]],
    adjacency: dict[tuple[int, int], list[int]],
    components: list[list[int]] | None = None,
    height_map: dict[tuple[int, int], float] | None = None,
    room_cells: list[tuple[int, int]] | None = None,
) -> None:
    """Write walkable_cells.json."""
    data: dict = {
        "step": step,
        "cells": [[ix, iy] for ix, iy in cells],
        "room_ids": {
            f"{ix},{iy}": rids
            for (ix, iy), rids in room_ids.items()
        },
        "adjacency": {
            f"{ix},{iy}": adj
            for (ix, iy), adj in adjacency.items()
        },
    }
    if components is not None:
        data["components"] = components
    if height_map:
        data["height_map"] = {
            f"{ix},{iy}": round(z, 3)
            for (ix, iy), z in height_map.items()
        }
    if room_cells is not None:
        data["room_cells"] = [[ix, iy] for ix, iy in room_cells]
    with open(out_path, "w") as f:
        json.dump(data, f, separators=(",", ":"))


def load_walkable_cells(
    walkable_json: Path,
) -> tuple[
    float,
    list[tuple[int, int]],
    set[tuple[int, int]],
    dict[tuple[int, int], list[int]],
    dict[tuple[int, int], list[int]],
    list[list[int]],
    dict[tuple[int, int], float],
    set[tuple[int, int]],
]:
    """Load walkable_cells.json.

    Returns:
        Tuple of (step, cells_list, cells_set, room_ids, adjacency, components,
        height_map, room_cells_set).
    """
    with open(walkable_json) as f:
        data = json.load(f)

    step_val: float = data["step"]
    cells_list: list[tuple[int, int]] = [(c[0], c[1]) for c in data["cells"]]
    cells: set[tuple[int, int]] = set(cells_list)

    room_ids: dict[tuple[int, int], list[int]] = {}
    if "room_ids" in data:
        for key, rids in data["room_ids"].items():
            ix, iy = key.split(",")
            room_ids[(int(ix), int(iy))] = rids

    adjacency: dict[tuple[int, int], list[int]] = {}
    if "adjacency" in data:
        for key, adj in data["adjacency"].items():
            ix, iy = key.split(",")
            adjacency[(int(ix), int(iy))] = adj

    components: list[list[int]] = data.get("components", [])

    height_map: dict[tuple[int, int], float] = {}
    if "height_map" in data:
        for key, z in data["height_map"].items():
            ix, iy = key.split(",")
            height_map[(int(ix), int(iy))] = float(z)

    room_cells_set: set[tuple[int, int]] = set()
    if "room_cells" in data:
        room_cells_set = {(c[0], c[1]) for c in data["room_cells"]}
    else:
        room_cells_set = cells.copy()

    return step_val, cells_list, cells, room_ids, adjacency, components, height_map, room_cells_set


# -- Scene processing --

_POLYGON_EXTRACTORS: dict = {
    "interioragent": lambda d: dataset_interioragent.extract_polygons(d),
    "internscenes-gen": lambda d: dataset_internscenes.extract_polygons(d),
    "scenesmith": lambda d: dataset_scenesmith.extract_polygons(d),
}

_OBSTACLE_EXTRACTORS: dict = {
    "interioragent": lambda d: dataset_interioragent.extract_obstacles(d),
    "internscenes-gen": lambda d: dataset_internscenes.extract_obstacles(d),
    "scenesmith": lambda d: dataset_scenesmith.extract_obstacles(d),
}


def process_scene(
    scene_dir: Path,
    step: float,
    dataset_type: str = "interioragent",
) -> int:
    """Generate walkable_cells.json for one scene directory.

    Returns:
        Number of walkable cells generated, or -1 if no room data found.
    """
    poly_extractor = _POLYGON_EXTRACTORS.get(dataset_type)
    obs_extractor = _OBSTACLE_EXTRACTORS.get(dataset_type)
    if poly_extractor is None:
        print(f"  [ERROR] Unknown dataset type: {dataset_type}")
        return -1

    polygons = poly_extractor(scene_dir)
    if not polygons:
        print(f"  [skip] no room data in {scene_dir} (type={dataset_type})")
        return -1

    print(f"  {scene_dir.name}: {len(polygons)} room polygon(s)")

    obstacles = obs_extractor(scene_dir) if obs_extractor else []
    if obstacles:
        print(f"  {scene_dir.name}: {len(obstacles)} obstacle footprints")

    doors = None
    if dataset_type == "interioragent":
        doors = dataset_interioragent.extract_doors(scene_dir)
    elif dataset_type == "scenesmith":
        doors = dataset_scenesmith.extract_doors(scene_dir)
    if doors:
        print(f"  {scene_dir.name}: {len(doors)} doors")

    cells, room_ids, adjacency, components, height_map, room_cells = \
        compute_walkable_grid(polygons, step, obstacles, doors)

    comp_sizes = [len(c) for c in components]
    out_path = scene_dir / "walkable_cells.json"
    write_walkable_cells(
        out_path, cells, step, room_ids, adjacency, components,
        height_map=height_map, room_cells=room_cells,
    )
    n_heights = len(height_map)
    print(
        f"  {scene_dir.name}: {len(cells)} walkable cells, "
        f"{len(room_cells)} room cells, {n_heights} cells with height, "
        f"{len(components)} component(s) {comp_sizes} → {out_path.name}"
    )
    return len(cells)


def find_scene_dirs(dataset_dir: Path, dataset_type: str) -> list[Path]:
    """Find scene directories under a dataset root."""
    if dataset_type == "interioragent":
        return sorted({p.parent for p in dataset_dir.rglob("rooms.json")})
    elif dataset_type == "internscenes-gen":
        return sorted({
            p.parent.parent
            for p in dataset_dir.rglob("StructureMesh/boundary_points.json")
        })
    elif dataset_type == "scenesmith":
        return sorted({
            p.parent for p in dataset_dir.rglob("room_geometry")
            if p.is_dir() and (p.parent / "combined_house" / "house.dmd.yaml").exists()
        })
    return []


# -- CLI --

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate walkable_cells.json for navigation scenes.",
    )
    parser.add_argument(
        "--scene-dir", type=Path, default=None,
        help="Process a single scene directory.",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=None,
        help="Process all scenes under this dataset root.",
    )
    parser.add_argument(
        "--step", type=float, default=0.25,
        help="Grid cell size in metres (default: 0.25).",
    )
    parser.add_argument(
        "--dataset-type", type=str, default="interioragent",
        choices=list(_POLYGON_EXTRACTORS.keys()),
        help="Dataset type for polygon extraction.",
    )
    args = parser.parse_args()

    if args.scene_dir is None and args.dataset_dir is None:
        parser.error("Provide --scene-dir or --dataset-dir.")

    if args.scene_dir:
        process_scene(args.scene_dir.resolve(), args.step, args.dataset_type)
    else:
        dataset_dir = args.dataset_dir.resolve()
        scene_dirs = find_scene_dirs(dataset_dir, args.dataset_type)
        if not scene_dirs:
            print(f"No scenes found under {dataset_dir} (type={args.dataset_type})")
            return
        total = 0
        for sd in scene_dirs:
            n = process_scene(sd, args.step, args.dataset_type)
            if n > 0:
                total += n
        print(f"\nDone. {len(scene_dirs)} scene(s), {total} total walkable cells.")


if __name__ == "__main__":
    main()
