"""Core walkable grid computation, visibility, I/O, and CLI."""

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


# -- Visibility --

def weighted_visible_cells(
    ix: int, iy: int, yaw_idx: int,
    walkable: set[tuple[int, int]],
    *,
    room_cells: set[tuple[int, int]] | None = None,
    height_map: dict[tuple[int, int], float] | None = None,
    camera_height: float = 1.6,
    h_fov_deg: float = 90.0,
    v_fov_deg: float = 90.0,
    h_rays: int = 30,
    v_rays: int = 30,
    max_range: int = 30,
    skip_near: int = 1,
    grid_step: float = 0.25,
) -> dict[tuple[int, int], float]:
    """3D ray casting visibility from (ix, iy) facing yaw_idx.

    Weight = (fraction of rays reaching cell) / distance.
    """
    yaw_angles = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
    center = yaw_angles[yaw_idx]
    half_h_fov = math.radians(h_fov_deg / 2)

    # 2D legacy mode (no height data)
    if room_cells is None or height_map is None:
        vis: dict[tuple[int, int], float] = {}
        for i in range(h_rays):
            angle = center - half_h_fov + (2 * half_h_fov * i / max(h_rays - 1, 1))
            dx = math.cos(angle)
            dy = math.sin(angle)
            for step in range(1, max_range):
                cix = round(ix + dx * step)
                ciy = round(iy + dy * step)
                if (cix, ciy) not in walkable:
                    break
                if step > skip_near:
                    w = 1.0 / step
                    if (cix, ciy) not in vis or vis[(cix, ciy)] < w:
                        vis[(cix, ciy)] = w
        return vis

    # -- 3D ray casting mode --
    half_v_fov = math.radians(v_fov_deg / 2)
    cam_z = camera_height

    v_angles: list[float] = []
    for j in range(v_rays):
        v_angles.append(-half_v_fov + (2 * half_v_fov * j / max(v_rays - 1, 1)))

    ray_counts: dict[tuple[int, int], int] = {}
    ray_dists: dict[tuple[int, int], float] = {}

    for i in range(h_rays):
        h_angle = center - half_h_fov + (2 * half_h_fov * i / max(h_rays - 1, 1))
        cos_h = math.cos(h_angle)
        sin_h = math.sin(h_angle)

        for j, v_angle in enumerate(v_angles):
            cos_v = math.cos(v_angle)
            sin_v = math.sin(v_angle)

            rdx = cos_h * cos_v
            rdy = sin_h * cos_v
            rdz = sin_v

            for step in range(1, max_range):
                rx = ix + rdx * step
                ry = iy + rdy * step
                rz = cam_z + rdz * step * grid_step

                cix = round(rx)
                ciy = round(ry)
                cell = (cix, ciy)

                if rz <= 0:
                    if step > skip_near and cell in room_cells:
                        ray_counts[cell] = ray_counts.get(cell, 0) + 1
                        d = math.sqrt((cix - ix) ** 2 + (ciy - iy) ** 2)
                        if cell not in ray_dists or d < ray_dists[cell]:
                            ray_dists[cell] = d
                    break

                if cell not in room_cells:
                    break

                obs_h = height_map.get(cell, 0.0)
                if obs_h > 0 and rz <= obs_h:
                    if step > skip_near:
                        ray_counts[cell] = ray_counts.get(cell, 0) + 1
                        d = math.sqrt((cix - ix) ** 2 + (ciy - iy) ** 2)
                        if cell not in ray_dists or d < ray_dists[cell]:
                            ray_dists[cell] = d
                    break

                if step > skip_near:
                    ray_counts[cell] = ray_counts.get(cell, 0) + 1
                    d = math.sqrt((cix - ix) ** 2 + (ciy - iy) ** 2)
                    if cell not in ray_dists or d < ray_dists[cell]:
                        ray_dists[cell] = d

    vis: dict[tuple[int, int], float] = {}
    total_rays = h_rays * v_rays
    for cell, count in ray_counts.items():
        d = ray_dists.get(cell, 1.0)
        vis[cell] = (count / total_rays) / max(d, 1.0)

    return vis


def compute_fov_difficulty(
    path_states: list[tuple[int, int, int]],
    goal_ix: int, goal_iy: int, goal_yaw: int,
    walkable: set[tuple[int, int]],
    *,
    room_cells: set[tuple[int, int]] | None = None,
    height_map: dict[tuple[int, int], float] | None = None,
    camera_height: float = 1.6,
    h_fov_deg: float = 90.0,
    v_fov_deg: float = 90.0,
    grid_step: float = 0.25,
) -> dict:
    """Compute FOV-based difficulty metrics along a BFS path."""
    if not path_states:
        return {
            "init_overlap": 0.0, "coverage_curve": [], "relevance_curve": [],
            "first_overlap_step": 0, "first_overlap_ratio": 0.0,
            "coverage_auc": 0.0, "weighted_coverage_auc": 0.0,
            "relevance_auc": 0.0, "weighted_relevance_auc": 0.0,
            "difficulty_score": 0.0, "path_length": 0, "num_turns": 0,
        }

    fov_kw: dict = dict(
        room_cells=room_cells, height_map=height_map,
        camera_height=camera_height, h_fov_deg=h_fov_deg,
        v_fov_deg=v_fov_deg, grid_step=grid_step,
    )
    W_goal = weighted_visible_cells(goal_ix, goal_iy, goal_yaw, walkable, **fov_kw)
    w_goal_total = sum(W_goal.values()) if W_goal else 1.0

    cumulative_fov: dict[tuple[int, int], float] = {}
    coverage_curve: list[float] = []
    relevance_curve: list[float] = []
    first_overlap_step = len(path_states)
    found_first = False

    for step_i, (six, siy, syaw) in enumerate(path_states):
        W_step = weighted_visible_cells(six, siy, syaw, walkable, **fov_kw)

        for cell, w in W_step.items():
            cumulative_fov[cell] = max(cumulative_fov.get(cell, 0), w)

        cov = sum(
            min(cumulative_fov.get(c, 0), w) for c, w in W_goal.items()
        ) / max(w_goal_total, 1e-6)
        coverage_curve.append(cov)

        w_step_total = sum(W_step.values()) if W_step else 0.0
        if w_step_total > 1e-6:
            rel = sum(
                min(W_step.get(c, 0), w) for c, w in W_goal.items()
            ) / w_step_total
        else:
            rel = 0.0
        relevance_curve.append(rel)

        if not found_first and cov > 0:
            first_overlap_step = step_i
            found_first = True

    if not found_first:
        first_overlap_step = len(path_states)

    n = len(coverage_curve)
    path_len = max(len(path_states) - 1, 1)
    alpha = 0.5
    weights = [alpha ** (i / max(n - 1, 1)) for i in range(n)]
    w_total = sum(weights) if weights else 1.0

    coverage_auc = sum(coverage_curve) / max(n, 1)
    weighted_coverage_auc = sum(
        o * w for o, w in zip(coverage_curve, weights)
    ) / max(w_total, 1e-6)

    relevance_auc = sum(relevance_curve) / max(n, 1)
    weighted_relevance_auc = sum(
        o * w for o, w in zip(relevance_curve, weights)
    ) / max(w_total, 1e-6)

    difficulty_score = path_len * (1 - weighted_coverage_auc) * (1 - weighted_relevance_auc)

    return {
        "init_overlap": coverage_curve[0] if coverage_curve else 0.0,
        "coverage_curve": coverage_curve,
        "relevance_curve": relevance_curve,
        "first_overlap_step": first_overlap_step,
        "first_overlap_ratio": first_overlap_step / path_len,
        "coverage_auc": coverage_auc,
        "weighted_coverage_auc": weighted_coverage_auc,
        "relevance_auc": relevance_auc,
        "weighted_relevance_auc": weighted_relevance_auc,
        "difficulty_score": difficulty_score,
        "path_length": path_len,
        "num_turns": sum(
            1 for i in range(1, len(path_states))
            if path_states[i][2] != path_states[i - 1][2]
        ),
    }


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
