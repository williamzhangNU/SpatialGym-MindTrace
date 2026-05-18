"""Phase-1 (shared) preprocess for environmental-scale navigation tasks.

Computes the state graph (open positions × 4 yaws), per-state FOV
visibility, pairwise overlap, and the set of reachable (init, goal) pairs
with their shortest BFS state-step distance + raw S/G FOV-IoU.

Outputs three JSON files into each scene directory:

- ``visibility.json``   per-state total weight + sparse pairwise overlap
                        (runtime-friendly aggregates for the CR fov_iou metric).
- ``fov_cells.json``    per-state visible cell list with weights (preprocess-
                        only; CR D-score + NPD demo-gen reconstruct ``W_matrix``
                        from this).
- ``pair_candidates.json``  states list + all (init_idx, goal_idx, L_opt,
                            state_iou) pairs reachable within ``max_path_len``.

Task-specific phase-2 scripts (``camera_relocalization/precompute_cr_difficulty.py``,
``novel_path_discovery/precompute_npd_demo.py``) consume these files and emit
a per-task ``pairs.json``.

CLI: single ``--scene-dir`` or batch ``--dataset-dir`` with ``--dataset-type``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from walkable_grid import (  # noqa: E402
    find_scene_dirs,
    load_walkable_cells,
    weighted_visible_cells,
)


# Forward direction per yaw_idx (East=0, North=1, West=2, South=3).
_FORWARD_DX = [1, 0, -1, 0]
_FORWARD_DY = [0, 1, 0, -1]

# Default BFS cap — sized for the widest task. CR uses ≤20, NPD ≤12; 20 covers both.
DEFAULT_MAX_PATH_LEN: int = 20

# Shared init/goal pose quality filter applied at phase-1:
#   1. ``omni_vis ≥ MIN_OMNI_SCORE`` (per position): drop dead-corner positions.
#   2. ``best_yaw_for_pos = argmax_y W_sums[(pos, y)]``: each valid position
#      contributes 1 state at its most-informative yaw.
# Both CR and NPD phase-2 consume the filtered ``pair_candidates::pairs`` +
# ``valid_state_indices`` directly without re-applying the filter.
MIN_OMNI_SCORE: float = 150.0


# -- Open-position filter ------------------------------------------------------

def _select_open_positions(
    walkable: set[tuple[int, int]],
    main_comp_cells: list[tuple[int, int]],
    step: float,
    move_step: float,
    min_open_depth: int,
) -> list[tuple[int, int]]:
    """Pick the parity group with most cells, then drop cells lacking a
    ``min_open_depth``-deep open corridor in any direction.

    Forward action moves ``move_step / step`` cells; cells with matching
    parity are mutually reachable. Selecting the largest parity group avoids
    isolated checkerboard pockets.
    """
    cells_per_move = max(1, round(move_step / step))
    parity_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ix, iy in main_comp_cells:
        key = (ix % cells_per_move, iy % cells_per_move)
        parity_groups.setdefault(key, []).append((ix, iy))
    positions = max(parity_groups.values(), key=len)

    def _open_depth(ix: int, iy: int, yaw: int) -> int:
        dx, dy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
        d = 0
        cx, cy = ix + dx, iy + dy
        while (cx, cy) in walkable:
            d += 1
            cx += dx
            cy += dy
        return d

    return [
        p for p in positions
        if max(_open_depth(p[0], p[1], y) for y in range(4)) >= min_open_depth
    ]


# -- FOV + W_matrix ------------------------------------------------------------

def _compute_fov(
    states: list[tuple[int, int, int]],
    walkable: set[tuple[int, int]],
    fov_kw: dict,
) -> dict[tuple[int, int, int], dict[tuple[int, int], float]]:
    """Per-state visible cells with weights (delegates to walkable_grid.fov)."""
    cache: dict[tuple[int, int, int], dict[tuple[int, int], float]] = {}
    for i, (ix, iy, yaw) in enumerate(states):
        cache[(ix, iy, yaw)] = weighted_visible_cells(ix, iy, yaw, walkable, **fov_kw)
        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(states)} states computed...")
    return cache


def _build_w_matrix(
    states: list[tuple[int, int, int]],
    fov_cache: dict[tuple[int, int, int], dict[tuple[int, int], float]],
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Build dense ``(N_states, N_cells)`` weight matrix + per-state sums."""
    all_cells: set[tuple[int, int]] = set()
    for w in fov_cache.values():
        all_cells.update(w.keys())
    cells_list = sorted(all_cells)
    cell_to_idx = {c: i for i, c in enumerate(cells_list)}

    W_matrix = np.zeros((len(states), len(cells_list)), dtype=np.float32)
    for si, state in enumerate(states):
        for cell, w in fov_cache[state].items():
            W_matrix[si, cell_to_idx[cell]] = w
    return W_matrix, W_matrix.sum(axis=1), cells_list


def _build_overlap_matrix(W_matrix: np.ndarray) -> np.ndarray:
    """Pairwise weighted-FOV overlap ``Σ_c min(W_i, W_j)`` (symmetric)."""
    n = W_matrix.shape[0]
    overlap = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        overlap[i] = np.minimum(W_matrix, W_matrix[i][None, :]).sum(axis=1)
    return overlap


# -- State-graph BFS + pair enumeration ----------------------------------------

def _reverse_bfs_distances(
    goal: tuple[int, int, int],
    walkable: set[tuple[int, int]],
    adjacency: dict[tuple[int, int], list[int]],
    max_depth: int,
) -> dict[tuple[int, int, int], int]:
    """Reverse BFS from ``goal`` — returns ``{state: dist_to_goal}`` up to ``max_depth``.

    State transitions match the runtime ``apply_forward_tensor`` semantics:
    forward = 2-cell move with 2-edge adjacency check; rotations are in-place.
    """
    dist: dict[tuple[int, int, int], int] = {goal: 0}
    queue: deque[tuple[int, int, int]] = deque([goal])
    while queue:
        ix, iy, yaw = queue.popleft()
        cur_dist = dist[(ix, iy, yaw)]
        if cur_dist >= max_depth:
            continue

        # Reverse forward: the prev state moved forward into (ix, iy, yaw).
        a_dx, a_dy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
        px, py = ix - 2 * a_dx, iy - 2 * a_dy
        mid_px, mid_py = ix - a_dx, iy - a_dy
        adj1 = adjacency.get((px, py))
        adj2 = adjacency.get((mid_px, mid_py))
        if (adj1 is not None and adj1[yaw]
                and adj2 is not None and adj2[yaw]):
            neighbour = (px, py, yaw)
            if neighbour not in dist:
                dist[neighbour] = cur_dist + 1
                queue.append(neighbour)

        # Reverse rotations (in-place yaw change).
        for dyaw in (1, 2, 3):
            neighbour = (ix, iy, (yaw + dyaw) % 4)
            if neighbour not in dist:
                dist[neighbour] = cur_dist + 1
                queue.append(neighbour)
    return dist


def _compute_valid_state_indices(
    open_positions: list[tuple[int, int]],
    state_to_idx: dict[tuple[int, int, int], int],
    W_sums: np.ndarray,
    min_omni_score: float,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Filter `(pos × 4 yaws)` states down to best-yaw-only valid states.

    Applies the shared phase-1 quality filter:

    1. ``omni_vis_per_pos[pos] = Σ_y W_sums[(pos, y)]``
    2. ``valid_positions = {pos : omni_vis ≥ min_omni_score}``
    3. ``best_yaw_for_pos[pos] = argmax_y W_sums[(pos, y)]``  (per valid pos)

    Returns:
        ``(valid_state_indices, valid_positions)`` — ``valid_state_indices`` is a
        **sorted** list of ints indexing into the ``states`` list, one per
        valid position at its ``best_yaw``. ``valid_positions`` is the kept
        ``(ix, iy)`` set for stats / logging.
    """
    fov_scores: dict[tuple[int, int, int], float] = {
        (ix, iy, yaw): float(W_sums[state_to_idx[(ix, iy, yaw)]])
        for ix, iy in open_positions for yaw in range(4)
    }
    omni_vis = {
        pos: sum(fov_scores[(pos[0], pos[1], y)] for y in range(4))
        for pos in open_positions
    }
    valid_positions = [pos for pos in open_positions if omni_vis[pos] >= min_omni_score]
    # ``argmax_y`` over 4 yaws — ties broken by smallest yaw (matches Python
    # ``max`` stable behaviour on iterables with equal values).
    best_yaw_for_pos = {
        pos: max(range(4), key=lambda y, p=pos: fov_scores[(p[0], p[1], y)])
        for pos in valid_positions
    }
    valid_state_indices = sorted(
        state_to_idx[(p[0], p[1], best_yaw_for_pos[p])] for p in valid_positions
    )
    return valid_state_indices, valid_positions


def _enumerate_pairs(
    states: list[tuple[int, int, int]],
    state_to_idx: dict[tuple[int, int, int], int],
    walkable: set[tuple[int, int]],
    adjacency: dict[tuple[int, int], list[int]],
    W_sums: np.ndarray,
    overlap_matrix: np.ndarray,
    max_path_len: int,
    valid_state_set: set[int],
) -> list[dict]:
    """For each VALID goal state, reverse BFS and emit pairs only when init is also valid.

    ``valid_state_set`` is the result of :func:`_compute_valid_state_indices` —
    enforces the shared ``omni_vis`` + ``best_yaw`` quality filter at phase-1
    so CR / NPD phase-2 don't re-filter.
    """
    pairs: list[dict] = []
    n_done = 0
    # Sort goals by index so the order matches CR's original ``valid_goals``
    # iteration (sorted by open_positions → state_to_idx). Critical for
    # bit-identical CR pairs.json regression.
    valid_goal_states = [states[gi] for gi in sorted(valid_state_set)]
    for goal in valid_goal_states:
        gi = state_to_idx[goal]
        dist = _reverse_bfs_distances(goal, walkable, adjacency, max_path_len)
        g_w = float(W_sums[gi])
        for init, d in dist.items():
            if init == goal:
                continue
            ii = state_to_idx.get(init)
            if ii is None or ii not in valid_state_set:
                continue
            inter = float(overlap_matrix[ii, gi])
            union = float(W_sums[ii]) + g_w - inter
            state_iou = inter / union if union > 1e-9 else 0.0
            pairs.append({
                "init_idx": ii,
                "goal_idx": gi,
                "L_opt": int(d),
                "state_iou": round(state_iou, 4),
            })
        n_done += 1
        if n_done % 200 == 0:
            print(f"    {n_done}/{len(states)} goals expanded, {len(pairs)} pairs so far...")
    return pairs


# -- JSON writers --------------------------------------------------------------

def _write_visibility(
    out_path: Path,
    states: list[tuple[int, int, int]],
    W_sums: np.ndarray,
    overlap_matrix: np.ndarray,
    config: dict,
    sparsity_threshold: float = 1e-4,
) -> None:
    """Write ``visibility.json`` (W_sums + sparse upper-triangle overlap).

    Schema preserved from the previous monolithic preprocess so existing
    CR runtime + viz scripts read it byte-identically.
    """
    n = len(states)
    overlap_entries: list[tuple[int, int, float]] = []
    for i in range(n):
        row = overlap_matrix[i, i + 1:]
        nz = np.where(row >= sparsity_threshold)[0]
        for offset in nz:
            j = int(i + 1 + offset)
            overlap_entries.append((i, j, float(row[offset])))

    with open(out_path, "w") as f:
        f.write("{\n")
        f.write('  "config": ' + json.dumps(config, indent=2).replace("\n", "\n  ") + ",\n")
        f.write(f'  "n_states": {n},\n')
        f.write(f'  "n_overlap_entries": {len(overlap_entries)},\n')
        f.write('  "states": [\n')
        for i, s in enumerate(states):
            suffix = "," if i < n - 1 else ""
            f.write(f"    [{s[0]},{s[1]},{s[2]}]{suffix}\n")
        f.write("  ],\n")
        f.write('  "W_sums": [\n')
        for i in range(n):
            suffix = "," if i < n - 1 else ""
            f.write(f"    {round(float(W_sums[i]), 4)}{suffix}\n")
        f.write("  ],\n")
        f.write('  "overlap": {\n')
        for k, (i, j, v) in enumerate(overlap_entries):
            suffix = "," if k < len(overlap_entries) - 1 else ""
            f.write(f'    "{i},{j}": {round(v, 4)}{suffix}\n')
        f.write("  }\n}\n")


def _write_fov_cells(
    out_path: Path,
    states: list[tuple[int, int, int]],
    fov_cache: dict[tuple[int, int, int], dict[tuple[int, int], float]],
    config: dict,
) -> None:
    """Write ``fov_cells.json`` (per-state list of ``[ix, iy, weight]`` entries).

    Consumed by phase-2 scripts to rebuild ``W_matrix`` without re-casting rays.
    NPD's phase-2 uses only ``(ix, iy)`` for binary cell-membership FOV-IoU and
    silently drops the weight column; CR's phase-2 uses the full triple. Keeping
    weight in the file means a future CR variant (e.g. weighted-path-FOV) can be
    added without re-running ray casts.
    """
    with open(out_path, "w") as f:
        f.write("{\n")
        f.write('  "config": ' + json.dumps(config, indent=2).replace("\n", "\n  ") + ",\n")
        f.write(f'  "n_states": {len(states)},\n')
        f.write('  "states": [\n')
        for i, s in enumerate(states):
            suffix = "," if i < len(states) - 1 else ""
            f.write(f"    [{s[0]},{s[1]},{s[2]}]{suffix}\n")
        f.write("  ],\n")
        f.write('  "cells_per_state": [\n')
        for i, s in enumerate(states):
            entries = sorted(fov_cache[s].items())
            row = "[" + ",".join(f"[{c[0]},{c[1]},{round(w, 4)}]" for c, w in entries) + "]"
            suffix = "," if i < len(states) - 1 else ""
            f.write(f"    {row}{suffix}\n")
        f.write("  ]\n}\n")


def _write_pair_candidates(
    out_path: Path,
    states: list[tuple[int, int, int]],
    valid_state_indices: list[int],
    pairs: list[dict],
    config: dict,
    stats: dict,
) -> None:
    """Write ``pair_candidates.json``.

    Schema:
        ``config``: FOV / grid / pair-enumeration params + ``omni_vis_threshold``.
        ``stats``:  pair counts + state_iou aggregates + ``n_valid_positions`` /
                    ``n_valid_states``.
        ``states``: ``[[ix, iy, yaw], ...]`` — ALL 4-yaw × open_positions
                    (preserved for CR runtime ``VisibilityData::score`` lookup
                    and NPD preprocess ``_path_fov_union`` over intermediate
                    demo states).
        ``valid_state_indices``: sorted ``[int, ...]`` indexing into ``states``
                                 for the best-yaw-per-valid-position subset.
        ``pairs``:  only enumerated between ``valid_state_indices`` (CR / NPD
                    phase-2 consume directly without re-filter).
    """
    with open(out_path, "w") as f:
        f.write("{\n")
        f.write('  "config": ' + json.dumps(config, indent=2).replace("\n", "\n  ") + ",\n")
        f.write('  "stats": ' + json.dumps(stats, indent=2).replace("\n", "\n  ") + ",\n")
        f.write('  "states": [\n')
        for i, s in enumerate(states):
            suffix = "," if i < len(states) - 1 else ""
            f.write(f"    [{s[0]},{s[1]},{s[2]}]{suffix}\n")
        f.write("  ],\n")
        f.write('  "valid_state_indices": [\n')
        for i, idx in enumerate(valid_state_indices):
            suffix = "," if i < len(valid_state_indices) - 1 else ""
            f.write(f"    {idx}{suffix}\n")
        f.write("  ],\n")
        f.write('  "pairs": [\n')
        for i, p in enumerate(pairs):
            suffix = "," if i < len(pairs) - 1 else ""
            f.write("    " + json.dumps(p, separators=(",", ":")) + suffix + "\n")
        f.write("  ]\n}\n")


# -- Main entry point ----------------------------------------------------------

def compute_state_graph(
    scene_dir: Path,
    camera_height: float = 1.6,
    h_fov_deg: float = 90.0,
    v_fov_deg: float = 90.0,
    move_step: float = 0.5,
    min_open_depth: int = 2,
    max_path_len: int = DEFAULT_MAX_PATH_LEN,
) -> int:
    """Run shared phase-1 for one scene. Returns number of (init, goal) pairs.

    Returns ``-1`` if the scene is empty / lacks walkable data.
    """
    walkable_json = scene_dir / "walkable_cells.json"
    if not walkable_json.exists():
        print(f"  [SKIP] No walkable_cells.json in {scene_dir}")
        return -1

    t0 = time.time()
    (step, cells_list, walkable, _room_ids, adjacency,
     components, height_map, room_cells) = load_walkable_cells(walkable_json)
    # The state-graph transitions and downstream BFS hard-code a 2-cell forward
    # move (see line 165 and ``_FORWARD_STEP_CELLS`` consumers in phase-2). If
    # ``move_step / step`` ever changes from 2, reachability and ``L_opt`` will
    # silently diverge from the runtime env, so fail fast.
    if abs(move_step / step - 2.0) > 1e-6:
        raise ValueError(
            f"Unsupported move_step={move_step} for grid step={step}: "
            "phase-1/phase-2 assume a 2-cell forward move (move_step / step == 2)."
        )
    if not cells_list:
        print(f"  [SKIP] No walkable cells in {scene_dir}")
        return -1

    main_comp = [cells_list[i] for i in components[0]] if components else cells_list
    open_positions = _select_open_positions(
        walkable, main_comp, step, move_step, min_open_depth,
    )
    if not open_positions:
        print(f"  [SKIP] No open positions in {scene_dir}")
        return -1

    all_states = [(ix, iy, yaw) for ix, iy in open_positions for yaw in range(4)]
    state_to_idx = {s: i for i, s in enumerate(all_states)}
    print(f"  {len(open_positions)} positions, {len(all_states)} states")

    # Step 1: FOV per state.
    print("  Step 1: FOV ray-cast per state...")
    t1 = time.time()
    use_3d = bool(room_cells and height_map)
    fov_kw: dict = {}
    if use_3d:
        fov_kw = dict(
            room_cells=room_cells, height_map=height_map,
            camera_height=camera_height, h_fov_deg=h_fov_deg,
            v_fov_deg=v_fov_deg, grid_step=step,
        )
    fov_cache = _compute_fov(all_states, walkable, fov_kw)
    print(f"  Step 1 done: {time.time() - t1:.1f}s")

    # Step 2: W_matrix + W_sums + overlap.
    print("  Step 2: W_matrix + pairwise overlap...")
    t2 = time.time()
    W_matrix, W_sums, _cells = _build_w_matrix(all_states, fov_cache)
    overlap_matrix = _build_overlap_matrix(W_matrix)
    print(
        f"  Step 2 done: {time.time() - t2:.1f}s, "
        f"W_matrix ({W_matrix.shape}), {W_matrix.nbytes / 1024 / 1024:.1f} MB"
    )

    # Step 2.5: shared init/goal pose quality filter — drop dead-corner
    # positions + collapse 4 yaws → best yaw per valid position.
    print(f"  Step 2.5: omni_vis ≥ {MIN_OMNI_SCORE:.0f} + best_yaw filter...")
    valid_state_indices, valid_positions = _compute_valid_state_indices(
        open_positions, state_to_idx, W_sums, MIN_OMNI_SCORE,
    )
    valid_state_set = set(valid_state_indices)
    print(
        f"  Step 2.5 done: {len(valid_positions)}/{len(open_positions)} valid pos, "
        f"{len(valid_state_indices)} valid states (best-yaw per pos)"
    )

    # Step 3: reverse BFS + pair enumeration (filtered to valid × valid).
    print("  Step 3: reverse BFS + pair enumeration (valid × valid only)...")
    t3 = time.time()
    pairs = _enumerate_pairs(
        all_states, state_to_idx, walkable, adjacency,
        W_sums, overlap_matrix, max_path_len, valid_state_set,
    )
    print(f"  Step 3 done: {time.time() - t3:.1f}s, {len(pairs)} pairs")

    # Step 4: write outputs.
    fov_cfg = {
        "camera_height": camera_height,
        "h_fov_deg": h_fov_deg,
        "v_fov_deg": v_fov_deg,
        "grid_step": step,
        "use_3d_fov": use_3d,
    }
    pair_cfg = {**fov_cfg, "move_step": move_step,
                "min_open_depth": min_open_depth, "max_path_len": max_path_len,
                "omni_vis_threshold": MIN_OMNI_SCORE}
    siou_values = [p["state_iou"] for p in pairs]
    pair_stats = {
        "n_positions": len(open_positions),
        "n_states": len(all_states),
        "n_valid_positions": len(valid_positions),
        "n_valid_states": len(valid_state_indices),
        "n_pairs": len(pairs),
        "state_iou_p50": round(float(np.median(siou_values)), 4) if siou_values else 0.0,
        "state_iou_mean": round(float(np.mean(siou_values)), 4) if siou_values else 0.0,
    }
    _write_visibility(scene_dir / "visibility.json",
                      all_states, W_sums, overlap_matrix, fov_cfg)
    _write_fov_cells(scene_dir / "fov_cells.json",
                     all_states, fov_cache, fov_cfg)
    _write_pair_candidates(scene_dir / "pair_candidates.json",
                           all_states, valid_state_indices, pairs, pair_cfg, pair_stats)

    print(
        f"  {scene_dir.name}: {len(open_positions)} pos, {len(all_states)} states, "
        f"{len(valid_state_indices)} valid, {len(pairs)} pairs "
        f"({time.time() - t0:.1f}s)"
    )
    return len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase-1 shared preprocess: state graph + FOV + pair enumeration.",
    )
    parser.add_argument("--scene-dir", type=Path, default=None,
                        help="Process a single scene directory.")
    parser.add_argument("--dataset-dir", type=Path, default=None,
                        help="Process all scenes under this dataset root.")
    parser.add_argument("--dataset-type", type=str, default="interioragent",
                        choices=["interioragent", "internscenes-gen", "scenesmith"])
    parser.add_argument("--camera-height", type=float, default=1.6)
    parser.add_argument("--h-fov", type=float, default=90.0)
    parser.add_argument("--v-fov", type=float, default=90.0)
    parser.add_argument("--move-step", type=float, default=0.5)
    parser.add_argument("--min-open-depth", type=int, default=2)
    parser.add_argument("--max-path-len", type=int, default=DEFAULT_MAX_PATH_LEN,
                        help=f"BFS cap for pair enumeration (default: {DEFAULT_MAX_PATH_LEN}).")
    args = parser.parse_args()

    if args.scene_dir is None and args.dataset_dir is None:
        parser.error("Provide --scene-dir or --dataset-dir.")

    kw = dict(
        camera_height=args.camera_height,
        h_fov_deg=args.h_fov, v_fov_deg=args.v_fov,
        move_step=args.move_step,
        min_open_depth=args.min_open_depth,
        max_path_len=args.max_path_len,
    )
    if args.scene_dir:
        compute_state_graph(args.scene_dir.resolve(), **kw)
    else:
        scene_dirs = find_scene_dirs(args.dataset_dir.resolve(), args.dataset_type)
        if not scene_dirs:
            print(f"No scenes found under {args.dataset_dir}")
            return
        total = 0
        for sd in scene_dirs:
            n = compute_state_graph(sd, **kw)
            if n > 0:
                total += n
        print(f"\nDone. {len(scene_dirs)} scene(s), {total} total pairs.")


if __name__ == "__main__":
    main()
