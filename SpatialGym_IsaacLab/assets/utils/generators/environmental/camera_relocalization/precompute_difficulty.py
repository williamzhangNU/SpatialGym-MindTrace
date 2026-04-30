"""Pre-compute difficulty scores for all valid (init, goal) state pairs.

Writes ``difficulty_scores.json`` per scene so the runtime env can sample
task pairs by difficulty without any online BFS or FOV computation.

``precompute_difficulty`` is a single large function by design: the six
steps form a strict linear pipeline where each step consumes the numpy
matrices produced by earlier steps. Splitting into helpers would require
threading ~6 arrays through each signature, which hurts readability more
than the length does.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from walkable_grid import (
    find_scene_dirs,
    load_walkable_cells,
    weighted_visible_cells,
)


# Forward direction per yaw_idx: East=(+1,0), North=(0,+1), West=(-1,0), South=(0,-1)
_FORWARD_DX = [1, 0, -1, 0]
_FORWARD_DY = [0, 1, 0, -1]
_DIR_MAP = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}

# Tier constraints — kept in sync with ``constants.py::DIFFICULTY_CONSTRAINTS``.
_CONSTRAINTS: dict[int, dict[str, tuple]] = {
    1: {"d_range": (0.0, 1.5),  "len_range": (1, 6)},
    2: {"d_range": (1.5, 2.5),  "len_range": (7, 11)},
    3: {"d_range": (2.5, 5.0),  "len_range": (12, 20)},
}

_MAX_PATH_LEN = max(c["len_range"][1] for c in _CONSTRAINTS.values())  # BFS cap


def _assign_tier(d_score: float, path_len: int) -> int | None:
    """Return tier 1/2/3 if (d_score, path_len) matches a constraint, else None."""
    for tier, cons in _CONSTRAINTS.items():
        d_lo, d_hi = cons["d_range"]
        l_lo, l_hi = cons["len_range"]
        if d_lo <= d_score < d_hi and l_lo <= path_len <= l_hi:
            return tier
    return None


def _reverse_bfs(
    goal_ix: int, goal_iy: int, goal_yaw: int,
    walkable: set[tuple[int, int]],
    adjacency: dict[tuple[int, int], list[int]],
    max_depth: int = _MAX_PATH_LEN,
) -> tuple[dict[tuple[int, int, int], int], dict[tuple[int, int, int], tuple[int, int, int]]]:
    """Reverse BFS from goal. Returns (dist_map, parent_map).

    Stops expanding beyond max_depth to avoid computing unreachable-in-time states.
    """
    goal = (goal_ix, goal_iy, goal_yaw)
    dist_map: dict[tuple[int, int, int], int] = {goal: 0}
    parent_map: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    queue: deque[tuple[int, int, int]] = deque([goal])

    while queue:
        ix, iy, yaw = queue.popleft()
        cur_dist = dist_map[(ix, iy, yaw)]
        if cur_dist >= max_depth:
            continue
        rev_neighbors: list[tuple[int, int, int]] = []

        # Reverse of forward move
        a_dx, a_dy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
        px, py = ix - 2 * a_dx, iy - 2 * a_dy
        mid_px, mid_py = ix - a_dx, iy - a_dy
        d_idx = _DIR_MAP.get((a_dx, a_dy))
        adj1 = adjacency.get((px, py))
        adj2 = adjacency.get((mid_px, mid_py))
        if (d_idx is not None
                and adj1 is not None and adj1[d_idx]
                and adj2 is not None and adj2[d_idx]):
            rev_neighbors.append((px, py, yaw))

        # Reverse of rotations
        rev_neighbors.append((ix, iy, (yaw - 1) % 4))
        rev_neighbors.append((ix, iy, (yaw + 1) % 4))
        rev_neighbors.append((ix, iy, (yaw + 2) % 4))

        for state in rev_neighbors:
            if state not in dist_map:
                dist_map[state] = cur_dist + 1
                parent_map[state] = (ix, iy, yaw)
                queue.append(state)

    return dist_map, parent_map


def _reconstruct_path(
    init_state: tuple[int, int, int],
    parent_map: dict[tuple[int, int, int], tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """Reconstruct forward path from init to goal."""
    path = [init_state]
    cur = init_state
    while cur in parent_map:
        cur = parent_map[cur]
        path.append(cur)
    return path


def _write_visibility(
    out_path: Path,
    states: list[tuple[int, int, int]],
    W_sums: np.ndarray,
    overlap_matrix: np.ndarray,
    config: dict,
    sparsity_threshold: float = 1e-4,
) -> None:
    """Write ``visibility.json``: per-state view weight + sparse pairwise overlap.

    Enables O(1) weighted-FOV-IOU lookup at runtime:

        iou(i, j) = overlap[i,j] / (W_sums[i] + W_sums[j] - overlap[i,j])

    where ``overlap[i, j] = Σ_c min(W_i[c], W_j[c])`` (symmetric). Only the
    upper triangle (``i < j``) of the overlap matrix is stored and zeros
    below ``sparsity_threshold`` are dropped — most cross-room state pairs
    have zero overlap.

    Args:
        out_path: Output JSON path.
        states: ``(ix, iy, yaw)`` tuples in index order.
        W_sums: Per-state total visible-cell weight, shape ``(N,)``.
        overlap_matrix: Pairwise overlap, shape ``(N, N)`` symmetric.
        config: FOV / grid config block to embed (mirrors difficulty_scores.json).
        sparsity_threshold: Drop entries with overlap below this value.
    """
    N = len(states)
    assert W_sums.shape == (N,), f"W_sums shape mismatch: {W_sums.shape} vs ({N},)"
    assert overlap_matrix.shape == (N, N), (
        f"overlap_matrix shape mismatch: {overlap_matrix.shape} vs ({N}, {N})"
    )

    # Collect sparse upper-triangle entries.
    overlap_entries: list[tuple[int, int, float]] = []
    for i in range(N):
        row = overlap_matrix[i, i + 1 :]
        nz = np.where(row >= sparsity_threshold)[0]
        for offset in nz:
            j = int(i + 1 + offset)
            overlap_entries.append((i, j, float(row[offset])))

    with open(out_path, "w") as f:
        f.write("{\n")
        f.write('  "config": ' + json.dumps(config, indent=2).replace("\n", "\n  ") + ",\n")
        f.write('  "n_states": ' + str(N) + ',\n')
        f.write('  "n_overlap_entries": ' + str(len(overlap_entries)) + ',\n')
        f.write('  "states": [\n')
        for i, s in enumerate(states):
            suffix = "," if i < N - 1 else ""
            f.write(f"    [{s[0]},{s[1]},{s[2]}]{suffix}\n")
        f.write("  ],\n")
        f.write('  "W_sums": [\n')
        for i in range(N):
            suffix = "," if i < N - 1 else ""
            f.write(f"    {round(float(W_sums[i]), 4)}{suffix}\n")
        f.write("  ],\n")
        f.write('  "overlap": {\n')
        for k, (i, j, v) in enumerate(overlap_entries):
            suffix = "," if k < len(overlap_entries) - 1 else ""
            f.write(f'    "{i},{j}": {round(v, 4)}{suffix}\n')
        f.write("  }\n")
        f.write("}\n")


def _write_difficulty_scores(out_path: Path, output: dict) -> None:
    """Write ``difficulty_scores.json`` with a pretty header and compact per-line pairs.

    Layout: ``config`` and ``stats`` use ``indent=2`` for human inspection;
    ``pairs`` are compact one-per-line so ``grep`` / ``jq`` / diffs work
    element-wise. Disk overhead vs fully compact is ~1.5 % (one newline per
    pair); vs full pretty is ~3× smaller.
    """
    with open(out_path, "w") as f:
        f.write("{\n")
        f.write('  "config": ' + json.dumps(output["config"], indent=2).replace("\n", "\n  ") + ",\n")
        f.write('  "stats": ' + json.dumps(output["stats"], indent=2).replace("\n", "\n  ") + ",\n")
        f.write('  "pairs": [\n')
        pairs = output["pairs"]
        for i, p in enumerate(pairs):
            suffix = "," if i < len(pairs) - 1 else ""
            f.write("    " + json.dumps(p, separators=(",", ":")) + suffix + "\n")
        f.write("  ]\n}\n")


def _compute_d_score_numpy(
    path_indices: list[int],
    goal_idx: int,
    W_matrix: np.ndarray,
    W_sums: np.ndarray,
    rel_lookup: np.ndarray,
) -> tuple[float, int]:
    """Compute difficulty score using numpy-vectorized visibility matrix.

    Args:
        path_indices: List of state indices along the path.
        goal_idx: State index of the goal.
        W_matrix: (N_states, N_cells) visibility weight matrix.
        W_sums: (N_states,) pre-computed row sums of W_matrix.
        rel_lookup: (N_states,) pre-computed relevance of each state w.r.t. goal.

    Returns:
        Tuple of (difficulty_score, path_length).
    """
    w_goal_total = W_sums[goal_idx]
    if w_goal_total < 1e-6:
        return 0.0, max(len(path_indices) - 1, 1)

    W_goal = W_matrix[goal_idx]
    n = len(path_indices)
    path_len = max(n - 1, 1)

    cumulative = np.zeros(W_matrix.shape[1], dtype=np.float32)
    cov_vals = np.empty(n, dtype=np.float32)
    rel_vals = np.empty(n, dtype=np.float32)

    for i, si in enumerate(path_indices):
        np.maximum(cumulative, W_matrix[si], out=cumulative)
        cov_vals[i] = np.minimum(cumulative, W_goal).sum() / w_goal_total
        rel_vals[i] = rel_lookup[si]

    alpha = 0.5
    denom = max(n - 1, 1)
    weights = alpha ** (np.arange(n, dtype=np.float32) / denom)
    w_total = weights.sum()
    wcov = (cov_vals * weights).sum() / max(w_total, 1e-6)
    wrel = (rel_vals * weights).sum() / max(w_total, 1e-6)
    return float(path_len * (1 - wcov) * (1 - wrel)), path_len


def precompute_difficulty(
    scene_dir: Path,
    camera_height: float = 1.6,
    h_fov_deg: float = 90.0,
    v_fov_deg: float = 90.0,
    move_step: float = 0.5,
    min_fov_score: float = 150.0,
    min_open_depth: int = 2,
) -> int:
    """Pre-compute difficulty scores for one scene.

    Args:
        scene_dir: Path to scene directory containing walkable_cells.json.
        camera_height: Camera height in metres.
        h_fov_deg: Horizontal FOV in degrees.
        v_fov_deg: Vertical FOV in degrees.
        move_step: Forward movement distance in metres.
        min_fov_score: Minimum total FOV weight for a state to be a valid goal.
        min_open_depth: Minimum forward depth for a position to be valid.

    Returns:
        Number of valid pairs found, or -1 on error.
    """
    walkable_json = scene_dir / "walkable_cells.json"
    if not walkable_json.exists():
        print(f"  [SKIP] No walkable_cells.json in {scene_dir}")
        return -1

    t0 = time.time()

    # Load walkable grid
    (step, cells_list, walkable, room_ids, adjacency,
     components, height_map, room_cells) = load_walkable_cells(walkable_json)

    if not cells_list:
        print(f"  [SKIP] No walkable cells in {scene_dir}")
        return -1

    # Get main component
    if components:
        main_comp_cells = [cells_list[i] for i in components[0]]
    else:
        main_comp_cells = cells_list

    # Parity grouping: move_step = N cells, only cells with matching parity are reachable
    cells_per_move = max(1, round(move_step / step))
    parity_groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ix, iy in main_comp_cells:
        key = (ix % cells_per_move, iy % cells_per_move)
        parity_groups.setdefault(key, []).append((ix, iy))
    positions = max(parity_groups.values(), key=len)

    # Filter positions with minimum forward depth
    def _open_depth(ix: int, iy: int, yaw: int) -> int:
        dx, dy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
        d = 0
        cx, cy = ix + dx, iy + dy
        while (cx, cy) in walkable:
            d += 1
            cx += dx
            cy += dy
        return d

    open_positions = [
        pos for pos in positions
        if max(_open_depth(pos[0], pos[1], y) for y in range(4)) >= min_open_depth
    ]

    if not open_positions:
        print(f"  [SKIP] No open positions in {scene_dir}")
        return -1

    # Enumerate all states: (ix, iy, yaw)
    all_states: list[tuple[int, int, int]] = []
    for ix, iy in open_positions:
        for yaw in range(4):
            all_states.append((ix, iy, yaw))

    state_to_idx = {s: i for i, s in enumerate(all_states)}

    print(f"  {len(open_positions)} positions, {len(all_states)} states")

    # Step 1: Pre-compute visibility for all states
    print("  Step 1: Pre-computing FOV visibility...")
    t1 = time.time()

    use_3d = bool(room_cells and height_map)
    fov_kw: dict = {}
    if use_3d:
        fov_kw = dict(
            room_cells=room_cells, height_map=height_map,
            camera_height=camera_height, h_fov_deg=h_fov_deg,
            v_fov_deg=v_fov_deg, grid_step=step,
        )

    W_cache: dict[tuple[int, int, int], dict[tuple[int, int], float]] = {}
    fov_scores: dict[tuple[int, int, int], float] = {}

    for i, state in enumerate(all_states):
        ix, iy, yaw = state
        vis = weighted_visible_cells(ix, iy, yaw, walkable, **fov_kw)
        W_cache[state] = vis
        fov_scores[state] = sum(vis.values())
        if (i + 1) % 500 == 0:
            print(f"    {i + 1}/{len(all_states)} states computed...")

    print(f"  Step 1 done: {time.time() - t1:.1f}s")

    # Convert W_cache to numpy matrix for fast D score computation
    all_cells_set: set[tuple[int, int]] = set()
    for w in W_cache.values():
        all_cells_set.update(w.keys())
    all_cells_list = sorted(all_cells_set)
    cell_to_idx = {c: i for i, c in enumerate(all_cells_list)}
    N_cells = len(all_cells_list)
    N_states = len(all_states)

    W_matrix = np.zeros((N_states, N_cells), dtype=np.float32)
    for si, state in enumerate(all_states):
        for cell, w in W_cache[state].items():
            W_matrix[si, cell_to_idx[cell]] = w
    W_sums = W_matrix.sum(axis=1)
    print(f"  W_matrix: ({N_states}, {N_cells}), {W_matrix.nbytes / 1024 / 1024:.1f} MB")

    # Per-state FOV scores
    for si, state in enumerate(all_states):
        fov_scores[state] = float(W_sums[si])

    # Omnidirectional vis per position: sum of all 4 yaw FOV scores
    omni_vis: dict[tuple[int, int], float] = {}
    for ix, iy in open_positions:
        total = 0.0
        for yaw in range(4):
            total += fov_scores.get((ix, iy, yaw), 0.0)
        omni_vis[(ix, iy)] = total

    # Best yaw per position: the single facing direction with highest FOV score
    best_yaw_for_pos: dict[tuple[int, int], int] = {
        (ix, iy): max(range(4), key=lambda y, ix=ix, iy=iy: fov_scores.get((ix, iy, y), 0.0))
        for ix, iy in open_positions
    }

    # Step 2: Filter valid goals by omnidirectional vis, keep only best yaw per position
    valid_goal_positions = {
        pos for pos, vis in omni_vis.items() if vis >= min_fov_score
    }
    valid_goals: list[tuple[int, int, int]] = [
        (ix, iy, best_yaw_for_pos[(ix, iy)])
        for ix, iy in valid_goal_positions
    ]
    print(f"  {len(valid_goals)} valid goals "
          f"({len(valid_goal_positions)}/{len(open_positions)} positions with omni_vis >= {min_fov_score})")

    if not valid_goals:
        print(f"  [SKIP] No valid goals in {scene_dir}")
        return -1

    # Step 3: Pre-compute N×N relevance matrix (rel_matrix[goal_idx, init_idx])
    # and N×N raw overlap_matrix (symmetric) for runtime weighted-FOV-IOU.
    print("  Step 3: Pre-computing N×N relevance + overlap matrices...")
    t1b = time.time()
    safe_sums = np.where(W_sums > 1e-6, W_sums, 1.0)
    rel_matrix = np.zeros((N_states, N_states), dtype=np.float32)
    overlap_matrix = np.zeros((N_states, N_states), dtype=np.float32)
    for gi in range(N_states):
        overlap = np.minimum(W_matrix, W_matrix[gi][None, :]).sum(axis=1)
        overlap_matrix[gi] = overlap
        rel_matrix[gi] = np.where(W_sums > 1e-6, overlap / safe_sums, 0.0)
    print(f"  Step 3 done: {time.time() - t1b:.1f}s, "
          f"rel_matrix: ({N_states}, {N_states}), {rel_matrix.nbytes / 1024 / 1024:.1f} MB")

    # Step 4: For each goal, reverse BFS + compute D scores
    print("  Step 4: Computing difficulty scores...")
    t2 = time.time()

    pairs: list[dict] = []
    # Pre-filter log for "before vs after" viz; binned into stats below.
    pre_d_values: list[float] = []
    pre_len_values: list[int] = []
    n_goals_done = 0

    for goal_state in valid_goals:
        gix, giy, gyaw = goal_state
        gi = state_to_idx[goal_state]
        dist_map, parent_map = _reverse_bfs(gix, giy, gyaw, walkable, adjacency)
        rel_lookup = rel_matrix[gi]

        for init_state in dist_map:
            if init_state == goal_state:
                continue
            if init_state not in state_to_idx:
                continue
            # Only use the best yaw for the init position
            iix, iiy, iyaw = init_state
            if iyaw != best_yaw_for_pos.get((iix, iiy)):
                continue

            path_states = _reconstruct_path(init_state, parent_map)
            if len(path_states) < 2:
                continue

            path_indices = [state_to_idx[s] for s in path_states]
            d_score, path_len = _compute_d_score_numpy(
                path_indices, gi, W_matrix, W_sums, rel_lookup,
            )
            pre_d_values.append(d_score)
            pre_len_values.append(path_len)
            tier = _assign_tier(d_score, path_len)
            if tier is None:
                continue   # Joint (D, len) didn't match any tier — drop pair.
            num_turns = sum(
                1 for i in range(1, len(path_states))
                if path_states[i][2] != path_states[i - 1][2]
            )

            pairs.append({
                "goal": list(goal_state),
                "init": list(init_state),
                "d": round(d_score, 3),
                "len": path_len,
                "turns": num_turns,
                "tier": tier,
            })

        n_goals_done += 1
        if n_goals_done % 100 == 0:
            print(f"    {n_goals_done}/{len(valid_goals)} goals done, "
                  f"{len(pairs)} pairs so far...")

    print(f"  Step 4 done: {time.time() - t2:.1f}s, {len(pairs)} total pairs")

    # Step 5: Compute FOV / vis stats for threshold tuning.
    fov_values = sorted(fov_scores.values())
    fov_stats = {
        "min": round(fov_values[0], 4),
        "p25": round(fov_values[len(fov_values) // 4], 4),
        "p50": round(fov_values[len(fov_values) // 2], 4),
        "p75": round(fov_values[3 * len(fov_values) // 4], 4),
        "max": round(fov_values[-1], 4),
    }
    omni_values = sorted(omni_vis.values())
    omni_stats = {
        "min": round(omni_values[0], 4),
        "p25": round(omni_values[len(omni_values) // 4], 4),
        "p50": round(omni_values[len(omni_values) // 2], 4),
        "p75": round(omni_values[3 * len(omni_values) // 4], 4),
        "max": round(omni_values[-1], 4),
    }

    # Step 6: D score distribution + per-tier counts (post joint-filter).
    d_values = sorted(p["d"] for p in pairs) if pairs else [0]
    d_stats = {
        "min": round(d_values[0], 3),
        "p25": round(d_values[len(d_values) // 4], 3),
        "p50": round(d_values[len(d_values) // 2], 3),
        "p75": round(d_values[3 * len(d_values) // 4], 3),
        "max": round(d_values[-1], 3),
        "count_d1": sum(1 for p in pairs if p["tier"] == 1),
        "count_d2": sum(1 for p in pairs if p["tier"] == 2),
        "count_d3": sum(1 for p in pairs if p["tier"] == 3),
    }

    # Pre-filter D / path-length histograms for "before vs after" viz.
    d_edges = np.arange(0.0, 30.5, 0.5)
    len_edges = np.arange(0.5, 31.5, 1.0)
    d_hist = np.histogram(pre_d_values, bins=d_edges)[0] if pre_d_values else np.zeros(60, dtype=int)
    len_hist = np.histogram(pre_len_values, bins=len_edges)[0] if pre_len_values else np.zeros(30, dtype=int)
    pre_filter_stats = {
        "n_total": len(pre_d_values),
        "n_kept": len(pairs),
        "d_bin_edges": [round(float(x), 2) for x in d_edges],
        "d_bin_counts": [int(c) for c in d_hist],
        "len_bin_edges": [int(x) for x in len_edges],
        "len_bin_counts": [int(c) for c in len_hist],
    }

    # Write output
    output = {
        "config": {
            "camera_height": camera_height,
            "h_fov_deg": h_fov_deg,
            "v_fov_deg": v_fov_deg,
            "move_step": move_step,
            "grid_step": step,
            "min_fov_score": min_fov_score,
            "min_open_depth": min_open_depth,
            "max_path_len": _MAX_PATH_LEN,
            "use_3d_fov": use_3d,
        },
        "stats": {
            "n_positions": len(open_positions),
            "n_states": len(all_states),
            "n_goals": len(valid_goals),
            "n_goal_positions": len(valid_goal_positions),
            "n_pairs": len(pairs),
            "pre_filter": pre_filter_stats,
            "fov_scores": fov_stats,
            "omni_vis": omni_stats,
            "d_scores": d_stats,
        },
        "pairs": pairs,
    }

    out_path = scene_dir / "difficulty_scores.json"
    _write_difficulty_scores(out_path, output)

    # Write pairwise visibility for runtime weighted-FOV-IOU metric.
    vis_config = {
        "camera_height": camera_height,
        "h_fov_deg": h_fov_deg,
        "v_fov_deg": v_fov_deg,
        "grid_step": step,
        "use_3d_fov": use_3d,
    }
    _write_visibility(
        scene_dir / "visibility.json",
        all_states, W_sums, overlap_matrix, vis_config,
    )

    elapsed = time.time() - t0
    print(
        f"  {scene_dir.name}: {len(pairs)} pairs, "
        f"D distribution: D1={d_stats['count_d1']}, D2={d_stats['count_d2']}, "
        f"D3={d_stats['count_d3']} "
        f"({elapsed:.1f}s) → {out_path.name}"
    )

    return len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-compute difficulty scores for camera relocalization.",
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
        "--dataset-type", type=str, default="interioragent",
        choices=["interioragent", "internscenes-gen", "scenesmith"],
    )
    parser.add_argument("--camera-height", type=float, default=1.6)
    parser.add_argument("--h-fov", type=float, default=90.0)
    parser.add_argument("--v-fov", type=float, default=90.0)
    parser.add_argument("--move-step", type=float, default=0.5)
    parser.add_argument("--min-fov-score", type=float, default=150.0,
                        help="Minimum omni-FOV score for valid goals (calibrated for "
                             "the exp(-d/20) weight formula; drops ~10%% dead-corner positions).")
    args = parser.parse_args()

    if args.scene_dir is None and args.dataset_dir is None:
        parser.error("Provide --scene-dir or --dataset-dir.")

    if args.scene_dir:
        precompute_difficulty(
            args.scene_dir.resolve(),
            camera_height=args.camera_height,
            h_fov_deg=args.h_fov,
            v_fov_deg=args.v_fov,
            move_step=args.move_step,
            min_fov_score=args.min_fov_score,
        )
    else:
        # Find scene dirs (reuse walkable_grid's logic)
        dataset_dir = args.dataset_dir.resolve()
        scene_dirs = find_scene_dirs(dataset_dir, args.dataset_type)
        if not scene_dirs:
            print(f"No scenes found under {dataset_dir}")
            return
        total_pairs = 0
        for sd in scene_dirs:
            n = precompute_difficulty(
                sd,
                camera_height=args.camera_height,
                h_fov_deg=args.h_fov,
                v_fov_deg=args.v_fov,
                move_step=args.move_step,
                min_fov_score=args.min_fov_score,
            )
            if n > 0:
                total_pairs += n
        print(f"\nDone. {len(scene_dirs)} scene(s), {total_pairs} total pairs.")


if __name__ == "__main__":
    main()
