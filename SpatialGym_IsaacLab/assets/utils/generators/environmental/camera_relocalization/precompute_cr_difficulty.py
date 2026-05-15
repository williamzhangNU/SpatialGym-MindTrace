"""Phase-2 (CR-specific) preprocess: D-score + tier per (init, goal) pair.

Consumes shared phase-1 outputs (``visibility.json`` + ``fov_cells.json``)
from the scene directory and writes ``<scene>/camera_relocalization/pairs.json``
(renamed from the previous ``<scene>/difficulty_scores.json``; ``len``→``L_opt``,
``d``→``d_score``).

CR-specific filters applied here:

- ``min_fov_score``: drop positions whose omnidirectional FOV weight is too low
  (dead-corner positions).
- ``best_yaw_for_pos``: each kept position contributes ``yaw=argmax_y FOV_score(y)``;
  the agent always starts/ends facing the most-informative direction.
- Joint ``(d_score, L_opt)`` tier filter from ``DIFFICULTY_CONSTRAINTS``.

D-score formula:
    ``d_score = L_opt × (1 − weighted_coverage_auc) × (1 − weighted_relevance_auc)``

where coverage is cumulative-max path visibility ∩ goal visibility, relevance is
per-state visibility ∩ goal visibility, both AUC-aggregated with exponential
weighting along the BFS path.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from walkable_grid import find_scene_dirs, load_walkable_cells  # noqa: E402


# Forward direction per yaw_idx (East=0, North=1, West=2, South=3).
_FORWARD_DX = [1, 0, -1, 0]
_FORWARD_DY = [0, 1, 0, -1]
_DIR_MAP = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}

# Joint (d_score, L_opt) tier filter — kept in sync with
# ``camera_relocalization/constants.py::DIFFICULTY_CONSTRAINTS``.
_CONSTRAINTS: dict[int, dict[str, tuple]] = {
    1: {"d_range": (0.0, 1.5),  "len_range": (1, 6)},
    2: {"d_range": (1.5, 2.5),  "len_range": (7, 11)},
    3: {"d_range": (2.5, 5.0),  "len_range": (12, 20)},
}
_MAX_PATH_LEN = max(c["len_range"][1] for c in _CONSTRAINTS.values())


def _assign_tier(d_score: float, path_len: int) -> int | None:
    for tier, cons in _CONSTRAINTS.items():
        d_lo, d_hi = cons["d_range"]
        l_lo, l_hi = cons["len_range"]
        if d_lo <= d_score < d_hi and l_lo <= path_len <= l_hi:
            return tier
    return None


# -- Load shared phase-1 outputs -----------------------------------------------

def _load_visibility(path: Path) -> tuple[list[tuple[int, int, int]], np.ndarray, np.ndarray]:
    """Read ``visibility.json``; returns states + W_sums + dense overlap matrix."""
    with open(path) as f:
        data = json.load(f)
    states = [(int(s[0]), int(s[1]), int(s[2])) for s in data["states"]]
    n = len(states)
    W_sums = np.asarray(data["W_sums"], dtype=np.float32)
    overlap = np.zeros((n, n), dtype=np.float32)
    for key, v in data["overlap"].items():
        i_str, j_str = key.split(",")
        i, j = int(i_str), int(j_str)
        overlap[i, j] = float(v)
        overlap[j, i] = float(v)
    np.fill_diagonal(overlap, W_sums)
    return states, W_sums, overlap


def _load_pair_candidates(
    path: Path, states: list[tuple[int, int, int]],
) -> dict[tuple[int, int], float]:
    """Read ``pair_candidates.json`` → ``{(init_idx, goal_idx): state_iou}``.

    Used to copy the precomputed raw S/G FOV-IoU into CR's per-pair ``fov_iou``
    field without recomputing it from ``visibility.json`` aggregates.
    """
    with open(path) as f:
        data = json.load(f)
    pc_states = [(int(s[0]), int(s[1]), int(s[2])) for s in data["states"]]
    if pc_states != states:
        raise RuntimeError("pair_candidates.json state order does not match visibility.json")
    return {(int(p["init_idx"]), int(p["goal_idx"])): float(p["state_iou"])
            for p in data["pairs"]}


def _load_w_matrix(
    path: Path, states: list[tuple[int, int, int]],
) -> np.ndarray:
    """Read ``fov_cells.json`` and reconstruct ``(N_states, N_cells)`` W matrix."""
    with open(path) as f:
        data = json.load(f)
    fov_states = [(int(s[0]), int(s[1]), int(s[2])) for s in data["states"]]
    if fov_states != states:
        raise RuntimeError("fov_cells.json state order does not match visibility.json")

    all_cells: set[tuple[int, int]] = set()
    for entries in data["cells_per_state"]:
        for e in entries:
            all_cells.add((int(e[0]), int(e[1])))
    cells_list = sorted(all_cells)
    cell_to_idx = {c: i for i, c in enumerate(cells_list)}

    W = np.zeros((len(states), len(cells_list)), dtype=np.float32)
    for si, entries in enumerate(data["cells_per_state"]):
        for e in entries:
            W[si, cell_to_idx[(int(e[0]), int(e[1]))]] = float(e[2])
    return W


# -- BFS + D-score -------------------------------------------------------------

def _reverse_bfs(
    goal: tuple[int, int, int],
    adjacency: dict[tuple[int, int], list[int]],
    max_depth: int,
) -> tuple[dict, dict]:
    """Reverse BFS from ``goal`` — returns ``(dist_map, parent_map)``."""
    dist: dict[tuple[int, int, int], int] = {goal: 0}
    parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    queue: deque[tuple[int, int, int]] = deque([goal])
    while queue:
        ix, iy, yaw = queue.popleft()
        cur_dist = dist[(ix, iy, yaw)]
        if cur_dist >= max_depth:
            continue
        rev: list[tuple[int, int, int]] = []
        a_dx, a_dy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
        px, py = ix - 2 * a_dx, iy - 2 * a_dy
        mid_px, mid_py = ix - a_dx, iy - a_dy
        d_idx = _DIR_MAP.get((a_dx, a_dy))
        adj1 = adjacency.get((px, py))
        adj2 = adjacency.get((mid_px, mid_py))
        if (d_idx is not None
                and adj1 is not None and adj1[d_idx]
                and adj2 is not None and adj2[d_idx]):
            rev.append((px, py, yaw))
        # Neighbour order matters: it determines parent_map when multiple
        # shortest paths exist. Match the legacy ordering — (yaw-1, yaw+1,
        # yaw+2) — so D-scores stay bit-identical to the prior preprocess.
        rev.append((ix, iy, (yaw - 1) % 4))
        rev.append((ix, iy, (yaw + 1) % 4))
        rev.append((ix, iy, (yaw + 2) % 4))
        for state in rev:
            if state not in dist:
                dist[state] = cur_dist + 1
                parent[state] = (ix, iy, yaw)
                queue.append(state)
    return dist, parent


def _reconstruct_path(
    init_state: tuple[int, int, int],
    parent_map: dict[tuple[int, int, int], tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    path = [init_state]
    cur = init_state
    while cur in parent_map:
        cur = parent_map[cur]
        path.append(cur)
    return path


def _d_score(
    path_indices: list[int],
    goal_idx: int,
    W_matrix: np.ndarray,
    W_sums: np.ndarray,
    rel_lookup: np.ndarray,
) -> tuple[float, int]:
    """``d_score = L × (1 − wcov) × (1 − wrel)`` with exponential-decay weights."""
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


# -- pairs.json writer ---------------------------------------------------------

def _write_pairs(out_path: Path, output: dict) -> None:
    """Write ``camera_relocalization/pairs.json`` with compact per-line pairs.

    ``config`` / ``stats`` use ``indent=2`` for human inspection; ``pairs`` are
    one-per-line so ``grep`` / ``jq`` / diffs work element-wise.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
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


# -- Main ---------------------------------------------------------------------

def precompute_cr_difficulty(
    scene_dir: Path,
    min_fov_score: float = 150.0,
) -> int:
    """Run CR phase-2 for one scene. Returns number of pairs, or ``-1`` on skip."""
    walkable_json = scene_dir / "walkable_cells.json"
    vis_json = scene_dir / "visibility.json"
    fov_json = scene_dir / "fov_cells.json"
    pc_json = scene_dir / "pair_candidates.json"
    if not all(p.exists() for p in (walkable_json, vis_json, fov_json, pc_json)):
        print(f"  [SKIP] Missing phase-1 outputs in {scene_dir}")
        return -1

    t0 = time.time()
    (_step, _cells_list, _walkable, _room_ids, adjacency,
     _components, _height_map, _room_cells) = load_walkable_cells(walkable_json)
    states, W_sums, overlap = _load_visibility(vis_json)
    state_to_idx = {s: i for i, s in enumerate(states)}
    W_matrix = _load_w_matrix(fov_json, states)
    state_iou_lookup = _load_pair_candidates(pc_json, states)

    # Per-position omnidirectional FOV + best yaw.
    open_positions = sorted({(ix, iy) for ix, iy, _y in states})
    fov_scores = {s: float(W_sums[i]) for i, s in enumerate(states)}
    omni_vis: dict[tuple[int, int], float] = {
        pos: sum(fov_scores.get((pos[0], pos[1], y), 0.0) for y in range(4))
        for pos in open_positions
    }
    best_yaw_for_pos: dict[tuple[int, int], int] = {
        pos: max(range(4), key=lambda y, p=pos: fov_scores.get((p[0], p[1], y), 0.0))
        for pos in open_positions
    }

    valid_goal_positions = {
        pos for pos, v in omni_vis.items() if v >= min_fov_score
    }
    valid_goals = [(p[0], p[1], best_yaw_for_pos[p]) for p in valid_goal_positions]
    print(
        f"  {len(valid_goals)} valid goals "
        f"({len(valid_goal_positions)}/{len(open_positions)} pos, "
        f"omni_vis ≥ {min_fov_score})"
    )
    if not valid_goals:
        print(f"  [SKIP] No valid goals in {scene_dir}")
        return -1

    # Per-goal: BFS, then for each reachable best-yaw init compute d_score + tier.
    safe_sums = np.where(W_sums > 1e-6, W_sums, 1.0)
    pairs: list[dict] = []
    pre_d_values: list[float] = []
    pre_len_values: list[int] = []
    for n_done, goal in enumerate(valid_goals, 1):
        gi = state_to_idx[goal]
        dist_map, parent_map = _reverse_bfs(goal, adjacency, _MAX_PATH_LEN)
        rel_lookup = overlap[gi] / safe_sums

        for init, _d in dist_map.items():
            if init == goal:
                continue
            ii = state_to_idx.get(init)
            if ii is None:
                continue
            iix, iiy, iyaw = init
            if iyaw != best_yaw_for_pos.get((iix, iiy)):
                continue
            path = _reconstruct_path(init, parent_map)
            if len(path) < 2:
                continue
            path_idx = [state_to_idx[s] for s in path]
            d_score, path_len = _d_score(path_idx, gi, W_matrix, W_sums, rel_lookup)
            pre_d_values.append(d_score)
            pre_len_values.append(path_len)
            tier = _assign_tier(d_score, path_len)
            if tier is None:
                continue
            pairs.append({
                "init": list(init),
                "goal": list(goal),
                "L_opt": path_len,
                "d_score": round(d_score, 3),
                "fov_iou": round(state_iou_lookup.get((ii, gi), 0.0), 4),
                "tier": tier,
            })
        if n_done % 100 == 0:
            print(f"    {n_done}/{len(valid_goals)} goals done, {len(pairs)} pairs so far...")

    # Stats — kept compatible with manifest builder (count_d1 / count_d2 / count_d3).
    counts = {f"count_d{t}": sum(1 for p in pairs if p["tier"] == t) for t in (1, 2, 3)}
    d_values = sorted(p["d_score"] for p in pairs) if pairs else [0.0]
    d_stats = {
        "min": round(d_values[0], 3),
        "p50": round(d_values[len(d_values) // 2], 3),
        "max": round(d_values[-1], 3),
        **counts,
    }
    d_edges = np.arange(0.0, 30.5, 0.5)
    len_edges = np.arange(0.5, 31.5, 1.0)
    d_hist = (
        np.histogram(pre_d_values, bins=d_edges)[0] if pre_d_values
        else np.zeros(60, dtype=int)
    )
    len_hist = (
        np.histogram(pre_len_values, bins=len_edges)[0] if pre_len_values
        else np.zeros(30, dtype=int)
    )
    pre_filter_stats = {
        "n_total": len(pre_d_values),
        "n_kept": len(pairs),
        "d_bin_edges": [round(float(x), 2) for x in d_edges],
        "d_bin_counts": [int(c) for c in d_hist],
        "len_bin_edges": [int(x) for x in len_edges],
        "len_bin_counts": [int(c) for c in len_hist],
    }

    output = {
        "config": {
            "min_fov_score": min_fov_score,
            "max_path_len": _MAX_PATH_LEN,
        },
        "stats": {
            "n_goals": len(valid_goals),
            "n_goal_positions": len(valid_goal_positions),
            "n_pairs": len(pairs),
            "pre_filter": pre_filter_stats,
            "d_scores": d_stats,
        },
        "pairs": pairs,
    }

    out_path = scene_dir / "camera_relocalization" / "pairs.json"
    _write_pairs(out_path, output)
    print(
        f"  {scene_dir.name}: {len(pairs)} pairs "
        f"(d1={counts['count_d1']}, d2={counts['count_d2']}, d3={counts['count_d3']}) "
        f"({time.time() - t0:.1f}s) → {out_path.relative_to(scene_dir.parent)}"
    )
    return len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CR phase-2: D-score + tier per (init, goal) pair.",
    )
    parser.add_argument("--scene-dir", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--dataset-type", type=str, default="interioragent",
                        choices=["interioragent", "internscenes-gen", "scenesmith"])
    parser.add_argument("--min-fov-score", type=float, default=150.0,
                        help="Minimum omni-FOV score for valid goals.")
    args = parser.parse_args()

    if args.scene_dir is None and args.dataset_dir is None:
        parser.error("Provide --scene-dir or --dataset-dir.")

    if args.scene_dir:
        precompute_cr_difficulty(args.scene_dir.resolve(), args.min_fov_score)
    else:
        scene_dirs = find_scene_dirs(args.dataset_dir.resolve(), args.dataset_type)
        if not scene_dirs:
            print(f"No scenes found under {args.dataset_dir}")
            return
        total = 0
        for sd in scene_dirs:
            n = precompute_cr_difficulty(sd, args.min_fov_score)
            if n > 0:
                total += n
        print(f"\nDone. {len(scene_dirs)} scene(s), {total} total pairs.")


if __name__ == "__main__":
    main()
