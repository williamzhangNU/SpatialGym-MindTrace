"""2-way demo generation comparison: barrier_175 vs waypoint_175.

For each (S, G) pair sampled from 6 viz scenes, runs both methods with
identical constraints (L_opt ∈ [6,12], L_demo ∈ [1.5L, 1.75L], grid-IoU ≤ 0.7,
FOV-IoU ≥ 0.7, S/G chebyshev > 1 exclusion) and overlays the resulting demo path
on walkable_grid. Both ACCEPT and REJECT cases render the same overlay
(REJECT shows corridor + S + G + barriers placed before reject, no demo path).

Methods:
  - barrier_175: iterative-cut barrier (current v1.2)
  - waypoint_175: single-waypoint detour through state w with w not in corridor
                  and not in S/G's 3×3 ring; demo = BFS(S→w) ++ BFS(w→G)

Output:
  /home/user/jingwen/Data/novel_path_demo_compare/index.html
  /home/user/jingwen/Data/novel_path_demo_compare/{scene}/{pair_id}_{method}.png
"""

from __future__ import annotations

import heapq
import json
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import visualize_demo_paths as vdp
from visualize_demo_paths import (
    DATASETS, DX, DY, IOU_THETA, FOV_IOU_LO, MAX_BARRIERS, MAX_TRIES_PER_ROUND,
    MAX_PATH_TRIES, L_OPT_RANGE,
    block_3x3, compute_corridor, forward_state_bfs, grid_iou, load_fov_cache,
    load_scene, path_cells_full, path_cells_ordered, path_fov_cells,
    reconstruct_path, reverse_state_bfs, render_overlay, _seed_for, _too_close,
    select_candidate_pairs, GenResult, SceneData,
)

OUTPUT_DIR = Path("/home/user/jingwen/Data/novel_path_demo_compare")
SAMPLES_PER_SCENE = 20   # target double-ACCEPT rows per scene (search more candidates if needed)
CANDIDATE_POOL_MULT = 25  # bumped because max-run filter makes acceptances rarer
MAX_CONSECUTIVE_FORWARDS = 3  # demo can't have more than this many consecutive move_forward sub-steps
MIN_TURNS = 4  # demo must include at least this many turn sub-steps (yaw change w/ same position)


def max_consecutive_forwards(state_path: list) -> int:
    """Longest run of consecutive forward sub-steps in state_path.

    A forward sub-step: yaw unchanged AND position changed (by ±2 cells).
    A turn sub-step: position unchanged AND yaw changed → resets the run.
    """
    max_run = 0
    cur_run = 0
    for i in range(1, len(state_path)):
        prev, cur = state_path[i - 1], state_path[i]
        if cur[2] == prev[2] and (cur[0] != prev[0] or cur[1] != prev[1]):
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return max_run


def count_turns(state_path: list) -> int:
    """Count turn sub-steps (yaw change at same position) in state_path."""
    n = 0
    for i in range(1, len(state_path)):
        prev, cur = state_path[i - 1], state_path[i]
        if cur[2] != prev[2] and cur[0] == prev[0] and cur[1] == prev[1]:
            n += 1
    return n

# ============== Waypoint algorithm ==============

def reverse_state_bfs_with_parent(target, walkable, adjacency):
    """Like reverse_state_bfs but also returns parent[s] = successor of s along
    the forward shortest path toward `target`. Walking from any state via parent
    gives a shortest path to `target` without needing per-state BFS.
    """
    dist = {target: 0}
    parent: dict = {}
    queue = deque([target])
    while queue:
        s = queue.popleft()
        x, y, yaw = s
        d = dist[s]
        # Turn predecessors
        for prev_yaw in ((yaw - 1) % 4, (yaw + 1) % 4, (yaw + 2) % 4):
            ps = (x, y, prev_yaw)
            if ps not in dist:
                dist[ps] = d + 1
                parent[ps] = s
                queue.append(ps)
        # Forward predecessor: prev = (x - 2dx, y - 2dy, yaw) where forward leads to s
        px = x - 2 * DX[yaw]; py = y - 2 * DY[yaw]
        if (px, py) not in walkable:
            continue
        cur_adj = adjacency.get((px, py))
        if cur_adj is None or not cur_adj[yaw]:
            continue
        mid_adj = adjacency.get((px + DX[yaw], py + DY[yaw]))
        if mid_adj is None or not mid_adj[yaw]:
            continue
        ps = (px, py, yaw)
        if ps not in dist:
            dist[ps] = d + 1
            parent[ps] = s
            queue.append(ps)
    return dist, parent


def walk_path_via_parent(start, parent_to_target, target):
    """Walk start → ... → target by following parent_to_target chain."""
    path = [start]
    cur = start
    while cur != target:
        nxt = parent_to_target.get(cur)
        if nxt is None:
            return []  # disconnected (shouldn't happen for valid candidates)
        path.append(nxt)
        cur = nxt
    return path


def generate_demo_waypoint(
    S, G, walkable, adjacency, scene: SceneData, scene_id: str,
    fov_cache: dict, len_hi: float = 2.0, len_lo: float = 1.5,
) -> GenResult:
    """Pick a waypoint w_state (off-corridor) and route S → w → G via two BFS.

    Accept iff:
      - L_demo = dist(S, w) + dist(w, G) ∈ [len_lo·L_opt, len_hi·L_opt]
      - waypoint position ∉ original corridor cells (force detour)
      - grid-IoU(demo_cells, corridor) ≤ IOU_THETA
      - FOV-IoU(demo_FOV, corridor_FOV) ≥ FOV_IOU_LO
      - S → w and w → G paths self-avoid (combined demo path has no duplicate cells)
    """
    dist_S, parent_S = forward_state_bfs(S, walkable, adjacency)
    if G not in dist_S:
        return GenResult(code="DISCONNECTED_INIT")
    L_opt = dist_S[G]
    if not (L_OPT_RANGE[0] <= L_opt <= L_OPT_RANGE[1]):
        return GenResult(code="OUT_OF_RANGE", L_opt=L_opt)

    corridor_cells_orig, corridor_states_orig = compute_corridor(
        S, G, walkable, adjacency, L_opt)

    # Reverse BFS WITH parent — lets us reconstruct any state → G path by walking
    # the parent chain (avoids re-running BFS for each waypoint candidate).
    dist_G, parent_to_G = reverse_state_bfs_with_parent(G, walkable, adjacency)

    # Candidate waypoints (state-level): position not in corridor + length within range
    rng = random.Random(_seed_for(scene_id, S, G) ^ 0xCAFE)  # different seed namespace from barrier

    candidates: list[tuple[tuple[int, int, int], int]] = []
    for w_state, ds in dist_S.items():
        if w_state not in dist_G:
            continue
        pos = (w_state[0], w_state[1])
        # Exclude waypoint on original corridor (else demo == optimal-ish)
        if pos in corridor_cells_orig:
            continue
        # Exclude S/G's 3×3 chebyshev ring (parity with barrier's S/G exclusion)
        if _too_close(pos, S) or _too_close(pos, G):
            continue
        total = ds + dist_G[w_state]
        if len_lo * L_opt <= total <= len_hi * L_opt:
            candidates.append((w_state, total))

    if not candidates:
        return GenResult(code="NO_WAYPOINT", L_opt=L_opt,
                         corridor_cells=corridor_cells_orig,
                         corridor_states=corridor_states_orig)

    rng.shuffle(candidates)

    corridor_fov_cells = None
    saw_grid_pass = False
    last_fail = None

    def has_cell_revisit(state_path):
        """True iff the walked cell sequence revisits any cell.

        Consecutive same-position states (turn actions at same cell) do NOT count
        as revisits; only when the path *leaves* and *returns* to a cell.
        """
        seen = set()
        prev_pos = None
        for s in state_path:
            pos = (s[0], s[1])
            if pos != prev_pos:
                if pos in seen:
                    return True
                seen.add(pos)
                prev_pos = pos
        return False

    for w_state, total in candidates[:80]:  # try up to 80 waypoints
        # Reconstruct demo path: S → w_state via parent_S; w_state → G via parent_to_G chain
        path1 = reconstruct_path(w_state, parent_S)
        path2 = walk_path_via_parent(w_state, parent_to_G, G)
        if not path2:  # disconnected (defensive)
            continue
        demo_path = path1 + path2[1:]  # skip duplicate at w_state

        # Self-avoidance at cell level (turns at same cell are OK; real revisits are not)
        if has_cell_revisit(demo_path):
            continue

        # Max-run check (skip waypoints producing long straight stretches)
        if max_consecutive_forwards(demo_path) > MAX_CONSECUTIVE_FORWARDS:
            continue

        # Min-turns check (require enough yaw changes for non-trivial path)
        if count_turns(demo_path) < MIN_TURNS:
            continue

        demo_cells = path_cells_full(demo_path)
        gi = grid_iou(demo_cells, corridor_cells_orig)
        if gi > IOU_THETA:
            continue

        saw_grid_pass = True
        if corridor_fov_cells is None:
            corridor_fov_cells = path_fov_cells(
                list(corridor_states_orig), scene, fov_cache)
        demo_fov = path_fov_cells(demo_path, scene, fov_cache)
        fi = grid_iou(demo_fov, corridor_fov_cells)
        if fi < FOV_IOU_LO:
            last_fail = (demo_path, demo_cells, gi, fi, w_state)
            continue

        # Accept
        L_demo_actual = len(demo_path) - 1   # state-step count
        return GenResult(
            code="ACCEPT", L_opt=L_opt, L_demo=L_demo_actual,
            iou=gi, fov_iou=fi,
            barriers=[],
            demo_path=demo_path,
            corridor_cells=corridor_cells_orig,
            cumulative_corridor=set(corridor_cells_orig),
            corridor_states=corridor_states_orig,
            demo_cells=demo_cells,
            demo_cells_ordered=path_cells_ordered(demo_path),
            waypoints=[w_state],
        )

    if saw_grid_pass:
        dp, dc, gi, fi, w = last_fail
        return GenResult(code="FOV_LOW", L_opt=L_opt,
                         L_demo=len(dp) - 1, iou=gi, fov_iou=fi,
                         demo_path=dp, demo_cells=dc,
                         corridor_cells=corridor_cells_orig)
    return GenResult(code="ALL_TRIES_FAILED", L_opt=L_opt,
                     corridor_cells=corridor_cells_orig)


# ============== Wrapper for barrier with adjustable LEN_HI + max-run filter ==============

def generate_barrier_with_len_hi(S, G, walkable, adjacency, scene, scene_id, fov_cache, len_hi):
    """Run barrier algo unchanged — external barriers already force detours, so we keep
    only the original v1.2 constraints (grid-IoU ≤ 0.7, FOV-IoU ≥ 0.7, L_demo ∈ [1.5L, len_hi·L]).
    No max-run / min-turns post-hoc reject.
    """
    saved = vdp.LEN_HI
    vdp.LEN_HI = len_hi
    try:
        return vdp.generate_demo(S, G, walkable, adjacency, scene, scene_id, fov_cache)
    finally:
        vdp.LEN_HI = saved


# ============== Cost-shaping Dijkstra ==============

def state_dijkstra(S, G, walkable, adjacency, penalty_cells: set, penalty: float):
    """Dijkstra on the (x, y, yaw) state graph.

    Edge cost (per sub-step):
      turn (yaw ±1 at same position): 1
      forward (yaw unchanged, position +2*(dx,dy)): 1 if NEW cell ∉ penalty_cells else `penalty`
    Returns (path, length_substeps) or (None, 0) if disconnected.
    """
    dist = {S: 0.0}
    parent: dict = {}
    heap: list = [(0.0, S)]
    while heap:
        d, s = heapq.heappop(heap)
        if d > dist[s]:
            continue
        if s == G:
            # Reconstruct path
            path = [G]
            cur = G
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            path.reverse()
            return path, len(path) - 1
        x, y, yaw = s
        # Turn neighbors (±1, ±2 wrapped — keep symmetric ±1 like BFS)
        for new_yaw in ((yaw + 1) % 4, (yaw - 1) % 4):
            ns = (x, y, new_yaw)
            nd = d + 1.0
            if nd < dist.get(ns, float("inf")):
                dist[ns] = nd
                parent[ns] = s
                heapq.heappush(heap, (nd, ns))
        # Forward
        nx = x + 2 * DX[yaw]; ny = y + 2 * DY[yaw]
        if (nx, ny) not in walkable:
            continue
        adj_cur = adjacency.get((x, y))
        if adj_cur is None or not adj_cur[yaw]:
            continue
        adj_mid = adjacency.get((x + DX[yaw], y + DY[yaw]))
        if adj_mid is None or not adj_mid[yaw]:
            continue
        step_cost = penalty if (nx, ny) in penalty_cells else 1.0
        ns = (nx, ny, yaw)
        nd = d + step_cost
        if nd < dist.get(ns, float("inf")):
            dist[ns] = nd
            parent[ns] = s
            heapq.heappush(heap, (nd, ns))
    return None, 0


# Penalty sweep — start low, ramp up. Low penalty ≈ optimal corridor (too short);
# very high penalty pushes path far around (may overshoot). Sweep range chosen
# to cover the "sweet spot" where L_demo ∈ [1.5L, 1.75L].
COSTSHAPE_PENALTIES = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0]


def generate_demo_costshape(
    S, G, walkable, adjacency, scene: SceneData, scene_id: str,
    fov_cache: dict, len_hi: float = 1.75, len_lo: float = 1.5,
) -> GenResult:
    """Cost-shaping Dijkstra: penalize stepping into corridor cells.

    For each penalty K in COSTSHAPE_PENALTIES:
      - run Dijkstra on weighted state graph
      - if path length (sub-step count) ∈ [len_lo·L_opt, len_hi·L_opt] →
        check grid-IoU + FOV-IoU, ACCEPT if both pass.
    Constraints aligned with barrier: grid-IoU ≤ 0.7, FOV-IoU ≥ 0.7. No
    max-run / min-turns (let Dijkstra produce its natural smooth detour).
    """
    dist_S, _ = forward_state_bfs(S, walkable, adjacency)
    if G not in dist_S:
        return GenResult(code="DISCONNECTED_INIT")
    L_opt = dist_S[G]
    if not (L_OPT_RANGE[0] <= L_opt <= L_OPT_RANGE[1]):
        return GenResult(code="OUT_OF_RANGE", L_opt=L_opt)

    corridor_cells_orig, corridor_states_orig = compute_corridor(
        S, G, walkable, adjacency, L_opt)

    corridor_fov_cells = None
    saw_grid_pass = False
    last_fail = None  # (demo_path, demo_cells, gi, fi)
    overshot = False

    for K in COSTSHAPE_PENALTIES:
        demo_path, L = state_dijkstra(
            S, G, walkable, adjacency, corridor_cells_orig, K)
        if demo_path is None:
            return GenResult(code="DISCONNECTED", L_opt=L_opt,
                             corridor_cells=corridor_cells_orig)
        if L < len_lo * L_opt:
            continue   # too short — need higher penalty to push it farther
        if L > len_hi * L_opt:
            overshot = True
            break       # higher penalty will only make L grow

        # Length is in range — check IoUs
        demo_cells = path_cells_full(demo_path)
        gi = grid_iou(demo_cells, corridor_cells_orig)
        if gi > IOU_THETA:
            continue   # somehow IoU still high — try higher penalty
        saw_grid_pass = True
        if corridor_fov_cells is None:
            corridor_fov_cells = path_fov_cells(
                list(corridor_states_orig), scene, fov_cache)
        demo_fov = path_fov_cells(demo_path, scene, fov_cache)
        fi = grid_iou(demo_fov, corridor_fov_cells)
        if fi < FOV_IOU_LO:
            last_fail = (demo_path, demo_cells, gi, fi)
            continue
        return GenResult(
            code="ACCEPT", L_opt=L_opt, L_demo=L,
            iou=gi, fov_iou=fi, barriers=[],
            demo_path=demo_path,
            corridor_cells=corridor_cells_orig,
            cumulative_corridor=set(corridor_cells_orig),
            corridor_states=corridor_states_orig,
            demo_cells=demo_cells,
            demo_cells_ordered=path_cells_ordered(demo_path),
        )

    if saw_grid_pass and last_fail is not None:
        dp, dc, gi, fi = last_fail
        return GenResult(code="FOV_LOW", L_opt=L_opt, L_demo=len(dp) - 1,
                         iou=gi, fov_iou=fi, demo_path=dp, demo_cells=dc,
                         corridor_cells=corridor_cells_orig)
    if overshot:
        return GenResult(code="OVERSHOT", L_opt=L_opt,
                         corridor_cells=corridor_cells_orig)
    return GenResult(code="ALL_TRIES_FAILED", L_opt=L_opt,
                     corridor_cells=corridor_cells_orig)


# ============== 2-Waypoint ==============

N_W1_CANDIDATES = 15   # forward-BFS calls per pair — small to keep cost down
N_W2_CANDIDATES = 80


def generate_demo_2waypoint(
    S, G, walkable, adjacency, scene: SceneData, scene_id: str,
    fov_cache: dict, len_hi: float = 1.75, len_lo: float = 1.5,
) -> GenResult:
    """Pick 2 off-corridor waypoints (w1, w2). demo = BFS(S→w1) ++ BFS(w1→w2) ++ BFS(w2→G).

    For up to N_W1_CANDIDATES values of w1 we run a forward BFS from w1; then
    enumerate w2 (using the cached reverse-BFS from G for the final leg).
    Same shape constraints as 1-waypoint: cell-level self-avoid, max-run ≤ 4,
    min-turns ≥ 4.
    """
    dist_S, parent_S = forward_state_bfs(S, walkable, adjacency)
    if G not in dist_S:
        return GenResult(code="DISCONNECTED_INIT")
    L_opt = dist_S[G]
    if not (L_OPT_RANGE[0] <= L_opt <= L_OPT_RANGE[1]):
        return GenResult(code="OUT_OF_RANGE", L_opt=L_opt)

    corridor_cells_orig, corridor_states_orig = compute_corridor(
        S, G, walkable, adjacency, L_opt)
    dist_G, parent_to_G = reverse_state_bfs_with_parent(G, walkable, adjacency)

    # Single candidate pool reused for both w1 and w2 — state-level, off-corridor, off S/G ring
    base_candidates = []
    for s, ds in dist_S.items():
        if s not in dist_G:
            continue
        pos = (s[0], s[1])
        if pos in corridor_cells_orig:
            continue
        if _too_close(pos, S) or _too_close(pos, G):
            continue
        base_candidates.append(s)

    if len(base_candidates) < 2:
        return GenResult(code="NO_WAYPOINT", L_opt=L_opt,
                         corridor_cells=corridor_cells_orig,
                         corridor_states=corridor_states_orig)

    rng = random.Random(_seed_for(scene_id, S, G) ^ 0xBEEF)
    rng.shuffle(base_candidates)

    corridor_fov_cells = None
    saw_grid_pass = False
    last_fail = None

    def has_cell_revisit(state_path):
        seen, prev_pos = set(), None
        for s in state_path:
            pos = (s[0], s[1])
            if pos != prev_pos:
                if pos in seen:
                    return True
                seen.add(pos)
                prev_pos = pos
        return False

    for w1 in base_candidates[:N_W1_CANDIDATES]:
        d_S_w1 = dist_S[w1]
        if d_S_w1 + 2 > len_hi * L_opt:
            continue  # need room for w1→w2→G; skip w1 too far already
        dist_w1, parent_w1 = forward_state_bfs(w1, walkable, adjacency)

        for w2 in base_candidates[:N_W2_CANDIDATES]:
            if w2 == w1:
                continue
            if w2 not in dist_w1:
                continue
            # Disallow w2 == w1's cell (degenerate)
            if (w2[0], w2[1]) == (w1[0], w1[1]):
                continue
            d_w1_w2 = dist_w1[w2]
            d_w2_G = dist_G[w2]
            L = d_S_w1 + d_w1_w2 + d_w2_G
            if not (len_lo * L_opt <= L <= len_hi * L_opt):
                continue

            path1 = reconstruct_path(w1, parent_S)
            path2 = reconstruct_path(w2, parent_w1)
            path3 = walk_path_via_parent(w2, parent_to_G, G)
            if not path3:
                continue
            demo_path = path1 + path2[1:] + path3[1:]

            if has_cell_revisit(demo_path):
                continue
            if max_consecutive_forwards(demo_path) > MAX_CONSECUTIVE_FORWARDS:
                continue
            if count_turns(demo_path) < MIN_TURNS:
                continue

            demo_cells = path_cells_full(demo_path)
            gi = grid_iou(demo_cells, corridor_cells_orig)
            if gi > IOU_THETA:
                continue

            saw_grid_pass = True
            if corridor_fov_cells is None:
                corridor_fov_cells = path_fov_cells(
                    list(corridor_states_orig), scene, fov_cache)
            demo_fov = path_fov_cells(demo_path, scene, fov_cache)
            fi = grid_iou(demo_fov, corridor_fov_cells)
            if fi < FOV_IOU_LO:
                last_fail = (demo_path, demo_cells, gi, fi)
                continue

            L_demo_actual = len(demo_path) - 1
            return GenResult(
                code="ACCEPT", L_opt=L_opt, L_demo=L_demo_actual,
                iou=gi, fov_iou=fi, barriers=[],
                demo_path=demo_path,
                corridor_cells=corridor_cells_orig,
                cumulative_corridor=set(corridor_cells_orig),
                corridor_states=corridor_states_orig,
                demo_cells=demo_cells,
                demo_cells_ordered=path_cells_ordered(demo_path),
                waypoints=[w1, w2],
            )

    if saw_grid_pass and last_fail is not None:
        dp, dc, gi, fi = last_fail
        return GenResult(code="FOV_LOW", L_opt=L_opt, L_demo=len(dp) - 1,
                         iou=gi, fov_iou=fi, demo_path=dp, demo_cells=dc,
                         corridor_cells=corridor_cells_orig)
    return GenResult(code="ALL_TRIES_FAILED", L_opt=L_opt,
                     corridor_cells=corridor_cells_orig)


# ============== Main: run + render + html ==============

CODE_COLORS = {
    "ACCEPT": "#2ecc71",
    "OUT_OF_RANGE": "#95a5a6",
    "DISCONNECTED_INIT": "#bdc3c7",
    "DISCONNECTED": "#e74c3c",
    "OVERSHOT": "#e67e22",
    "NO_CANDIDATE": "#f39c12",
    "NO_WAYPOINT": "#f39c12",
    "ALL_TRIES_FAILED": "#d35400",
    "FOV_LOW": "#9b59b6",
    "MAX_BARRIERS_EXHAUSTED": "#34495e",
    "LONG_STRAIGHT": "#16a085",
    "TOO_FEW_TURNS": "#1abc9c",
}

METHODS = [
    ("barrier_175", "Barrier (current v1.2)",
     lambda S, G, scene, sid, cache: generate_barrier_with_len_hi(S, G, scene.walkable, scene.adjacency, scene, sid, cache, 1.75)),
    ("waypoint_175", "Waypoint (k=1)",
     lambda S, G, scene, sid, cache: generate_demo_waypoint(S, G, scene.walkable, scene.adjacency, scene, sid, cache, len_hi=1.75)),
    ("two_waypoint_175", "Waypoint (k=2)",
     lambda S, G, scene, sid, cache: generate_demo_2waypoint(S, G, scene.walkable, scene.adjacency, scene, sid, cache, len_hi=1.75)),
    ("costshape_175", "Cost-shape Dijkstra",
     lambda S, G, scene, sid, cache: generate_demo_costshape(S, G, scene.walkable, scene.adjacency, scene, sid, cache, len_hi=1.75)),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    method_stats: dict[str, dict[str, int]] = {m: {} for m, _, _ in METHODS}
    method_total_time: dict[str, float] = {m: 0.0 for m, _, _ in METHODS}
    method_n_attempts: dict[str, int] = {m: 0 for m, _, _ in METHODS}
    all_per_scene = []
    total_start = time.time()

    for dataset, scene_label, scene_dir_str in DATASETS:
        scene_dir = Path(scene_dir_str)
        if not scene_dir.exists():
            continue
        scene_id = f"{dataset}__{scene_label}"
        scene_out = OUTPUT_DIR / scene_id
        scene_out.mkdir(parents=True, exist_ok=True)
        scene = load_scene(scene_dir)
        fov_cache = load_fov_cache(scene_id)

        print(f"\n=== {scene_id} ===")
        scene_start = time.time()
        method_time: dict[str, float] = {m: 0.0 for m, _, _ in METHODS}
        scene_method_n_attempts: dict[str, int] = {m: 0 for m, _, _ in METHODS}
        scene_method_n_accept: dict[str, int] = {m: 0 for m, _, _ in METHODS}

        candidates = select_candidate_pairs(
            scene.pairs, cap=SAMPLES_PER_SCENE * CANDIDATE_POOL_MULT,
            seed=(abs(hash(scene_id)) & 0x7FFFFFFF) + 7777,
        )

        rendered_rows = []
        n_searched = 0
        for j, p in enumerate(candidates):
            if len(rendered_rows) >= SAMPLES_PER_SCENE:
                break
            n_searched = j + 1
            S = tuple(p["init"]); G = tuple(p["goal"])

            row = {"S": S, "G": G, "L_opt_pair": p["len"], "results": {}}
            all_accept = True
            for method_id, method_label, method_fn in METHODS:
                t0 = time.time()
                res = method_fn(S, G, scene, scene_id, fov_cache)
                dt = time.time() - t0
                method_time[method_id] += dt
                method_total_time[method_id] += dt
                method_n_attempts[method_id] += 1
                scene_method_n_attempts[method_id] += 1
                method_stats[method_id][res.code] = method_stats[method_id].get(res.code, 0) + 1
                if res.code == "ACCEPT":
                    scene_method_n_accept[method_id] += 1
                row["results"][method_id] = res
                if res.code != "ACCEPT":
                    all_accept = False

            if not all_accept:
                continue

            row["pngs"] = {}
            for method_id, method_label, _ in METHODS:
                res = row["results"][method_id]
                png_name = f"pair_{j:02d}_{method_id}.png"
                render_overlay(scene, res, S, G, scene_out / png_name)
                row["pngs"][method_id] = png_name

            row["pair_idx"] = j
            rendered_rows.append(row)

        scene_elapsed = time.time() - scene_start
        time_str = "  ".join(f"{m}={method_time[m]:.1f}s" for m, _, _ in METHODS)
        print(f"  rendered {len(rendered_rows)} double-ACCEPT rows "
              f"(searched {n_searched} candidates; "
              f"scene_total={scene_elapsed:.1f}s; algo_time: {time_str})")
        scene_timing = {
            m: {
                "time_s": method_time[m],
                "n_attempts": scene_method_n_attempts[m],
                "n_accept": scene_method_n_accept[m],
            }
            for m, _, _ in METHODS
        }
        all_per_scene.append((dataset, scene_label, scene_id, rendered_rows, scene_timing))

    # Build HTML
    html = build_html(all_per_scene, method_stats, method_total_time, method_n_attempts)
    (OUTPUT_DIR / "index.html").write_text(html, encoding="utf-8")

    print(f"\nDone. HTML: {OUTPUT_DIR / 'index.html'}")
    print(f"URL:  http://localhost:8889/jingwen/Data/novel_path_demo_compare/index.html")

    total_elapsed = time.time() - total_start

    # Print stats table
    print("\nMethod outcome distribution:")
    all_codes = sorted({c for stats in method_stats.values() for c in stats})
    print(f"{'method':<18} " + " ".join(f"{c:>20}" for c in all_codes))
    for method_id, _, _ in METHODS:
        s = method_stats[method_id]
        total = sum(s.values())
        print(f"{method_id:<18} " + " ".join(
            f"{s.get(c, 0):>6} ({100*s.get(c, 0)/max(total, 1):>4.1f}%)" for c in all_codes
        ))

    # Rigorous timing report
    print("\nTiming (per-pair-attempt, NOT per-scene):")
    print("  what's counted: full method call = BFS forward + BFS reverse + corridor +")
    print("                  candidate enumeration + FOV-IoU check (FOV cache is shared")
    print("                  across methods within a scene, so 2nd method benefits from")
    print("                  cache warm-up by the 1st — see note below).")
    print("  what's NOT counted: scene loading, PNG render, HTML build.\n")
    print(f"  {'method':<18} {'total(s)':>10} {'n_attempts':>11} "
          f"{'avg_ms/attempt':>15} {'n_accept':>9} {'avg_ms/accept':>14}")
    for method_id, _, _ in METHODS:
        total_s = method_total_time[method_id]
        n_att = method_n_attempts[method_id]
        n_acc = method_stats[method_id].get("ACCEPT", 0)
        ms_att = 1000 * total_s / max(n_att, 1)
        ms_acc = 1000 * total_s / max(n_acc, 1)
        print(f"  {method_id:<18} {total_s:>10.2f} {n_att:>11,} "
              f"{ms_att:>15.1f} {n_acc:>9,} {ms_acc:>14.1f}")
    print(f"\n  Wall-clock total (includes scene I/O + PNG render): {total_elapsed:.1f}s")
    print("\n  Note on FOV cache: FOV per-state cells are precomputed once per scene")
    print("  (load_fov_cache, NOT counted here — happens before the timed loop) and")
    print("  shared between both methods. So both methods see the same cache state on")
    print("  every attempt → comparison is fair.")


def build_html(all_per_scene, method_stats, method_total_time, method_n_attempts):
    out = ['''<!DOCTYPE html><html><head>
<meta charset="utf-8">
<title>Novel Path Demo Generation — 3-way method comparison</title>
<style>
body{font-family:sans-serif;padding:20px;max-width:2000px;margin:0 auto;color:#222}
h1{color:#2c3e50}h2{color:#34495e;font-size:18px;margin-top:24px}
img{max-width:100%;border:1px solid #ddd;border-radius:4px;margin:0}
.section{background:#fafafa;border-radius:8px;padding:14px;margin-bottom:16px;border:1px solid #eee}
.note{background:#f0f4f8;border-left:3px solid #89CFF0;padding:8px 12px;margin:12px 0;font-size:13px;color:#444}
.codes{font-size:12px;color:#444;margin:6px 0;line-height:1.6}
.row3{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:8px;margin-bottom:14px;align-items:start}
.cell{background:white;border:1px solid #ddd;border-radius:4px;padding:6px}
.cell.reject{background:#fff0f0;border-color:#f9b4b4}
.cell h3{font-size:13px;margin:0 0 6px 0;color:#333}
.cell .cap{font-family:monospace;font-size:10px;color:#444;line-height:1.4}
.kv{font-family:monospace;font-size:12px;color:#555;margin:4px 0}
table{border-collapse:collapse;font-size:12px;margin:8px 0}
th,td{padding:5px 10px;border:1px solid #ddd;text-align:right}
th{background:#f0f0f0}
.code-ACCEPT{color:#2ecc71;font-weight:bold}
.code-other{color:#999}
</style></head><body>
<h1>Novel Path Demo Generation — 4-way method comparison</h1>
<div class="note">
Comparing 4 demo generation strategies on the same (S, G) pairs:
<ul>
  <li><b>Barrier (v1.2)</b> — iteratively place up to 3 magenta 3×3 barriers in the corridor; BFS each round on the cut graph. External obstacle <i>itself</i> forces the detour.</li>
  <li><b>Waypoint k=1</b> — pick a single off-corridor waypoint w_state; demo = BFS(S→w) ++ BFS(w→G). The path mostly produces single L-shape bends.</li>
  <li><b>Waypoint k=2</b> — pick two off-corridor waypoints (w1, w2); demo = BFS(S→w1) ++ BFS(w1→w2) ++ BFS(w2→G). Generates more zig-zag.</li>
  <li><b>Cost-shape Dijkstra</b> — instead of cutting, <i>penalize</i> stepping into corridor cells (cost K vs cost 1 for free cells); run Dijkstra and find a smooth detour. Sweeps K ∈ {2, 3, 4, 6, 8, 12, 20} for the first one with L_demo ∈ [1.5L, 1.75L].</li>
</ul>
Shared constraints (all methods):
<ul>
  <li>grid-IoU(demo_cells, corridor) ≤ 0.7</li>
  <li>FOV-IoU(demo_FOV, corridor_FOV) ≥ 0.7</li>
  <li>L_opt ∈ [6, 12], L_demo ∈ [1.5·L_opt, 1.75·L_opt]</li>
</ul>
Waypoint-k=1 / Waypoint-k=2 extra shape constraints (because pure BFS doesn't force wiggle):
<ul>
  <li>cell-level self-avoidance (no grid-cell revisit)</li>
  <li>max consecutive forwards ≤ 4</li>
  <li>min turns ≥ 4</li>
</ul>
Barrier and Cost-shape have no max-run / min-turns — the structural mechanism (cut / penalty) already biases away from straight runs.<br><br>
Only rows where <b>all 4 methods ACCEPT</b> are shown.<br><br>
<b>Marker legend</b>: 🟢 S (start) | 🔴 G (goal) | 🟦 demo path | 🟨 corridor (yellow) |
 🟪 barriers (magenta, barrier method only) | <span style="color:#ff69b4;font-weight:bold">●</span> waypoint anchors (pink, k=1 / k=2 only; numbered 1·2 for k=2)<br>
<a href="../novel_path_demo_viz/index.html">← Original viz (barrier 1.75 only)</a>
</div>
''']

    # Aggregate stats
    out.append('<div class="section">')
    out.append('<h2>Method outcome distribution (overall)</h2>')
    all_codes = sorted({c for s in method_stats.values() for c in s})
    out.append('<table><tr><th>method</th>')
    for c in all_codes:
        out.append(f'<th>{c}</th>')
    out.append('<th>total</th></tr>')
    for method_id, _, _ in METHODS:
        s = method_stats[method_id]
        total = sum(s.values())
        out.append(f'<tr><td>{method_id}</td>')
        for c in all_codes:
            n = s.get(c, 0)
            pct = 100 * n / max(total, 1)
            color = "code-ACCEPT" if c == "ACCEPT" else "code-other"
            out.append(f'<td class="{color}">{n} ({pct:.1f}%)</td>')
        out.append(f'<td>{total}</td></tr>')
    out.append('</table></div>')

    # Per-method overall timing table (per-attempt + per-accept averages)
    out.append('<div class="section">')
    out.append('<h2>Timing — per-method overall</h2>')
    out.append('<div class="codes">FOV cells are precomputed per-scene before timing starts (not counted). '
               'Both methods share that cache, so comparison is fair.</div>')
    out.append('<table><tr><th>method</th><th>total time (s)</th><th>n attempts</th>'
               '<th>n ACCEPT</th><th>ms / attempt</th><th>ms / ACCEPT</th></tr>')
    for method_id, _, _ in METHODS:
        t = method_total_time[method_id]
        n_att = method_n_attempts[method_id]
        n_acc = method_stats[method_id].get("ACCEPT", 0)
        ms_att = 1000 * t / max(n_att, 1)
        ms_acc = 1000 * t / max(n_acc, 1)
        out.append(f'<tr><td>{method_id}</td><td>{t:.2f}</td><td>{n_att:,}</td>'
                   f'<td class="code-ACCEPT">{n_acc:,}</td>'
                   f'<td>{ms_att:.1f}</td><td>{ms_acc:.1f}</td></tr>')
    out.append('</table></div>')

    # Per-scene timing — two compact pivoted tables: method on left, scene on top
    out.append('<div class="section">')
    out.append('<h2>Timing — per-scene breakdown</h2>')

    short_scene_ids = [sid.split("__", 1)[1] for _, _, sid, *_ in all_per_scene]

    # Table A — ms / ACCEPT
    out.append('<h3 style="margin-top:8px">ms per ACCEPT (lower = better)</h3>')
    out.append('<table><tr><th>method</th>')
    for sid in short_scene_ids:
        out.append(f'<th>{sid}</th>')
    out.append('</tr>')
    for method_id, _, _ in METHODS:
        out.append(f'<tr><td>{method_id}</td>')
        for _, _, _, _, scene_timing in all_per_scene:
            st = scene_timing[method_id]
            t, n_acc = st["time_s"], st["n_accept"]
            cell = f'{1000 * t / n_acc:.1f}' if n_acc > 0 else '—'
            out.append(f'<td>{cell}</td>')
        out.append('</tr>')
    out.append('</table>')

    # Table B — total time per scene (s)
    out.append('<h3 style="margin-top:14px">total time per scene (seconds)</h3>')
    out.append('<table><tr><th>method</th>')
    for sid in short_scene_ids:
        out.append(f'<th>{sid}</th>')
    out.append('</tr>')
    for method_id, _, _ in METHODS:
        out.append(f'<tr><td>{method_id}</td>')
        for _, _, _, _, scene_timing in all_per_scene:
            st = scene_timing[method_id]
            out.append(f'<td>{st["time_s"]:.2f}</td>')
        out.append('</tr>')
    out.append('</table>')
    out.append('</div>')

    for dataset, scene_label, scene_id, rendered_rows, scene_timing in all_per_scene:
        out.append('<div class="section">')
        out.append(f'<h2>{dataset} / {scene_label}</h2>')
        time_line = "  |  ".join(
            f'<b>{m}</b>: {scene_timing[m]["time_s"]:.2f}s, '
            f'{scene_timing[m]["n_accept"]}/{scene_timing[m]["n_attempts"]} accept'
            for m, _, _ in METHODS
        )
        out.append(f'<div class="kv">{len(rendered_rows)} pair rows (only all-accept shown) · {time_line}</div>')

        # Header row showing method labels
        out.append('<div class="row3">')
        for _, method_label, _ in METHODS:
            out.append(f'<div class="cell"><h3>{method_label}</h3></div>')
        out.append('</div>')

        for row in rendered_rows:
            S, G = row["S"], row["G"]
            out.append('<div class="row3">')
            out.append('<div class="cell" style="grid-column:1/-1;background:#eef;border-color:#bcd"><div class="kv">'
                       f'S=({S[0]},{S[1]},yaw={S[2]}) → G=({G[0]},{G[1]},yaw={G[2]})  ·  L_opt(pair)={row["L_opt_pair"]}'
                       f'</div></div>')
            out.append('</div>')

            out.append('<div class="row3">')
            for method_id, _, _ in METHODS:
                res = row["results"][method_id]
                png_name = row.get("pngs", {}).get(method_id)
                cell_class = "cell" if res.code == "ACCEPT" else "cell reject"
                out.append(f'<div class="{cell_class}">')
                if png_name:
                    out.append(f'<img src="{scene_id}/{png_name}">')
                color = CODE_COLORS.get(res.code, "#999")
                if res.code == "ACCEPT":
                    cap = (f'<b style="color:{color}">ACCEPT</b><br>'
                           f'L_demo={res.L_demo} ({res.L_demo/res.L_opt:.2f}·L_opt)<br>'
                           f'grid-IoU={res.iou:.2f}, FOV-IoU={res.fov_iou:.2f}<br>'
                           f'#barriers={len(res.barriers)}')
                else:
                    cap = f'<b style="color:{color}">{res.code}</b>'
                    if res.L_opt:
                        cap += f'<br>L_opt={res.L_opt}'
                    if res.L_demo:
                        cap += f', L_demo={res.L_demo}'
                    if res.fov_iou >= 0:
                        cap += f', FOV-IoU={res.fov_iou:.2f}'
                    if res.barriers:
                        cap += f'<br>#barriers placed={len(res.barriers)} (before reject)'
                out.append(f'<div class="cap">{cap}</div></div>')
            out.append('</div>')

        out.append('</div>')

    out.append('</body></html>')
    return "\n".join(out)


if __name__ == "__main__":
    main()
