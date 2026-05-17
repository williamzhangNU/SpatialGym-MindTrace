"""Phase-2 (NPD-specific) preprocess: waypoint k=1 demo + F1 d_score + tier per pair.

Consumes shared phase-1 outputs (``pair_candidates.json`` + ``fov_cells.json`` +
``walkable_cells.json``) from a scene directory and writes
``<scene>/novel_path_discovery/pairs.json``.

NPD-specific pipeline:

1. Filter pair candidates by ``state_iou ≤ 0.35`` (§4.4 lock) and
   ``L_opt ∈ [6, 12]`` (``tracker_demo_gen.md`` §v2).
2. Per pair, run **waypoint k=1** demo gen (``tracker_demo_gen.md`` §v2):
   pick an off-corridor state ``w`` with ``dist(S,w) + dist(w,G) ∈
   [1.5, 1.75] · L_opt``; route ``demo = BFS(S→w) ++ BFS(w→G)``;
   accept iff grid-IoU(demo, corridor) ≤ 0.7, FOV-IoU(demo, corridor) ≥ 0.7,
   no cell revisit, ≤ 3 consecutive forwards, ≥ 4 turn sub-steps.
3. d_score = ``L_demo × (2 − fov_iou)`` (``tracker_diff_metrics.md`` §C);
   tier = ``1`` if < 13, ``2`` if < 15.5, else ``3`` (fixed thresholds — calibrated
   post-restructure on 13-scene best-yaw × best-yaw corpus).
4. Dump ``<scene>/novel_path_discovery/pairs.json`` with config + stats + pairs.

Determinism: waypoint candidate shuffle is seeded via MD5(scene_id|S|G) so the
output is bit-identical across runs (Python's built-in ``hash`` is randomised).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from walkable_grid import find_scene_dirs, load_walkable_cells  # noqa: E402


# Forward direction per yaw_idx (East=0, North=1, West=2, South=3).
_FORWARD_DX = [1, 0, -1, 0]
_FORWARD_DY = [0, 1, 0, -1]

# One forward action = 2 walkable cells (= move_step / grid_step = 0.5 / 0.25).
# Mirrors ``spatial_gym.environmental.constants.FORWARD_STEP_CELLS`` and the
# implicit ``mid = pos + delta; end = mid + delta`` semantics of
# ``apply_forward_tensor``. Hard-coded here because preprocess runs as
# standalone Python (no isaaclab) and can't import from the env package.
# Any change here MUST be mirrored in the env-side constant.
_FORWARD_STEP_CELLS: int = 2

# Algorithm constants — locked by ``tracker_demo_gen.md`` §v2 + ``§4.4`` +
# ``tracker_diff_metrics.md §C``. Do NOT loosen without spec update.
_STATE_IOU_CAP: float = 0.35           # §4.4 S/G state-state IoU pre-filter
_L_OPT_LO: int = 6                     # L_opt acceptance window (inclusive)
_L_OPT_HI: int = 12
_LEN_LO: float = 1.5                   # demo length ratio L_demo / L_opt
_LEN_HI: float = 1.75
_IOU_THETA: float = 0.7                # grid-IoU upper bound (demo vs corridor)
_FOV_IOU_LO: float = 0.7               # FOV-IoU lower bound (demo vs corridor)
_MAX_CONSECUTIVE_FORWARDS: int = 3
_MIN_TURNS: int = 4
_MAX_WAYPOINT_TRIES: int = 80
_TIER_T1: float = 13.0                 # d_score < 13 → tier 1 (easy)
_TIER_T2: float = 15.5                 # d_score < 15.5 → tier 2 (medium); else 3


# -- Load shared phase-1 outputs -----------------------------------------------

def _load_pair_candidates(
    path: Path,
) -> tuple[list[tuple[int, int, int]], list[dict]]:
    """Read ``pair_candidates.json`` → ``(states, pairs)``.

    Each pair dict has keys ``init_idx`` / ``goal_idx`` / ``L_opt`` / ``state_iou``.
    """
    with open(path) as f:
        data = json.load(f)
    states = [(int(s[0]), int(s[1]), int(s[2])) for s in data["states"]]
    return states, data["pairs"]


def _load_state_fov(
    path: Path, states: list[tuple[int, int, int]],
) -> list[set[tuple[int, int]]]:
    """Read ``fov_cells.json`` → per-state visible-cell ``set`` aligned with ``states``.

    Weights are discarded — NPD's FOV-IoU is over binary cell membership
    (``tracker_demo_gen.md §B``: ``path_FOV(P) = ⋃_s visible_cells(s).keys()``).
    """
    with open(path) as f:
        data = json.load(f)
    fov_states = [(int(s[0]), int(s[1]), int(s[2])) for s in data["states"]]
    if fov_states != states:
        raise RuntimeError(
            "fov_cells.json state order does not match pair_candidates.json",
        )
    return [
        {(int(e[0]), int(e[1])) for e in entries}
        for entries in data["cells_per_state"]
    ]


# -- BFS + path helpers --------------------------------------------------------

def _forward_bfs(
    start: tuple[int, int, int],
    walkable: set[tuple[int, int]],
    adjacency: dict[tuple[int, int], list[int]],
) -> tuple[dict[tuple[int, int, int], int], dict[tuple[int, int, int], tuple[int, int, int]]]:
    """Forward state-graph BFS from ``start``. Returns ``(dist, parent)``.

    State transitions match runtime ``apply_forward_tensor`` semantics:
    forward = 2-cell move with 2-edge adjacency check; rotations in-place.

    Successor expansion order follows the reference brainstorm script
    (``compare_methods.py::forward_state_bfs``) — ``(yaw+1, yaw-1, yaw+2)``
    rotations then forward — so output is bit-identical to the validated
    49.7% accept-rate v2 algorithm.
    """
    dist: dict[tuple[int, int, int], int] = {start: 0}
    parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    queue: deque[tuple[int, int, int]] = deque([start])
    while queue:
        s = queue.popleft()
        x, y, yaw = s
        d = dist[s]
        succs: list[tuple[int, int, int]] = []
        for new_yaw in ((yaw + 1) % 4, (yaw - 1) % 4, (yaw + 2) % 4):
            ns = (x, y, new_yaw)
            if ns not in dist:
                succs.append(ns)
        cur_adj = adjacency.get((x, y))
        if cur_adj is not None and cur_adj[yaw]:
            mx, my = x + _FORWARD_DX[yaw], y + _FORWARD_DY[yaw]
            mid_adj = adjacency.get((mx, my))
            if mid_adj is not None and mid_adj[yaw]:
                ex, ey = mx + _FORWARD_DX[yaw], my + _FORWARD_DY[yaw]
                if (ex, ey) in walkable:
                    ns = (ex, ey, yaw)
                    if ns not in dist:
                        succs.append(ns)
        for ns in succs:
            dist[ns] = d + 1
            parent[ns] = s
            queue.append(ns)
    return dist, parent


def _reverse_bfs_with_parent(
    target: tuple[int, int, int],
    walkable: set[tuple[int, int]],
    adjacency: dict[tuple[int, int], list[int]],
) -> tuple[dict[tuple[int, int, int], int], dict[tuple[int, int, int], tuple[int, int, int]]]:
    """Reverse BFS from ``target``. ``parent[s]`` = next state on forward path s→target.

    Walking ``s → parent[s] → … → target`` recovers a shortest forward path
    without an explicit re-BFS per source.
    """
    dist: dict[tuple[int, int, int], int] = {target: 0}
    parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    queue: deque[tuple[int, int, int]] = deque([target])
    while queue:
        s = queue.popleft()
        x, y, yaw = s
        d = dist[s]
        # Predecessor via rotation.
        for prev_yaw in ((yaw - 1) % 4, (yaw + 1) % 4, (yaw + 2) % 4):
            ps = (x, y, prev_yaw)
            if ps not in dist:
                dist[ps] = d + 1
                parent[ps] = s
                queue.append(ps)
        # Predecessor via forward: prev forward-stepped INTO s (2-cell move).
        px = x - _FORWARD_STEP_CELLS * _FORWARD_DX[yaw]
        py = y - _FORWARD_STEP_CELLS * _FORWARD_DY[yaw]
        if (px, py) not in walkable:
            continue
        cur_adj = adjacency.get((px, py))
        if cur_adj is None or not cur_adj[yaw]:
            continue
        mid_adj = adjacency.get((px + _FORWARD_DX[yaw], py + _FORWARD_DY[yaw]))
        if mid_adj is None or not mid_adj[yaw]:
            continue
        ps = (px, py, yaw)
        if ps not in dist:
            dist[ps] = d + 1
            parent[ps] = s
            queue.append(ps)
    return dist, parent


# Path reconstruction is inlined into ``_generate_demo_waypoint``'s hot loop
# (was previously two helper functions; profile showed the function-call
# overhead added ~5% on 1.9M calls per scene).


# -- Path geometry / overlap ---------------------------------------------------

def _path_cells_full(state_path: list[tuple[int, int, int]]) -> set[tuple[int, int]]:
    """Grid cells visited by ``state_path`` (state positions + forward-transit/mid cells)."""
    cells: set[tuple[int, int]] = set()
    for i, s in enumerate(state_path):
        cells.add((s[0], s[1]))
        if i + 1 < len(state_path):
            ns = state_path[i + 1]
            # Forward transition: same yaw + 2-cell manhattan distance.
            if (ns[2] == s[2]
                    and abs(ns[0] - s[0]) + abs(ns[1] - s[1]) == _FORWARD_STEP_CELLS):
                cells.add((s[0] + _FORWARD_DX[s[2]], s[1] + _FORWARD_DY[s[2]]))
    return cells


def _grid_iou(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union > 0 else 0.0


def _path_shape_ok(
    state_path: list[tuple[int, int, int]],
    max_run: int = _MAX_CONSECUTIVE_FORWARDS,
    min_turns: int = _MIN_TURNS,
) -> bool:
    """Single-pass check: no cell revisit + max-run ≤ cap + ≥ min_turns turns.

    Combines what used to be three separate traversals into one early-exit
    pass over the state path.
    """
    seen_pos: set[tuple[int, int]] = set()
    prev_pos: tuple[int, int] | None = None
    cur_run = 0
    n_turns = 0
    for i, s in enumerate(state_path):
        pos = (s[0], s[1])
        if pos != prev_pos:
            if pos in seen_pos:
                return False
            seen_pos.add(pos)
            prev_pos = pos
        if i == 0:
            continue
        prev = state_path[i - 1]
        if s[2] == prev[2] and (s[0] != prev[0] or s[1] != prev[1]):
            cur_run += 1
            if cur_run > max_run:
                return False
        else:
            cur_run = 0
            if s[2] != prev[2] and s[0] == prev[0] and s[1] == prev[1]:
                n_turns += 1
    return n_turns >= min_turns


def _compute_corridor(
    dist_S: dict[tuple[int, int, int], int],
    dist_G: dict[tuple[int, int, int], int],
    L_opt: int,
) -> tuple[set[tuple[int, int]], set[tuple[int, int, int]]]:
    """Cells + states on any length-``L_opt`` shortest path from S to G.

    ``corridor_cells`` includes forward-transit/mid cells (used for grid-IoU).
    Bit-identical to a two-pass setcomp impl; collapsed into one iteration over
    ``dist_S.items()`` to avoid the redundant ``s in dist_G`` membership check
    that the comprehension form would do.
    """
    dist_G_get = dist_G.get
    state_corridor: set[tuple[int, int, int]] = set()
    for s, ds in dist_S.items():
        dg = dist_G_get(s)
        if dg is not None and ds + dg == L_opt:
            state_corridor.add(s)

    cells: set[tuple[int, int]] = set()
    fdx = _FORWARD_DX
    fdy = _FORWARD_DY
    dist_S_get = dist_S.get
    for s in state_corridor:
        sx = s[0]; sy = s[1]; yaw = s[2]
        dx = fdx[yaw]; dy = fdy[yaw]
        cells.add((sx, sy))
        ns = (sx + _FORWARD_STEP_CELLS * dx, sy + _FORWARD_STEP_CELLS * dy, yaw)
        if ns in state_corridor and dist_S_get(ns) == dist_S[s] + 1:
            cells.add((sx + dx, sy + dy))
    return cells, state_corridor


def _too_close(pos: tuple[int, int], anchor: tuple[int, int, int]) -> bool:
    """``True`` iff ``pos`` sits in the 3×3 Chebyshev ring of ``anchor`` (incl. anchor itself)."""
    return abs(pos[0] - anchor[0]) <= 1 and abs(pos[1] - anchor[1]) <= 1


def _path_fov_union(
    state_path: list[tuple[int, int, int]],
    state_to_fov: dict[tuple[int, int, int], set[tuple[int, int]]],
) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for s in state_path:
        out |= state_to_fov[s]
    return out


# -- d_score + tier ------------------------------------------------------------

def _d_score(L_demo: int, fov_iou: float) -> float:
    """``tracker_diff_metrics.md §C``: ``L_demo × (2 − fov_iou)``."""
    return L_demo * (2.0 - fov_iou)


def _assign_tier(d_score: float) -> int:
    if d_score < _TIER_T1:
        return 1
    if d_score < _TIER_T2:
        return 2
    return 3


# -- Demo generation -----------------------------------------------------------

def _seed_for(scene_id: str, S: tuple[int, int, int], G: tuple[int, int, int]) -> int:
    """Stable 32-bit seed from ``(scene_id, S, G)`` — independent of Python's hash randomisation."""
    key = f"{scene_id}|{S[0]},{S[1]},{S[2]}|{G[0]},{G[1]},{G[2]}"
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def _generate_demo_waypoint(
    S: tuple[int, int, int],
    G: tuple[int, int, int],
    L_opt: int,
    dist_S: dict[tuple[int, int, int], int],
    parent_S: dict[tuple[int, int, int], tuple[int, int, int]],
    dist_G: dict[tuple[int, int, int], int],
    parent_to_G: dict[tuple[int, int, int], tuple[int, int, int]],
    state_to_fov: dict[tuple[int, int, int], set[tuple[int, int]]],
    scene_id: str,
) -> dict | None:
    """Run waypoint k=1 demo gen for one (S, G) pair, given precomputed BFS results.

    The caller is expected to cache ``(dist_S, parent_S)`` keyed by ``S`` and
    ``(dist_G, parent_to_G)`` keyed by ``G`` so the same BFS isn't recomputed
    for every pair sharing an endpoint.

    Returns ``{waypoint, demo_path, L_demo, grid_iou, fov_iou}`` on ACCEPT, else
    ``None`` (treated as reject — preprocess records counts in ``stats``).
    """
    if G not in dist_S or dist_S[G] != L_opt:
        return None

    corridor_cells, corridor_states = _compute_corridor(dist_S, dist_G, L_opt)

    # Candidate waypoints: off-corridor state with total dist in [1.5, 1.75]·L_opt
    # and excluded from S/G 3×3 rings (parity with barrier's S/G exclusion zone).
    # Inline ``_too_close`` + cache local-vars to drop ~20% of total time
    # (profile showed ~54M ``_too_close`` calls dominated the per-pair loop).
    len_lo = _LEN_LO * L_opt
    len_hi = _LEN_HI * L_opt
    S_x, S_y = S[0], S[1]
    G_x, G_y = G[0], G[1]
    candidates: list[tuple[int, int, int]] = []
    dist_G_get = dist_G.get
    for w_state, ds in dist_S.items():
        dg = dist_G_get(w_state)
        if dg is None:
            continue
        wx = w_state[0]; wy = w_state[1]
        if (wx, wy) in corridor_cells:
            continue
        dx_S = wx - S_x
        if -1 <= dx_S <= 1:
            dy_S = wy - S_y
            if -1 <= dy_S <= 1:
                continue
        dx_G = wx - G_x
        if -1 <= dx_G <= 1:
            dy_G = wy - G_y
            if -1 <= dy_G <= 1:
                continue
        total = ds + dg
        if len_lo <= total <= len_hi:
            candidates.append(w_state)
    if not candidates:
        return None

    random.Random(_seed_for(scene_id, S, G) ^ 0xCAFE).shuffle(candidates)

    # Local-bind hot helpers + dict.get methods so the inner waypoint loop
    # avoids per-iteration global-attr resolution (up to 80 × 64K hits/scene).
    shape_ok = _path_shape_ok
    cells_full = _path_cells_full
    grid_iou = _grid_iou
    fov_union = _path_fov_union
    iou_theta = _IOU_THETA
    fov_iou_lo = _FOV_IOU_LO
    parent_S_get = parent_S.get
    parent_to_G_get = parent_to_G.get

    # Lazy: corridor FOV computed only on first path that passes grid-IoU.
    corridor_fov: set[tuple[int, int]] | None = None

    for w_state in candidates[:_MAX_WAYPOINT_TRIES]:
        # Reconstruct S → … → w by walking parent_S chain (then reverse).
        path_S_to_w = [w_state]
        cur = w_state
        while True:
            p = parent_S_get(cur)
            if p is None:
                break
            path_S_to_w.append(p)
            cur = p
        path_S_to_w.reverse()

        # Walk w → … → G via reverse-BFS parent chain (excluding w to avoid
        # duplicate when concatenated with path_S_to_w).
        path_w_to_G_tail: list[tuple[int, int, int]] = []
        cur = w_state
        while cur != G:
            nxt = parent_to_G_get(cur)
            if nxt is None:
                break
            path_w_to_G_tail.append(nxt)
            cur = nxt
        if cur != G:
            continue
        demo_path = path_S_to_w + path_w_to_G_tail

        if not shape_ok(demo_path):
            continue

        demo_cells = cells_full(demo_path)
        g_iou = grid_iou(demo_cells, corridor_cells)
        if g_iou > iou_theta:
            continue

        if corridor_fov is None:
            corridor_fov = fov_union(corridor_states, state_to_fov)
        demo_fov = fov_union(demo_path, state_to_fov)
        f_iou = grid_iou(demo_fov, corridor_fov)
        if f_iou < fov_iou_lo:
            continue

        return {
            "waypoint": list(w_state),
            "demo_path": [list(s) for s in demo_path],
            "L_demo": len(demo_path) - 1,
            "grid_iou": round(g_iou, 4),
            "fov_iou": round(f_iou, 4),
        }
    return None


# -- pairs.json writer ---------------------------------------------------------

def _write_pairs(out_path: Path, output: dict) -> None:
    """Write ``novel_path_discovery/pairs.json``.

    ``config`` / ``stats`` use ``indent=2`` for human inspection; ``pairs`` are
    one-per-line (compact JSON) so ``grep``/``jq``/diffs work element-wise.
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


# -- Per-scene driver ----------------------------------------------------------

def precompute_npd_demo(scene_dir: Path) -> int:
    """Run NPD phase-2 for one scene.

    Returns the number of ACCEPT pairs written, or ``-1`` on skip (missing
    phase-1 outputs / empty inputs).
    """
    walkable_json = scene_dir / "walkable_cells.json"
    fov_json = scene_dir / "fov_cells.json"
    pc_json = scene_dir / "pair_candidates.json"
    if not all(p.exists() for p in (walkable_json, fov_json, pc_json)):
        print(f"  [SKIP] Missing phase-1 outputs in {scene_dir}")
        return -1

    t0 = time.time()
    (_step, _cells_list, walkable, _room_ids, adjacency,
     _components, _height_map, _room_cells) = load_walkable_cells(walkable_json)
    states, raw_pairs = _load_pair_candidates(pc_json)
    state_fov_list = _load_state_fov(fov_json, states)
    state_to_fov = {s: state_fov_list[i] for i, s in enumerate(states)}

    # Stage 1: prefilter on state_iou + L_opt.
    n_total = len(raw_pairs)
    eligible: list[dict] = []
    n_dropped_state_iou = 0
    n_dropped_len = 0
    for p in raw_pairs:
        L_opt = int(p["L_opt"])
        if not (_L_OPT_LO <= L_opt <= _L_OPT_HI):
            n_dropped_len += 1
            continue
        if float(p["state_iou"]) > _STATE_IOU_CAP:
            n_dropped_state_iou += 1
            continue
        eligible.append(p)
    print(
        f"  prefilter: {n_total} → {len(eligible)} eligible "
        f"(dropped state_iou>{_STATE_IOU_CAP}: {n_dropped_state_iou}, "
        f"L_opt∉[{_L_OPT_LO},{_L_OPT_HI}]: {n_dropped_len})"
    )

    # Stage 2: per-pair waypoint k=1 demo gen.
    # Sort by (goal_idx, init_idx) so same-G/same-S pairs cluster — keeps the
    # forward/reverse BFS caches warm (~500 unique states × 2 = ~1000 BFS calls
    # instead of one per pair).
    eligible.sort(key=lambda p: (int(p["goal_idx"]), int(p["init_idx"])))
    forward_cache: dict[
        tuple[int, int, int],
        tuple[dict[tuple[int, int, int], int], dict[tuple[int, int, int], tuple[int, int, int]]],
    ] = {}
    reverse_cache: dict[
        tuple[int, int, int],
        tuple[dict[tuple[int, int, int], int], dict[tuple[int, int, int], tuple[int, int, int]]],
    ] = {}

    pairs: list[dict] = []
    n_accept = 0
    for n_done, p in enumerate(eligible, 1):
        init = states[int(p["init_idx"])]
        goal = states[int(p["goal_idx"])]
        L_opt = int(p["L_opt"])
        state_iou = float(p["state_iou"])
        fbfs = forward_cache.get(init)
        if fbfs is None:
            fbfs = _forward_bfs(init, walkable, adjacency)
            forward_cache[init] = fbfs
        rbfs = reverse_cache.get(goal)
        if rbfs is None:
            rbfs = _reverse_bfs_with_parent(goal, walkable, adjacency)
            reverse_cache[goal] = rbfs
        dist_S, parent_S = fbfs
        dist_G, parent_to_G = rbfs
        demo = _generate_demo_waypoint(
            init, goal, L_opt,
            dist_S, parent_S, dist_G, parent_to_G,
            state_to_fov, scene_dir.name,
        )
        if demo is None:
            continue
        n_accept += 1
        L_demo = demo["L_demo"]
        f_iou = demo["fov_iou"]
        d = _d_score(L_demo, f_iou)
        pairs.append({
            "init": list(init),
            "goal": list(goal),
            "L_opt": L_opt,
            "L_demo": L_demo,
            "state_iou": round(state_iou, 4),
            "grid_iou": demo["grid_iou"],
            "fov_iou": f_iou,
            "d_score": round(d, 3),
            "tier": _assign_tier(d),
            "waypoint": demo["waypoint"],
            "demo_path": demo["demo_path"],
        })
        if n_done % 500 == 0:
            print(f"    {n_done}/{len(eligible)} eligible processed, {n_accept} accepted...")

    # Stats — keys mirror CR's manifest builder ``count_d{1,2,3}``.
    counts = {f"count_d{t}": sum(1 for p in pairs if p["tier"] == t) for t in (1, 2, 3)}
    accept_rate = (n_accept / len(eligible)) if eligible else 0.0

    output = {
        "config": {
            "state_iou_cap": _STATE_IOU_CAP,
            "L_opt_range": [_L_OPT_LO, _L_OPT_HI],
            "len_lo": _LEN_LO,
            "len_hi": _LEN_HI,
            "iou_theta": _IOU_THETA,
            "fov_iou_lo": _FOV_IOU_LO,
            "max_consecutive_forwards": _MAX_CONSECUTIVE_FORWARDS,
            "min_turns": _MIN_TURNS,
            "max_waypoint_tries": _MAX_WAYPOINT_TRIES,
            "tier_thresholds": [_TIER_T1, _TIER_T2],
        },
        "stats": {
            "n_candidates": n_total,
            "n_dropped_state_iou": n_dropped_state_iou,
            "n_dropped_L_opt": n_dropped_len,
            "n_eligible": len(eligible),
            "n_accept": n_accept,
            "accept_rate": round(accept_rate, 4),
            **counts,
        },
        "pairs": pairs,
    }

    out_path = scene_dir / "novel_path_discovery" / "pairs.json"
    _write_pairs(out_path, output)
    print(
        f"  {scene_dir.name}: {n_accept} pairs "
        f"(d1={counts['count_d1']}, d2={counts['count_d2']}, d3={counts['count_d3']}, "
        f"accept_rate={accept_rate:.1%}) "
        f"({time.time() - t0:.1f}s) → {out_path.relative_to(scene_dir.parent)}"
    )
    return n_accept


# -- CLI -----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="NPD phase-2: waypoint k=1 demo gen + F1 d_score + tier.",
    )
    parser.add_argument("--scene-dir", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--dataset-type", type=str, default="interioragent",
                        choices=["interioragent", "internscenes-gen", "scenesmith"])
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Process pool size for batch mode (default 1 — sequential).",
    )
    args = parser.parse_args()

    if args.scene_dir is None and args.dataset_dir is None:
        parser.error("Provide --scene-dir or --dataset-dir.")

    if args.scene_dir:
        precompute_npd_demo(args.scene_dir.resolve())
        return

    scene_dirs = find_scene_dirs(args.dataset_dir.resolve(), args.dataset_type)
    if not scene_dirs:
        print(f"No scenes found under {args.dataset_dir}")
        return

    if args.workers <= 1:
        total = 0
        for sd in scene_dirs:
            n = precompute_npd_demo(sd)
            if n > 0:
                total += n
        print(f"\nDone. {len(scene_dirs)} scene(s), {total} total pairs.")
        return

    # Cross-scene parallelism — each scene is independent (own walkable +
    # pair_candidates + fov_cells, separate ``pairs.json`` writer).
    from concurrent.futures import ProcessPoolExecutor, as_completed
    total = 0
    failed: list[tuple[Path, str]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(precompute_npd_demo, sd): sd for sd in scene_dirs}
        for fut in as_completed(futures):
            sd = futures[fut]
            try:
                n = fut.result()
                if n > 0:
                    total += n
            except Exception as e:
                failed.append((sd, repr(e)))
                print(f"[{sd.name}] FAILED: {e}")
    print(f"\nDone. {len(scene_dirs)} scene(s), {total} total pairs.")
    if failed:
        print(f"  {len(failed)} scene(s) failed:")
        for sd, err in failed:
            print(f"    {sd}: {err}")


if __name__ == "__main__":
    main()
