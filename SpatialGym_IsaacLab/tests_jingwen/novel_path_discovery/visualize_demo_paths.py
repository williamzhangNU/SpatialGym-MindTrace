"""Visualize §B v1 demo path generation algorithm on selected scenes.

For each selected scene:
  - Run §B v1 over ALL eligible pairs (L_opt ∈ [6, 12]) → reject-code histogram
  - Sample N pairs → render overlay PNG (corridor / barrier / demo / S / G)
  - Build HTML index (style match d_score_distribution)

Output: /home/user/jingwen/Data/novel_path_demo_viz/index.html
Serve:  http://localhost:8889/jingwen/Data/novel_path_demo_viz/index.html

Run:
    /root/miniconda3/envs/spatial_gym/bin/python \\
        /home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/tests_jingwen/novel_path_discovery/visualize_demo_paths.py
"""

from __future__ import annotations

import json
import pickle
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Import preprocessor's FOV ray-cast
sys.path.insert(0, "/home/user/jingwen/SpatialGym/Navigation/scene_preprocessor")
from common.walkable_grid import weighted_visible_cells  # noqa: E402

# ============== §B v1 constants (from tracker_demo_gen.md) ==============
BARRIER_SIZE = 3
LEN_LO, LEN_HI = 1.5, 1.75
IOU_THETA = 0.7        # grid-IoU upper bound (vs original corridor)
FOV_IOU_LO = 0.7       # FOV-IoU lower bound (vs original corridor FOV)
L_OPT_RANGE = (6, 12)
MAX_BARRIERS = 3
MAX_TRIES_PER_ROUND = 20
MAX_PATH_TRIES = 5     # multi-optimal recovery: try N alternative BFS paths in same accept-check

# yaw: 0=East (+X), 1=North (+Y), 2=West (-X), 3=South (-Y)
DX = [1, 0, -1, 0]
DY = [0, 1, 0, -1]

# ============== Scene selection (2 per dataset) ==============
DATASETS = [
    ("interioragent",    "kujiale_0003",
     "/home/user/jingwen/Data/test_subset/interioragent/kujiale_0003"),
    ("interioragent",    "kujiale_0035",
     "/home/user/jingwen/Data/test_subset/interioragent/kujiale_0035"),
    ("internscenes-gen", "12211_bedroom",
     "/home/user/jingwen/Data/test_subset/internscenes-gen/bedroom/12211"),
    ("internscenes-gen", "6421_livingroom",
     "/home/user/jingwen/Data/test_subset/internscenes-gen/livingroom/6421"),
    ("scenesmith",       "scene_120_room",
     "/home/user/jingwen/Data/test_subset/scenesmith/room/scene_120"),
    ("scenesmith",       "scene_047_house",
     "/home/user/jingwen/Data/test_subset/scenesmith/house/scene_047"),
]

OUTPUT_DIR = Path("/home/user/jingwen/Data/novel_path_demo_viz")
FOV_CACHE_DIR = Path("/home/user/jingwen/Data/novel_path_fov_cache")
SAMPLES_PER_SCENE = 30
STATS_CAP = 300  # cap eligible pairs for reject-code histogram

# FOV ray-cast params (match camera_reloc preprocess defaults)
FOV_CAMERA_HEIGHT = 1.6
FOV_H_DEG = 90.0
FOV_V_DEG = 90.0

# ============== Data loading ==============

@dataclass
class SceneData:
    walkable: set[tuple[int, int]]
    adjacency: dict[tuple[int, int], list[bool]]
    pairs: list[dict]
    step: float
    ix_min: int
    ix_max: int
    iy_min: int
    iy_max: int
    room_cells: set[tuple[int, int]]
    height_map: dict[tuple[int, int], float]


def load_scene(scene_dir: Path) -> SceneData:
    with open(scene_dir / "walkable_cells.json") as f:
        wd = json.load(f)
    with open(scene_dir / "difficulty_scores.json") as f:
        dd = json.load(f)

    walkable = {(c[0], c[1]) for c in wd["cells"]}
    adjacency: dict[tuple[int, int], list[bool]] = {}
    for k, v in wd.get("adjacency", {}).items():
        x_str, y_str = k.split(",")
        adjacency[(int(x_str), int(y_str))] = [bool(b) for b in v]

    room_cells = {(c[0], c[1]) for c in wd.get("room_cells", [])}
    height_map: dict[tuple[int, int], float] = {}
    for k, v in wd.get("height_map", {}).items():
        x_str, y_str = k.split(",")
        height_map[(int(x_str), int(y_str))] = float(v)

    pairs = dd.get("pairs", [])

    xs = [c[0] for c in walkable]
    ys = [c[1] for c in walkable]
    return SceneData(
        walkable=walkable,
        adjacency=adjacency,
        pairs=pairs,
        step=wd["step"],
        ix_min=min(xs), ix_max=max(xs),
        iy_min=min(ys), iy_max=max(ys),
        room_cells=room_cells,
        height_map=height_map,
    )


# ============== FOV cache (per-scene pickle) ==============

def fov_cache_path(scene_id: str) -> Path:
    FOV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return FOV_CACHE_DIR / f"{scene_id}.pkl"


def load_fov_cache(scene_id: str) -> dict[tuple[int, int, int], frozenset[tuple[int, int]]]:
    p = fov_cache_path(scene_id)
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    return {}


def save_fov_cache(scene_id: str, cache: dict) -> None:
    with open(fov_cache_path(scene_id), "wb") as f:
        pickle.dump(cache, f)


def get_state_fov(state, scene: SceneData, cache: dict) -> frozenset[tuple[int, int]]:
    if state in cache:
        return cache[state]
    use_3d = bool(scene.room_cells) and bool(scene.height_map)
    kw = {}
    if use_3d:
        kw = dict(
            room_cells=scene.room_cells,
            height_map=scene.height_map,
            camera_height=FOV_CAMERA_HEIGHT,
            h_fov_deg=FOV_H_DEG,
            v_fov_deg=FOV_V_DEG,
            grid_step=scene.step,
        )
    vis = weighted_visible_cells(state[0], state[1], state[2], scene.walkable, **kw)
    fov = frozenset(vis.keys())
    cache[state] = fov
    return fov


def path_fov_cells(states, scene: SceneData, cache: dict) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for s in states:
        out |= get_state_fov(s, scene, cache)
    return out

# ============== State-graph BFS ==============

def forward_state_bfs(start, walkable, adjacency, rng=None):
    """dist[s] = shortest #steps from `start` to s. Also returns parent map.

    If rng is provided, shuffle successor expansion order → for multi-optimal
    graphs this yields a different parent map (and so a different reconstructed
    shortest path).
    """
    dist = {start: 0}
    parent: dict = {}
    queue = deque([start])
    while queue:
        s = queue.popleft()
        x, y, yaw = s
        d = dist[s]
        succs: list = []
        # turn successors
        for new_yaw in ((yaw + 1) % 4, (yaw - 1) % 4, (yaw + 2) % 4):
            ns = (x, y, new_yaw)
            if ns not in dist:
                succs.append(ns)
        # forward successor
        cur_adj = adjacency.get((x, y))
        if cur_adj is not None and cur_adj[yaw]:
            mx, my = x + DX[yaw], y + DY[yaw]
            mid_adj = adjacency.get((mx, my))
            if mid_adj is not None and mid_adj[yaw]:
                ex, ey = mx + DX[yaw], my + DY[yaw]
                if (ex, ey) in walkable:
                    ns = (ex, ey, yaw)
                    if ns not in dist:
                        succs.append(ns)
        if rng is not None:
            rng.shuffle(succs)
        for ns in succs:
            if ns not in dist:
                dist[ns] = d + 1
                parent[ns] = s
                queue.append(ns)
    return dist, parent


def reverse_state_bfs(target, walkable, adjacency):
    """dist[s] = shortest #steps from s to `target` in the forward graph."""
    dist = {target: 0}
    queue = deque([target])
    while queue:
        s = queue.popleft()
        x, y, yaw = s
        d = dist[s]
        # predecessors via turns (3 preds)
        for prev_yaw in ((yaw - 1) % 4, (yaw + 1) % 4, (yaw + 2) % 4):
            ps = (x, y, prev_yaw)
            if ps not in dist:
                dist[ps] = d + 1
                queue.append(ps)
        # predecessor via forward: s = forward(prev) where prev = (x-2dx, y-2dy, yaw)
        px = x - 2 * DX[yaw]
        py = y - 2 * DY[yaw]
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
            queue.append(ps)
    return dist


def reconstruct_path(end_state, parent):
    path = [end_state]
    cur = end_state
    while cur in parent:
        cur = parent[cur]
        path.append(cur)
    return list(reversed(path))


def path_cells_full(state_path) -> set[tuple[int, int]]:
    """Cells (state + transit/mid) visited by a state path."""
    cells: set[tuple[int, int]] = set()
    for i, s in enumerate(state_path):
        cells.add((s[0], s[1]))
        if i + 1 < len(state_path):
            ns = state_path[i + 1]
            # forward transition: same yaw, |Δpos| == 2
            if ns[2] == s[2] and abs(ns[0] - s[0]) + abs(ns[1] - s[1]) == 2:
                cells.add((s[0] + DX[s[2]], s[1] + DY[s[2]]))
    return cells


def path_cells_ordered(state_path) -> list[tuple[int, int]]:
    """Ordered list of (x, y) cells visited along the state path (state + transit)."""
    out: list[tuple[int, int]] = []
    for i, s in enumerate(state_path):
        if not out or out[-1] != (s[0], s[1]):
            out.append((s[0], s[1]))
        if i + 1 < len(state_path):
            ns = state_path[i + 1]
            if ns[2] == s[2] and abs(ns[0] - s[0]) + abs(ns[1] - s[1]) == 2:
                mid = (s[0] + DX[s[2]], s[1] + DY[s[2]])
                if not out or out[-1] != mid:
                    out.append(mid)
    return out


def compute_corridor(S, G, walkable, adjacency, L_opt) -> tuple[set[tuple[int, int]], set]:
    """Returns (corridor_cells, corridor_states). corridor_cells include transit/mid cells."""
    dist_S, _ = forward_state_bfs(S, walkable, adjacency)
    dist_G = reverse_state_bfs(G, walkable, adjacency)
    state_corridor = {
        s for s in dist_S
        if s in dist_G and dist_S[s] + dist_G[s] == L_opt
    }
    cells: set[tuple[int, int]] = set()
    for s in state_corridor:
        cells.add((s[0], s[1]))
        ns = (s[0] + 2 * DX[s[2]], s[1] + 2 * DY[s[2]], s[2])
        if ns in state_corridor and dist_S.get(ns) == dist_S[s] + 1:
            cells.add((s[0] + DX[s[2]], s[1] + DY[s[2]]))
    return cells, state_corridor


def block_3x3(b: tuple[int, int]) -> set[tuple[int, int]]:
    cx, cy = b
    return {(cx + dx, cy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}


def grid_iou(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / union) if union > 0 else 0.0


# ============== §B v1 algorithm ==============

@dataclass
class GenResult:
    code: str
    L_opt: int = 0
    L_demo: int = 0
    iou: float = 0.0
    fov_iou: float = -1.0  # -1 = not computed
    barriers: list = field(default_factory=list)
    demo_path: list = field(default_factory=list)
    corridor_cells: set = field(default_factory=set)        # original corridor only (for grid-IoU)
    cumulative_corridor: set = field(default_factory=set)   # union of corridors at each barrier insertion (for viz)
    corridor_states: set = field(default_factory=set)
    demo_cells: set = field(default_factory=set)
    demo_cells_ordered: list = field(default_factory=list)
    waypoints: list = field(default_factory=list)  # for waypoint methods: list of (x, y, yaw)


def _seed_for(scene_id: str, S, G) -> int:
    s = f"{scene_id}|{S[0]},{S[1]},{S[2]}|{G[0]},{G[1]},{G[2]}"
    return abs(hash(s)) & 0x7FFFFFFF


def _too_close(b: tuple[int, int], anchor: tuple[int, int, int]) -> bool:
    """True iff b is within Chebyshev distance 1 of anchor (= b sits in the 3x3 ring of anchor)."""
    return abs(b[0] - anchor[0]) <= 1 and abs(b[1] - anchor[1]) <= 1


def generate_demo(S, G, walkable, adjacency, scene: SceneData, scene_id: str,
                  fov_cache: dict) -> GenResult:
    # ----- Stage 1: pair eligibility -----
    dist_S0, _ = forward_state_bfs(S, walkable, adjacency)
    if G not in dist_S0:
        return GenResult(code="DISCONNECTED_INIT")
    L_opt = dist_S0[G]
    if not (L_OPT_RANGE[0] <= L_opt <= L_OPT_RANGE[1]):
        return GenResult(code="OUT_OF_RANGE", L_opt=L_opt)

    # ----- Stage 2: ORIGINAL corridor (fixed; used for grid-IoU & FOV-IoU) -----
    corridor_cells_orig, corridor_states_orig = compute_corridor(
        S, G, walkable, adjacency, L_opt)

    # Lazy: corridor FOV computed only when we reach the FOV check
    corridor_fov_cells: set | None = None

    # ----- Stage 3: iterative cut -----
    walkable_cur = set(walkable)
    barriers: list = []
    cumulative_corridor: set[tuple[int, int]] = set(corridor_cells_orig)
    rng = random.Random(_seed_for(scene_id, S, G))

    def make_result(code, L_demo=0, iou=0.0, fov_iou=-1.0,
                    demo_path=None, demo_cells=None) -> GenResult:
        return GenResult(
            code=code, L_opt=L_opt, L_demo=L_demo, iou=iou, fov_iou=fov_iou,
            barriers=barriers, demo_path=demo_path or [],
            corridor_cells=corridor_cells_orig,
            cumulative_corridor=cumulative_corridor,
            corridor_states=corridor_states_orig,
            demo_cells=demo_cells or set(),
            demo_cells_ordered=path_cells_ordered(demo_path) if demo_path else [],
        )

    for _ in range(MAX_BARRIERS):
        dist_S, parent_S = forward_state_bfs(S, walkable_cur, adjacency)
        if G not in dist_S:
            return make_result("DISCONNECTED")
        L_cur = dist_S[G]

        if L_cur > LEN_HI * L_opt:
            return make_result("OVERSHOT", L_demo=L_cur)

        # ----- Accept check (with multi-path retry, dedup) -----
        if LEN_LO * L_opt <= L_cur <= LEN_HI * L_opt:
            saw_grid_pass = False
            last_fail = None  # (demo_path, demo_cells, grid_iou, fov_iou)
            seen_paths: set = set()
            unique_tries = 0
            draws = 0

            while unique_tries < MAX_PATH_TRIES and draws < MAX_PATH_TRIES * 4:
                draws += 1
                if unique_tries == 0:
                    cur_parent = parent_S
                else:
                    retry_rng = random.Random(
                        _seed_for(scene_id, S, G) ^ (1000 + draws))
                    _, cur_parent = forward_state_bfs(
                        S, walkable_cur, adjacency, rng=retry_rng)
                demo_path = reconstruct_path(G, cur_parent)
                key = tuple(demo_path)
                if key in seen_paths:
                    continue                       # duplicate; don't burn a try
                seen_paths.add(key)
                unique_tries += 1

                demo_cells = path_cells_full(demo_path)
                grid_iou_val = grid_iou(demo_cells, corridor_cells_orig)
                if grid_iou_val > IOU_THETA:
                    continue                       # try next unique path

                saw_grid_pass = True
                if corridor_fov_cells is None:
                    corridor_fov_cells = path_fov_cells(
                        list(corridor_states_orig), scene, fov_cache)
                demo_fov_cells = path_fov_cells(demo_path, scene, fov_cache)
                fov_iou_val = grid_iou(demo_fov_cells, corridor_fov_cells)

                if fov_iou_val >= FOV_IOU_LO:
                    return make_result("ACCEPT", L_demo=L_cur, iou=grid_iou_val,
                                       fov_iou=fov_iou_val,
                                       demo_path=demo_path, demo_cells=demo_cells)
                last_fail = (demo_path, demo_cells, grid_iou_val, fov_iou_val)

            if saw_grid_pass:
                # ≥1 unique path passed grid-IoU but all failed FOV → terminal
                dp, dc, gi, fi = last_fail
                return make_result("FOV_LOW", L_demo=L_cur, iou=gi, fov_iou=fi,
                                   demo_path=dp, demo_cells=dc)
            # all unique paths had grid-IoU > theta → fall through to add barrier

        # ----- Add barrier -----
        dist_G_cur = reverse_state_bfs(G, walkable_cur, adjacency)
        cur_corridor_states = {
            s for s in dist_S
            if s in dist_G_cur and dist_S[s] + dist_G_cur[s] == L_cur
        }
        # Update cumulative corridor for viz
        for s in cur_corridor_states:
            cumulative_corridor.add((s[0], s[1]))
            ns = (s[0] + 2 * DX[s[2]], s[1] + 2 * DY[s[2]], s[2])
            if ns in cur_corridor_states and dist_S.get(ns) == dist_S[s] + 1:
                cumulative_corridor.add((s[0] + DX[s[2]], s[1] + DY[s[2]]))

        # Candidates: corridor positions excluding 3x3 of S and G
        cur_corridor_pos = {
            (s[0], s[1]) for s in cur_corridor_states
            if not _too_close((s[0], s[1]), S) and not _too_close((s[0], s[1]), G)
        }
        if not cur_corridor_pos:
            return make_result("NO_CANDIDATE", L_demo=L_cur)

        candidates = list(cur_corridor_pos)
        rng.shuffle(candidates)

        added = False
        for b in candidates[:MAX_TRIES_PER_ROUND]:
            cells = block_3x3(b) & walkable_cur
            if not cells:
                continue
            test_walkable = walkable_cur - cells
            test_dist, _ = forward_state_bfs(S, test_walkable, adjacency)
            if G not in test_dist:
                continue
            new_L = test_dist[G]
            if new_L > LEN_HI * L_opt:
                continue
            walkable_cur = test_walkable
            barriers.append(cells)
            added = True
            break

        if not added:
            return make_result("ALL_TRIES_FAILED", L_demo=L_cur)

    return make_result("MAX_BARRIERS_EXHAUSTED")


# ============== Visualization ==============

SCALE = 12
PAD = 4


def render_overlay(scene: SceneData, result: GenResult, S, G, out_path: Path) -> None:
    w = int((scene.ix_max - scene.ix_min + 1 + 2 * PAD) * SCALE)
    h = int((scene.iy_max - scene.iy_min + 1 + 2 * PAD) * SCALE)
    # RGBA canvas so semi-transparent fills (corridor, banner) work cleanly on
    # this Pillow build; we save as RGB at the end.
    img = Image.new("RGBA", (w, h), (24, 24, 28, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    def cell_to_px_center(cx, cy):
        px = (cx - scene.ix_min + PAD) * SCALE + SCALE // 2
        py = (scene.iy_max - cy + PAD) * SCALE + SCALE // 2
        return px, py

    def cell_to_px_topleft(cx, cy):
        px = (cx - scene.ix_min + PAD) * SCALE
        py = (scene.iy_max - cy + PAD) * SCALE
        return px, py

    # walkable area (light gray)
    for cx, cy in scene.walkable:
        px, py = cell_to_px_topleft(cx, cy)
        draw.rectangle([px + 1, py + 1, px + SCALE - 2, py + SCALE - 2],
                       fill=(180, 180, 180))

    # corridor (cumulative across iterations) — single yellow shade
    for cx, cy in result.cumulative_corridor:
        px, py = cell_to_px_topleft(cx, cy)
        draw.rectangle([px + 1, py + 1, px + SCALE - 2, py + SCALE - 2],
                       fill=(255, 220, 50, 220))

    # barriers (magenta) — slightly inset so cell edges visible
    for barrier in result.barriers:
        for cx, cy in barrier:
            px, py = cell_to_px_topleft(cx, cy)
            draw.rectangle([px + 1, py + 1, px + SCALE - 2, py + SCALE - 2],
                           fill=(220, 60, 200))

    # demo path = thick blue polyline through ordered cells
    if result.demo_cells_ordered:
        pts = [cell_to_px_center(cx, cy) for cx, cy in result.demo_cells_ordered]
        if len(pts) >= 2:
            draw.line(pts, fill=(40, 100, 255), width=4, joint="curve")
        # small dots at each cell along the path for emphasis
        r = max(2, SCALE // 4)
        for px, py in pts:
            draw.ellipse([px - r, py - r, px + r, py + r],
                         fill=(40, 100, 255), outline=(255, 255, 255), width=1)

    # Waypoint markers (pink filled, thin outline) — drawn before S/G
    if result.waypoints:
        wp_r = max(SCALE // 2 - 1, 5)
        for wp_state in result.waypoints:
            cx, cy = wp_state[0], wp_state[1]
            px, py = cell_to_px_center(cx, cy)
            draw.ellipse([px - wp_r, py - wp_r, px + wp_r, py + wp_r],
                         fill=(255, 105, 180), outline=(120, 30, 80), width=1)

    # S (green) and G (red) — full-cell circles with outline
    sx, sy = cell_to_px_topleft(S[0], S[1])
    gx, gy = cell_to_px_topleft(G[0], G[1])
    draw.ellipse([sx - 1, sy - 1, sx + SCALE, sy + SCALE],
                 fill=(50, 220, 50), outline=(0, 80, 0), width=2)
    draw.ellipse([gx - 1, gy - 1, gx + SCALE, gy + SCALE],
                 fill=(240, 50, 50), outline=(80, 0, 0), width=2)

    # caption banner
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    fov_str = f" FOV-IoU={result.fov_iou:.2f}" if result.fov_iou >= 0 else ""
    cap = (
        f"{result.code} | L_opt={result.L_opt} L_demo={result.L_demo} "
        f"grid-IoU={result.iou:.2f}{fov_str} #b={len(result.barriers)}"
    )
    draw.rectangle([0, 0, w, 22], fill=(0, 0, 0, 220))
    draw.text((6, 4), cap, fill=(255, 255, 255), font=font)

    img.convert("RGB").save(out_path)


# ============== Pair selection ==============

def select_candidate_pairs(pairs: list[dict], cap: int, seed: int) -> list[dict]:
    """Round-robin sample up to `cap` eligible pairs across L buckets."""
    eligible = [p for p in pairs if L_OPT_RANGE[0] <= p["len"] <= L_OPT_RANGE[1]]
    if not eligible:
        return []
    buckets: dict[int, list[dict]] = {}
    for p in eligible:
        buckets.setdefault(p["len"], []).append(p)
    rng = random.Random(seed)
    for L in buckets:
        rng.shuffle(buckets[L])
    out: list[dict] = []
    L_keys = sorted(buckets)
    while len(out) < cap and L_keys:
        for L in list(L_keys):
            if len(out) >= cap:
                break
            if not buckets[L]:
                L_keys.remove(L)
                continue
            out.append(buckets[L].pop())
    return out


def select_stats_pairs(pairs: list[dict], cap: int, seed: int) -> list[dict]:
    eligible = [p for p in pairs if L_OPT_RANGE[0] <= p["len"] <= L_OPT_RANGE[1]]
    if len(eligible) <= cap:
        return eligible
    rng = random.Random(seed)
    return rng.sample(eligible, cap)


# ============== HTML build ==============

CODE_ORDER = [
    "ACCEPT",
    "MAX_BARRIERS_EXHAUSTED",
    "ALL_TRIES_FAILED",
    "OVERSHOT",
    "NO_CANDIDATE",
    "DISCONNECTED",
    "DISCONNECTED_INIT",
    "OUT_OF_RANGE",
]


def code_table_html(codes: dict[str, int]) -> str:
    total = sum(codes.values()) or 1
    parts = []
    for code in CODE_ORDER:
        if code not in codes:
            continue
        n = codes[code]
        pct = 100 * n / total
        color = "#2ecc71" if code == "ACCEPT" else "#777"
        parts.append(f"<span style='color:{color}'><b>{code}</b>: {n} ({pct:.1f}%)</span>")
    return "&nbsp; · &nbsp;".join(parts)


def build_html(sections, overall_codes, all_fov_iou) -> str:
    out = ['''<!DOCTYPE html><html><head>
<meta charset="utf-8">
<title>Novel Path Demo Generation — v1 Visualization</title>
<style>
body{font-family:sans-serif;padding:20px;max-width:1500px;margin:0 auto;color:#333}
h1{color:#2c3e50}
h2{color:#34495e;font-size:18px;margin-top:24px}
img{max-width:100%;border:1px solid #ddd;border-radius:4px;margin:0}
.section{background:#fafafa;border-radius:8px;padding:14px;margin-bottom:16px;border:1px solid #eee}
.note{background:#f0f4f8;border-left:3px solid #89CFF0;padding:8px 12px;margin:12px 0;font-size:13px;color:#444}
.config{font-family:monospace;font-size:12px;color:#666;background:#f4f4f4;padding:8px;border-radius:4px;margin:8px 0}
.codes{font-size:13px;color:#444;margin:6px 0;line-height:1.7}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:10px;margin-top:8px}
.tile{background:white;border:1px solid #ddd;border-radius:4px;padding:6px}
.cap{font-family:monospace;font-size:11px;color:#444;margin-top:4px;line-height:1.4}
.legend{font-size:13px;color:#444;line-height:1.6}
</style></head><body>
<h1>Novel Path Demo Generation — v1 Visualization</h1>
<div class="note">
<b>§B v1</b> (see <code>tracker_demo_gen.md</code>): iterative-cut barrier on shortest-path corridor.
Accept iff <code>L_demo ∈ [1.5L<sub>opt</sub>, 1.75L<sub>opt</sub>]</code> AND
<code>grid-IoU(demo, corridor) ≤ 0.7</code>.
</div>
<div class="config">
BARRIER_SIZE = 3×3 walkable cells (0.75×0.75m) &nbsp;|&nbsp;
LEN_LO=1.5  LEN_HI=1.75 &nbsp;|&nbsp;
IOU_THETA=0.7 &nbsp;|&nbsp;
L_OPT∈[6, 12] &nbsp;|&nbsp;
MAX_BARRIERS=3 &nbsp;|&nbsp;
MAX_TRIES_PER_ROUND=20
</div>
<div class="legend">
<b><a href="simulation.html">→ See agent-perspective demo simulation (rendered first-person keyframes + system prompt)</a></b><br>
Legend: &nbsp; <b style='color:#888'>▣ walkable</b> (gray) &nbsp;|&nbsp;
<b style='color:#cca800'>▣ corridor</b> (yellow; union of original L_opt corridor + each round's corridor at barrier-insertion) &nbsp;|&nbsp;
<b style='color:#c83cc8'>▣ barrier</b> (magenta, 3×3 block) &nbsp;|&nbsp;
<b style='color:#2864ff'>━ demo path</b> (blue line) &nbsp;|&nbsp;
<b style='color:#1a8a1a'>● Start</b> (green) &nbsp;|&nbsp;
<b style='color:#c01010'>● Goal</b> (red) &nbsp;·&nbsp;
<i>only ACCEPT cases shown · grid-IoU and FOV-IoU computed vs ORIGINAL corridor</i>
</div>
''']

    # FOV-IoU histogram up top (deciding θ_fov_lo)
    if all_fov_iou:
        n_total = sum(len(v) for v in all_fov_iou.values())
        all_vals = [v for vs in all_fov_iou.values() for v in vs]
        mean_v = sum(all_vals) / max(len(all_vals), 1)
        sv = sorted(all_vals)
        med = sv[len(sv) // 2] if sv else 0
        out.append('<div class="section">')
        out.append('<h2>FOV-IoU(demo path FOV, corridor FOV) — distribution</h2>')
        out.append(f'<div class="codes">n={n_total} ACCEPT pairs &nbsp;·&nbsp; '
                   f'mean={mean_v:.2f} &nbsp;·&nbsp; median={med:.2f} &nbsp;·&nbsp; '
                   f'min={min(all_vals):.2f} &nbsp;·&nbsp; max={max(all_vals):.2f}</div>')
        out.append('<img src="fov_iou_distribution.png">')
        out.append('<div class="codes">FOV cells = binarized <code>weighted_visible_cells</code> '
                   '(3D ray cast, 90°×90° FOV, camera_height=1.6m, no distance weight)</div>')
        out.append('</div>')

    out.append('<div class="section"><h2>Overall reject-code distribution (stats sample of all 6 scenes)</h2>')
    out.append(f'<div class="codes">{code_table_html(overall_codes)}</div></div>')

    for dataset, scene_label, scene_id, all_codes, rendered in sections:
        out.append('<div class="section">')
        out.append(f'<h2>{dataset} / {scene_label}</h2>')
        n_eligible = sum(all_codes.values())
        out.append(f'<div class="codes">stats over {n_eligible} eligible pairs (capped at {STATS_CAP}):<br>')
        out.append(f'{code_table_html(all_codes)}</div>')
        out.append('<div class="grid">')
        for png_name, res, S, G in rendered:
            out.append('<div class="tile">')
            out.append(f'<img src="{scene_id}/{png_name}">')
            out.append('<div class="cap">')
            out.append(f'S=({S[0]},{S[1]},yaw={S[2]}) → G=({G[0]},{G[1]},yaw={G[2]})<br>')
            fov_str = f'FOV-IoU={res.fov_iou:.2f}' if res.fov_iou >= 0 else ''
            out.append(
                f'{res.code} &nbsp; L_opt={res.L_opt} &nbsp; L_demo={res.L_demo} &nbsp; '
                f'grid-IoU={res.iou:.2f} &nbsp; {fov_str} &nbsp; #barriers={len(res.barriers)}'
            )
            out.append('</div></div>')
        out.append('</div></div>')

    out.append('</body></html>')
    return "\n".join(out)


# ============== Main ==============

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sections = []
    overall_codes: dict[str, int] = {}
    all_fov_iou: dict[str, list[float]] = {}

    for dataset, scene_label, scene_dir_str in DATASETS:
        scene_dir = Path(scene_dir_str)
        if not scene_dir.exists():
            print(f"  SKIP missing: {scene_dir}")
            continue

        scene_id = f"{dataset}__{scene_label}"
        scene_out = OUTPUT_DIR / scene_id
        scene_out.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        print(f"\n=== {dataset} / {scene_label} ===")
        scene = load_scene(scene_dir)
        print(f"  walkable={len(scene.walkable)} cells, total pairs={len(scene.pairs)}")

        # Stats — generate_demo now does inline FOV check too
        fov_cache = load_fov_cache(scene_id)
        stats_seed = abs(hash(scene_id)) & 0x7FFFFFFF
        stats_pairs = select_stats_pairs(scene.pairs, STATS_CAP, stats_seed)
        all_codes: dict[str, int] = {}
        accept_fov_iou_stats: list[float] = []
        for p in stats_pairs:
            S = tuple(p["init"])
            G = tuple(p["goal"])
            res = generate_demo(S, G, scene.walkable, scene.adjacency, scene, scene_id, fov_cache)
            all_codes[res.code] = all_codes.get(res.code, 0) + 1
            overall_codes[res.code] = overall_codes.get(res.code, 0) + 1
            if res.code == "ACCEPT":
                accept_fov_iou_stats.append(res.fov_iou)
        accept_n = all_codes.get("ACCEPT", 0)
        accept_pct = 100 * accept_n / max(len(stats_pairs), 1)
        print(f"  stats: {len(stats_pairs)} eligible, ACCEPT={accept_n} ({accept_pct:.1f}%)")

        # Sampled renders — keep ACCEPT only
        candidates = select_candidate_pairs(scene.pairs,
                                            cap=SAMPLES_PER_SCENE * 8,
                                            seed=stats_seed + 1)
        rendered = []
        for p in candidates:
            if len(rendered) >= SAMPLES_PER_SCENE:
                break
            S = tuple(p["init"])
            G = tuple(p["goal"])
            res = generate_demo(S, G, scene.walkable, scene.adjacency, scene, scene_id, fov_cache)
            if res.code != "ACCEPT":
                continue
            j = len(rendered)
            png_name = f"pair_{j:02d}_L{res.L_opt:02d}.png"
            render_overlay(scene, res, S, G, scene_out / png_name)
            rendered.append((png_name, res, S, G))

        save_fov_cache(scene_id, fov_cache)
        print(f"  rendered {len(rendered)} ACCEPT (searched {len(candidates)}; "
              f"FOV cache size={len(fov_cache)})")
        # Histogram uses accept_fov_iou_stats from the broader stats sample
        all_fov_iou.setdefault(scene_id, []).extend(accept_fov_iou_stats)

        sections.append((dataset, scene_label, scene_id, all_codes, rendered))
        print(f"  scene done in {time.time() - t0:.1f}s")

    render_fov_histogram(all_fov_iou, OUTPUT_DIR / "fov_iou_distribution.png")
    html = build_html(sections, overall_codes, all_fov_iou)
    (OUTPUT_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"\nDONE. {OUTPUT_DIR / 'index.html'}")
    print(f"URL:  http://localhost:8889/jingwen/Data/novel_path_demo_viz/index.html")


def render_fov_histogram(all_fov_iou: dict, out_path: Path) -> None:
    """Stacked histogram of FOV-IoU per scene (PIL-based, simple bars)."""
    if not all_fov_iou:
        return
    bins = 20
    width, height = 900, 360
    pad_l, pad_b, pad_t, pad_r = 60, 40, 30, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_b - pad_t

    palette = [
        (52, 152, 219), (231, 76, 60), (46, 204, 113), (241, 196, 15),
        (155, 89, 182), (52, 73, 94),
    ]
    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
        font_b = font

    # Bin counts per scene
    bin_edges = [i / bins for i in range(bins + 1)]
    counts: dict[str, list[int]] = {sid: [0] * bins for sid in all_fov_iou}
    for sid, vals in all_fov_iou.items():
        for v in vals:
            b = min(int(v * bins), bins - 1)
            counts[sid][b] += 1
    total_per_bin = [sum(counts[sid][b] for sid in counts) for b in range(bins)]
    max_count = max(total_per_bin) if total_per_bin else 1

    # Y axis ticks
    for ti in range(5):
        y_val = max_count * ti / 4
        y = pad_t + plot_h - int(plot_h * ti / 4)
        draw.line([pad_l - 4, y, pad_l + plot_w, y], fill=(220, 220, 220))
        draw.text((6, y - 6), f"{int(y_val)}", fill=(80, 80, 80), font=font)

    # Stacked bars
    bar_w = plot_w / bins
    for b in range(bins):
        x0 = pad_l + b * bar_w
        cum = 0
        for ci, sid in enumerate(sorted(all_fov_iou)):
            c = counts[sid][b]
            if c == 0:
                continue
            h_pix = int(plot_h * c / max(max_count, 1))
            y0 = pad_t + plot_h - int(plot_h * cum / max(max_count, 1)) - h_pix
            y1 = pad_t + plot_h - int(plot_h * cum / max(max_count, 1))
            draw.rectangle([x0 + 1, y0, x0 + bar_w - 1, y1],
                           fill=palette[ci % len(palette)])
            cum += c

    # X axis ticks
    for ti in range(0, bins + 1, 4):
        x = pad_l + int(plot_w * ti / bins)
        draw.line([x, pad_t + plot_h, x, pad_t + plot_h + 4], fill=(120, 120, 120))
        draw.text((x - 8, pad_t + plot_h + 6), f"{ti / bins:.1f}",
                  fill=(80, 80, 80), font=font)

    # Title
    n_total = sum(len(v) for v in all_fov_iou.values())
    draw.text((pad_l, 6), f"FOV-IoU(demo, corridor) — {n_total} ACCEPT pairs",
              fill=(40, 40, 40), font=font_b)

    # Legend (upper right)
    lx = pad_l + plot_w - 240
    ly = pad_t + 6
    for ci, sid in enumerate(sorted(all_fov_iou)):
        n = len(all_fov_iou[sid])
        mean_v = sum(all_fov_iou[sid]) / max(n, 1)
        draw.rectangle([lx, ly, lx + 10, ly + 10],
                       fill=palette[ci % len(palette)])
        label = f"{sid.split('__')[-1]} (n={n}, μ={mean_v:.2f})"
        draw.text((lx + 14, ly - 1), label, fill=(60, 60, 60), font=font)
        ly += 13

    img.save(out_path)


if __name__ == "__main__":
    main()
