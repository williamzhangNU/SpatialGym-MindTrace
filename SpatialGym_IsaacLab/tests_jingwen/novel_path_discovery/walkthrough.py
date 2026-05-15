"""Render a step-by-step walkthrough of demo path generation for ONE example pair.

Picks a multi-barrier ACCEPT case from kujiale_0003 (visually clear) and emits
one PNG per algorithm stage:
  step_00_blank.png            walkable + S + G
  step_01_corridor.png         + original optimal corridor (yellow)
  step_02_barrier1.png         + 1st barrier (magenta)
  step_03_new_corridor.png     + post-barrier-1 corridor (orange)
  step_04_barrier2.png         + 2nd barrier (magenta)
  step_05_demo.png             + final demo path (blue line)  — ACCEPT

Run:
    /root/miniconda3/envs/spatial_gym/bin/python \\
        /home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/tests_jingwen/novel_path_discovery/walkthrough.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (
    DX, DY, IOU_THETA, FOV_IOU_LO, LEN_LO, LEN_HI, MAX_BARRIERS,
    MAX_TRIES_PER_ROUND, MAX_PATH_TRIES,
    block_3x3, compute_corridor, forward_state_bfs, grid_iou, load_fov_cache,
    load_scene, path_cells_full, path_cells_ordered, path_fov_cells,
    reconstruct_path, reverse_state_bfs, _seed_for, _too_close,
    select_candidate_pairs, SceneData, GenResult,
)

# ── Config ─────────────────────────────────────────────────────────────────
SCENE_DIR = Path("/home/user/jingwen/Data/test_subset/interioragent/kujiale_0003")
SCENE_ID = "interioragent__kujiale_0003"
OUT_DIR = Path("/home/user/jingwen/Data/novel_path_demo_viz/walkthrough")

SCALE = 14
PAD = 4
TARGET_BARRIERS = 2  # find an accept case with this many barriers
TARGET_L_OPT_MIN = 10  # also require L_opt ≥ this for clearer corridor visualization


# ── Render helpers ──────────────────────────────────────────────────────────
def make_canvas(scene: SceneData):
    w = (scene.ix_max - scene.ix_min + 1 + 2 * PAD) * SCALE
    h = (scene.iy_max - scene.iy_min + 1 + 2 * PAD) * SCALE
    img = Image.new("RGB", (w, h), (24, 24, 28))
    return img, ImageDraw.Draw(img, "RGBA")


def cell_topleft(cx, cy, scene: SceneData):
    px = (cx - scene.ix_min + PAD) * SCALE
    py = (scene.iy_max - cy + PAD) * SCALE
    return px, py


def cell_center(cx, cy, scene: SceneData):
    px, py = cell_topleft(cx, cy, scene)
    return px + SCALE // 2, py + SCALE // 2


def draw_walkable(draw, scene):
    for cx, cy in scene.walkable:
        px, py = cell_topleft(cx, cy, scene)
        draw.rectangle([px + 1, py + 1, px + SCALE - 2, py + SCALE - 2],
                       fill=(180, 180, 180))


def draw_corridor(draw, cells, scene, color=(255, 220, 50, 220)):
    for cx, cy in cells:
        px, py = cell_topleft(cx, cy, scene)
        draw.rectangle([px + 1, py + 1, px + SCALE - 2, py + SCALE - 2], fill=color)


def draw_barrier(draw, barrier_cells, scene, color=(220, 60, 200)):
    for cx, cy in barrier_cells:
        px, py = cell_topleft(cx, cy, scene)
        draw.rectangle([px + 1, py + 1, px + SCALE - 2, py + SCALE - 2], fill=color)


def draw_demo_polyline(draw, demo_cells_ordered, scene, color=(40, 100, 255)):
    if len(demo_cells_ordered) < 2:
        return
    pts = [cell_center(cx, cy, scene) for cx, cy in demo_cells_ordered]
    draw.line(pts, fill=color, width=4, joint="curve")
    r = max(2, SCALE // 4)
    for px, py in pts:
        draw.ellipse([px - r, py - r, px + r, py + r],
                     fill=color, outline=(255, 255, 255), width=1)


def draw_sg(draw, S, G, scene):
    sx, sy = cell_topleft(S[0], S[1], scene)
    gx, gy = cell_topleft(G[0], G[1], scene)
    draw.ellipse([sx - 1, sy - 1, sx + SCALE, sy + SCALE],
                 fill=(50, 220, 50), outline=(0, 80, 0), width=2)
    draw.ellipse([gx - 1, gy - 1, gx + SCALE, gy + SCALE],
                 fill=(240, 50, 50), outline=(80, 0, 0), width=2)


def draw_caption(img, draw, title: str, subtitle: str = ""):
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except OSError:
        font = font_sm = ImageFont.load_default()
    h_banner = 38 if subtitle else 24
    draw.rectangle([0, 0, img.size[0], h_banner], fill=(0, 0, 0, 230))
    draw.text((8, 4), title, fill=(255, 255, 255), font=font)
    if subtitle:
        draw.text((8, 22), subtitle, fill=(200, 200, 200), font=font_sm)


# ── Find a good example pair ───────────────────────────────────────────────
def find_example(scene: SceneData, fov_cache: dict):
    """Find an ACCEPT pair with TARGET_BARRIERS barriers."""
    candidates = select_candidate_pairs(
        scene.pairs, cap=400,
        seed=(abs(hash(SCENE_ID)) & 0x7FFFFFFF) + 999,
    )
    for p in candidates:
        if p["len"] < TARGET_L_OPT_MIN:
            continue
        S = tuple(p["init"])
        G = tuple(p["goal"])
        # Quick re-run of algorithm with side-channel logging
        result, trace = run_with_trace(S, G, scene, fov_cache)
        if result.code == "ACCEPT" and len(result.barriers) == TARGET_BARRIERS:
            return S, G, result, trace
    raise RuntimeError(f"No ACCEPT case with {TARGET_BARRIERS} barriers + L_opt≥{TARGET_L_OPT_MIN} found")


# ── Algorithm with per-step trace ──────────────────────────────────────────
def run_with_trace(S, G, scene: SceneData, fov_cache: dict):
    """Same as generate_demo but records (corridor_at_each_round, barrier_added)."""
    walkable = scene.walkable
    adjacency = scene.adjacency

    dist0, _ = forward_state_bfs(S, walkable, adjacency)
    if G not in dist0:
        return GenResult(code="DISCONNECTED_INIT"), []
    L_opt = dist0[G]
    if not (6 <= L_opt <= 12):
        return GenResult(code="OUT_OF_RANGE", L_opt=L_opt), []

    corridor_orig_cells, corridor_orig_states = compute_corridor(
        S, G, walkable, adjacency, L_opt)
    corridor_fov_cells = None

    walkable_cur = set(walkable)
    barriers = []
    cumulative_corridor = set(corridor_orig_cells)
    rng = random.Random(_seed_for(SCENE_ID, S, G))

    # trace events: ("corridor", cells, L_cur) | ("barrier", cells, new_L) | ("accept", demo_path, ...)
    trace: list = []
    trace.append(("orig_corridor", set(corridor_orig_cells), L_opt))

    for round_i in range(MAX_BARRIERS):
        dist_S, parent_S = forward_state_bfs(S, walkable_cur, adjacency)
        if G not in dist_S:
            return GenResult(code="DISCONNECTED", L_opt=L_opt, barriers=barriers), trace
        L_cur = dist_S[G]
        if L_cur > LEN_HI * L_opt:
            return GenResult(code="OVERSHOT", L_opt=L_opt, L_demo=L_cur, barriers=barriers), trace

        if LEN_LO * L_opt <= L_cur <= LEN_HI * L_opt:
            seen = set()
            saw_grid_pass = False
            unique_tries = 0
            draws = 0
            while unique_tries < MAX_PATH_TRIES and draws < 4 * MAX_PATH_TRIES:
                draws += 1
                if unique_tries == 0:
                    cur_parent = parent_S
                else:
                    rrng = random.Random(_seed_for(SCENE_ID, S, G) ^ (1000 + draws))
                    _, cur_parent = forward_state_bfs(S, walkable_cur, adjacency, rng=rrng)
                demo_path = reconstruct_path(G, cur_parent)
                key = tuple(demo_path)
                if key in seen:
                    continue
                seen.add(key)
                unique_tries += 1
                demo_cells = path_cells_full(demo_path)
                gi = grid_iou(demo_cells, corridor_orig_cells)
                if gi > IOU_THETA:
                    continue
                saw_grid_pass = True
                if corridor_fov_cells is None:
                    corridor_fov_cells = path_fov_cells(
                        list(corridor_orig_states), scene, fov_cache)
                demo_fov = path_fov_cells(demo_path, scene, fov_cache)
                fi = grid_iou(demo_fov, corridor_fov_cells)
                if fi >= FOV_IOU_LO:
                    res = GenResult(
                        code="ACCEPT", L_opt=L_opt, L_demo=L_cur, iou=gi, fov_iou=fi,
                        barriers=barriers, demo_path=demo_path,
                        corridor_cells=corridor_orig_cells,
                        cumulative_corridor=cumulative_corridor,
                        corridor_states=corridor_orig_states,
                        demo_cells=demo_cells,
                        demo_cells_ordered=path_cells_ordered(demo_path),
                    )
                    trace.append(("accept", demo_path, L_cur, gi, fi))
                    return res, trace
            if saw_grid_pass:
                return GenResult(code="FOV_LOW", L_opt=L_opt, L_demo=L_cur), trace

        # add barrier
        dist_G_cur = reverse_state_bfs(G, walkable_cur, adjacency)
        cur_corridor_states = {
            s for s in dist_S
            if s in dist_G_cur and dist_S[s] + dist_G_cur[s] == L_cur
        }
        for s in cur_corridor_states:
            cumulative_corridor.add((s[0], s[1]))
            ns = (s[0] + 2 * DX[s[2]], s[1] + 2 * DY[s[2]], s[2])
            if ns in cur_corridor_states and dist_S.get(ns) == dist_S[s] + 1:
                cumulative_corridor.add((s[0] + DX[s[2]], s[1] + DY[s[2]]))
        cur_corridor_pos = {(s[0], s[1]) for s in cur_corridor_states
                            if not _too_close((s[0], s[1]), S)
                            and not _too_close((s[0], s[1]), G)}
        if not cur_corridor_pos:
            return GenResult(code="NO_CANDIDATE", L_opt=L_opt, barriers=barriers), trace

        # log this round's corridor (cells form, not just states)
        cur_corridor_cells = set()
        for s in cur_corridor_states:
            cur_corridor_cells.add((s[0], s[1]))
            ns = (s[0] + 2 * DX[s[2]], s[1] + 2 * DY[s[2]], s[2])
            if ns in cur_corridor_states and dist_S.get(ns) == dist_S[s] + 1:
                cur_corridor_cells.add((s[0] + DX[s[2]], s[1] + DY[s[2]]))
        if round_i > 0:  # round 0 corridor = original (already logged)
            trace.append(("cur_corridor", cur_corridor_cells, L_cur, round_i))

        candidates = list(cur_corridor_pos)
        rng.shuffle(candidates)
        added = False
        for b in candidates[:MAX_TRIES_PER_ROUND]:
            cells = block_3x3(b) & walkable_cur
            if not cells:
                continue
            test_walkable = walkable_cur - cells
            tdist, _ = forward_state_bfs(S, test_walkable, adjacency)
            if G not in tdist:
                continue
            new_L = tdist[G]
            if new_L > LEN_HI * L_opt:
                continue
            walkable_cur = test_walkable
            barriers.append(cells)
            trace.append(("barrier", cells, new_L, round_i, b))
            added = True
            break
        if not added:
            return GenResult(code="ALL_TRIES_FAILED", L_opt=L_opt, barriers=barriers), trace

    return GenResult(code="MAX_BARRIERS_EXHAUSTED", L_opt=L_opt, barriers=barriers), trace


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scene = load_scene(SCENE_DIR)
    fov_cache = load_fov_cache(SCENE_ID)

    print(f"Searching for {TARGET_BARRIERS}-barrier ACCEPT case in {SCENE_ID}...")
    S, G, result, trace = find_example(scene, fov_cache)
    print(f"Found: S={S} G={G} L_opt={result.L_opt} L_demo={result.L_demo} "
          f"#barriers={len(result.barriers)} grid-IoU={result.iou:.2f} FOV-IoU={result.fov_iou:.2f}")

    barriers_so_far: list = []
    step = 0

    # Step 0: blank walkable + S/G
    img, draw = make_canvas(scene)
    draw_walkable(draw, scene)
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 0  ·  Blank walkable grid",
                 f"S=({S[0]},{S[1]},yaw={S[2]})   G=({G[0]},{G[1]},yaw={G[2]})")
    img.save(OUT_DIR / f"step_{step:02d}_blank.png"); step += 1

    # Step 1: + original corridor
    orig_corridor = next(t for t in trace if t[0] == "orig_corridor")[1]
    img, draw = make_canvas(scene)
    draw_walkable(draw, scene)
    draw_corridor(draw, orig_corridor, scene)
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 1  ·  Original optimal corridor (yellow)",
                 f"L_opt = {result.L_opt} steps   ·   {len(orig_corridor)} cells")
    img.save(OUT_DIR / f"step_{step:02d}_corridor.png"); step += 1

    barrier_events = [t for t in trace if t[0] == "barrier"]
    cur_corridor_events = [t for t in trace if t[0] == "cur_corridor"]

    # Round 0 barrier
    for round_i, ev in enumerate(barrier_events):
        _, barrier_cells, new_L, round_idx, center = ev
        barriers_so_far.append(barrier_cells)
        # snapshot: + new barrier
        img, draw = make_canvas(scene)
        draw_walkable(draw, scene)
        # show original corridor faded, plus all corridors visited so far
        draw_corridor(draw, orig_corridor, scene, color=(255, 220, 50, 220))
        for ev_c in cur_corridor_events[:round_i]:
            draw_corridor(draw, ev_c[1], scene, color=(255, 220, 50, 220))
        for b in barriers_so_far:
            draw_barrier(draw, b, scene)
        draw_sg(draw, S, G, scene)
        draw_caption(
            img, draw,
            f"Step {step}  ·  Place barrier #{round_i + 1} (magenta, 3×3)",
            f"center=({center[0]}, {center[1]})   "
            f"new shortest L_cur = {new_L} (was {trace[0][2] if round_i == 0 else cur_corridor_events[round_i - 1][2]})"
        )
        img.save(OUT_DIR / f"step_{step:02d}_barrier{round_i + 1}.png"); step += 1

        # If a NEXT cur_corridor was logged, snapshot the new corridor (after this barrier)
        if round_i < len(cur_corridor_events):
            ev_nc = cur_corridor_events[round_i]
            _, nc_cells, nc_L, nc_round = ev_nc
            img, draw = make_canvas(scene)
            draw_walkable(draw, scene)
            # Show original corridor + extended (cumulative)
            draw_corridor(draw, orig_corridor, scene, color=(255, 220, 50, 220))
            for ev_c in cur_corridor_events[:round_i + 1]:
                draw_corridor(draw, ev_c[1], scene, color=(255, 165, 50, 200))
            for b in barriers_so_far:
                draw_barrier(draw, b, scene)
            draw_sg(draw, S, G, scene)
            draw_caption(
                img, draw,
                f"Step {step}  ·  Recompute optimal corridor on barrier-modified graph (orange)",
                f"new L_cur = {nc_L}   ·   length still < 1.5·L_opt = {1.5 * result.L_opt} → must add another barrier"
            )
            img.save(OUT_DIR / f"step_{step:02d}_new_corridor_round{round_i + 1}.png"); step += 1

    # Final step: ACCEPT — show demo path
    img, draw = make_canvas(scene)
    draw_walkable(draw, scene)
    draw_corridor(draw, orig_corridor, scene, color=(255, 220, 50, 220))
    for ev_c in cur_corridor_events:
        draw_corridor(draw, ev_c[1], scene, color=(255, 165, 50, 180))
    for b in barriers_so_far:
        draw_barrier(draw, b, scene)
    draw_demo_polyline(draw, result.demo_cells_ordered, scene)
    draw_sg(draw, S, G, scene)
    ratio = result.L_demo / result.L_opt
    draw_caption(
        img, draw,
        f"Step {step}  ·  ACCEPT — demo path found (blue)",
        f"L_demo = {result.L_demo} ({ratio:.2f}·L_opt) ∈ [1.5L, 1.75L] ✓   "
        f"grid-IoU = {result.iou:.2f} ≤ 0.7 ✓   FOV-IoU = {result.fov_iou:.2f} ≥ 0.7 ✓"
    )
    img.save(OUT_DIR / f"step_{step:02d}_accept.png")

    # Save metadata
    meta = {
        "scene_id": SCENE_ID,
        "S": list(S), "G": list(G),
        "L_opt": result.L_opt, "L_demo": result.L_demo,
        "ratio": round(ratio, 3),
        "grid_iou": round(float(result.iou), 3),
        "fov_iou": round(float(result.fov_iou), 3),
        "n_barriers": len(result.barriers),
        "n_keyframes_estimate": len(set(result.demo_cells_ordered)) // 2,
        "steps_total": step + 1,
    }
    (OUT_DIR / "walkthrough_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nWrote {step + 1} PNGs + walkthrough_meta.json to {OUT_DIR}")
    print(f"\nMetadata: {json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()
