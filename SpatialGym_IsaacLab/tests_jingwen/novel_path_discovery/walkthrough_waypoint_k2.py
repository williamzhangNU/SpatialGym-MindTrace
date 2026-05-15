"""Step-by-step walkthrough for Waypoint k=2 demo generation.

Emits one PNG per algorithm stage so we can drop them in a slide deck:
  step_00_blank.png       walkable + S + G
  step_01_corridor.png    + original optimal corridor (yellow)
  step_02_w1.png          + first waypoint w1 (pink) — the "off-corridor anchor"
  step_03_w2.png          + second waypoint w2 (pink) — adds a 2nd anchor
  step_04_demo.png        + final demo polyline (blue) routing S → w1 → w2 → G

Pair selection: pick the first ACCEPT pair across the demo-compare scene list
with L_opt ≥ TARGET_L_OPT_MIN; w1 and w2 must be visually distinct from S/G.

Run:
    python3 walkthrough_waypoint_k2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from compare_methods import generate_demo_2waypoint  # noqa: E402
from visualize_demo_paths import (   # noqa: E402
    L_OPT_RANGE, compute_corridor, forward_state_bfs, load_fov_cache,
    load_scene, select_candidate_pairs, SceneData,
)
from walkthrough import (  # noqa: E402
    SCALE, PAD, make_canvas, cell_center, draw_walkable, draw_corridor,
    draw_demo_polyline, draw_sg, draw_caption,
)

OUT_DIR = Path("/home/user/jingwen/Data/novel_path_demo_viz/walkthrough_waypoint_k2")
SCENE_DIR = Path("/home/user/jingwen/Data/test_subset/interioragent/kujiale_0003")
SCENE_ID = "interioragent__kujiale_0003"
TARGET_L_OPT_MIN = 10


def draw_waypoint(draw, wp_state, scene: SceneData, label: str | None = None):
    """Pink dot for one waypoint, matching the demo-compare overlay style."""
    cx, cy = wp_state[0], wp_state[1]
    px, py = cell_center(cx, cy, scene)
    r = max(SCALE // 2 - 1, 5)
    draw.ellipse([px - r, py - r, px + r, py + r],
                 fill=(255, 105, 180), outline=(120, 30, 80), width=1)
    if label:
        # Tiny label rendered just to the upper-right of the dot (legend purpose only)
        draw.text((px + r + 2, py - r - 4), label, fill=(40, 20, 30))


def find_example(scene: SceneData, fov_cache: dict):
    """Find first ACCEPT pair where w1 and w2 are distinct from S/G + each other."""
    candidates = select_candidate_pairs(
        scene.pairs, cap=400,
        seed=(abs(hash(SCENE_ID)) & 0x7FFFFFFF) + 1234,
    )
    for p in candidates:
        if not (TARGET_L_OPT_MIN <= p["len"] <= L_OPT_RANGE[1]):
            continue
        S = tuple(p["init"]); G = tuple(p["goal"])
        res = generate_demo_2waypoint(
            S, G, scene.walkable, scene.adjacency, scene, SCENE_ID, fov_cache,
            len_hi=1.75)
        if res.code != "ACCEPT":
            continue
        if len(res.waypoints) != 2:
            continue
        w1, w2 = res.waypoints
        # Visual distinctness: not the same cell, and not at S/G
        if (w1[0], w1[1]) == (w2[0], w2[1]):
            continue
        if (w1[0], w1[1]) in {(S[0], S[1]), (G[0], G[1])}:
            continue
        if (w2[0], w2[1]) in {(S[0], S[1]), (G[0], G[1])}:
            continue
        return S, G, res
    raise RuntimeError("No suitable 2-waypoint ACCEPT example found")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scene = load_scene(SCENE_DIR)
    fov_cache = load_fov_cache(SCENE_ID)
    S, G, res = find_example(scene, fov_cache)
    w1, w2 = res.waypoints
    print(f"Picked S={S} G={G} L_opt={res.L_opt} L_demo={res.L_demo} "
          f"w1={w1} w2={w2}  grid-IoU={res.iou:.2f}  FOV-IoU={res.fov_iou:.2f}")

    # Recompute corridor for visualization (compute_corridor returns cells+states)
    corridor_cells, _ = compute_corridor(
        S, G, scene.walkable, scene.adjacency, res.L_opt)

    def fresh(title: str, subtitle: str = ""):
        img, draw = make_canvas(scene)
        draw_walkable(draw, scene)
        return img, draw

    # step 00 — blank with S + G
    img, draw = fresh("Step 0 — initial S/G")
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 0 — initial S / G",
                 f"L_opt(S→G) = {res.L_opt} cells")
    img.convert("RGB").save(OUT_DIR / "step_00_blank.png")

    # step 01 — + corridor
    img, draw = fresh("Step 1")
    draw_corridor(draw, corridor_cells, scene)
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 1 — optimal BFS corridor",
                 "yellow = union of all shortest paths (cells we want the demo to avoid)")
    img.convert("RGB").save(OUT_DIR / "step_01_corridor.png")

    # step 02 — + waypoint 1 (off-corridor anchor)
    img, draw = fresh("Step 2")
    draw_corridor(draw, corridor_cells, scene)
    draw_waypoint(draw, w1, scene)
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 2 — pick waypoint w₁ (off-corridor)",
                 "candidate sampled from states not in corridor and not in S / G 3×3 ring")
    img.convert("RGB").save(OUT_DIR / "step_02_w1.png")

    # step 03 — + waypoint 2
    img, draw = fresh("Step 3")
    draw_corridor(draw, corridor_cells, scene)
    draw_waypoint(draw, w1, scene)
    draw_waypoint(draw, w2, scene)
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 3 — pick waypoint w₂",
                 "second anchor; check d(S,w₁) + d(w₁,w₂) + d(w₂,G) ∈ [1.5·L_opt, 1.75·L_opt]")
    img.convert("RGB").save(OUT_DIR / "step_03_w2.png")

    # step 04 — + demo
    img, draw = fresh("Step 4")
    draw_corridor(draw, corridor_cells, scene)
    draw_demo_polyline(draw, res.demo_cells_ordered, scene)
    draw_waypoint(draw, w1, scene)
    draw_waypoint(draw, w2, scene)
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 4 — ACCEPT (S → w₁ → w₂ → G)",
                 f"L_demo = {res.L_demo}, grid-IoU = {res.iou:.2f}, "
                 f"FOV-IoU = {res.fov_iou:.2f}")
    img.convert("RGB").save(OUT_DIR / "step_04_demo.png")

    print(f"Wrote 5 PNGs to {OUT_DIR}")


if __name__ == "__main__":
    main()
