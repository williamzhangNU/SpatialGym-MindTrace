"""Step-by-step walkthrough for Cost-shaping Dijkstra demo generation.

Emits one PNG per algorithm stage:
  step_00_blank.png       walkable + S + G
  step_01_corridor.png    + original optimal corridor (yellow)
  step_02_costfield.png   + corridor cells re-colored as "high cost" overlay (red),
                           free cells stay gray ("low cost")
  step_03_demo.png        + final Dijkstra demo path (blue polyline)

Run:
    python3 walkthrough_costshape.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from compare_methods import generate_demo_costshape, COSTSHAPE_PENALTIES  # noqa: E402
from visualize_demo_paths import (   # noqa: E402
    L_OPT_RANGE, compute_corridor, load_fov_cache,
    load_scene, select_candidate_pairs, SceneData,
)
from walkthrough import (  # noqa: E402
    SCALE, PAD, make_canvas, cell_topleft, draw_walkable, draw_corridor,
    draw_demo_polyline, draw_sg, draw_caption,
)

OUT_DIR = Path("/home/user/jingwen/Data/novel_path_demo_viz/walkthrough_costshape")
SCENE_DIR = Path("/home/user/jingwen/Data/test_subset/interioragent/kujiale_0003")
SCENE_ID = "interioragent__kujiale_0003"
TARGET_L_OPT_MIN = 10


def draw_costfield(draw, corridor_cells, scene: SceneData):
    """Paint corridor cells in semi-transparent red to indicate 'penalty K' regions."""
    for cx, cy in corridor_cells:
        px, py = cell_topleft(cx, cy, scene)
        draw.rectangle([px + 1, py + 1, px + SCALE - 2, py + SCALE - 2],
                       fill=(220, 60, 60, 200))


def find_example(scene: SceneData, fov_cache: dict):
    """ACCEPT pair where the cost-shape path is visually interesting:
       - many turns (≥ 5) → not just a straight offset
       - long path (L_opt ≥ TARGET_L_OPT_MIN)
       - corridor itself must change direction (otherwise demo is trivially parallel)
    """
    candidates = select_candidate_pairs(
        scene.pairs, cap=400,
        seed=(abs(hash(SCENE_ID)) & 0x7FFFFFFF) + 5678,
    )

    def count_turns(state_path):
        n = 0
        for i in range(1, len(state_path)):
            if (state_path[i][2] != state_path[i - 1][2]
                    and state_path[i][0] == state_path[i - 1][0]
                    and state_path[i][1] == state_path[i - 1][1]):
                n += 1
        return n

    def corridor_spans_both_axes(corridor_cells):
        """True iff corridor cells span >1 column AND >1 row (so it bends)."""
        xs = {c[0] for c in corridor_cells}
        ys = {c[1] for c in corridor_cells}
        return len(xs) > 2 and len(ys) > 2

    for p in candidates:
        if not (TARGET_L_OPT_MIN <= p["len"] <= L_OPT_RANGE[1]):
            continue
        S = tuple(p["init"]); G = tuple(p["goal"])
        res = generate_demo_costshape(
            S, G, scene.walkable, scene.adjacency, scene, SCENE_ID, fov_cache,
            len_hi=1.75)
        if res.code != "ACCEPT":
            continue
        if not corridor_spans_both_axes(res.corridor_cells):
            continue  # trivially parallel detour — skip
        if count_turns(res.demo_path) < 5:
            continue  # not enough zig-zag
        if len(res.demo_cells - res.corridor_cells) < 4:
            continue  # detour too tiny
        return S, G, res
    raise RuntimeError("No suitable cost-shape ACCEPT example found")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scene = load_scene(SCENE_DIR)
    fov_cache = load_fov_cache(SCENE_ID)
    S, G, res = find_example(scene, fov_cache)
    print(f"Picked S={S} G={G} L_opt={res.L_opt} L_demo={res.L_demo}  "
          f"grid-IoU={res.iou:.2f}  FOV-IoU={res.fov_iou:.2f}")

    corridor_cells, _ = compute_corridor(
        S, G, scene.walkable, scene.adjacency, res.L_opt)
    penalty_sweep = ", ".join(f"{k:g}" for k in COSTSHAPE_PENALTIES)

    def fresh():
        img, draw = make_canvas(scene)
        draw_walkable(draw, scene)
        return img, draw

    # step 00 — blank
    img, draw = fresh()
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 0 — initial S / G",
                 f"L_opt(S→G) = {res.L_opt} cells")
    img.convert("RGB").save(OUT_DIR / "step_00_blank.png")

    # step 01 — corridor
    img, draw = fresh()
    draw_corridor(draw, corridor_cells, scene)
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 1 — optimal BFS corridor",
                 "yellow = union of all shortest paths (cells the demo should avoid)")
    img.convert("RGB").save(OUT_DIR / "step_01_corridor.png")

    # step 02 — cost field (corridor cells = high cost)
    img, draw = fresh()
    draw_costfield(draw, corridor_cells, scene)
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 2 — cost field for Dijkstra",
                 f"red = corridor cells (cost K, penalty)   gray = free cells (cost 1)   "
                 f"sweep K ∈ {{{penalty_sweep}}}")
    img.convert("RGB").save(OUT_DIR / "step_02_costfield.png")

    # step 03 — demo + cost field together
    img, draw = fresh()
    draw_costfield(draw, corridor_cells, scene)
    draw_demo_polyline(draw, res.demo_cells_ordered, scene)
    draw_sg(draw, S, G, scene)
    draw_caption(img, draw, "Step 3 — Dijkstra path (ACCEPT)",
                 f"min-cost path avoids high-cost cells  ·  L_demo = {res.L_demo}, "
                 f"grid-IoU = {res.iou:.2f}, FOV-IoU = {res.fov_iou:.2f}")
    img.convert("RGB").save(OUT_DIR / "step_03_demo.png")

    print(f"Wrote 4 PNGs to {OUT_DIR}")


if __name__ == "__main__":
    main()
