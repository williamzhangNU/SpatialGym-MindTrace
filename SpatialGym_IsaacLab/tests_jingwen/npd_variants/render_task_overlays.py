"""Render per-task walkable-grid overlays for the NPD ablation.

For each of the ablation's 18 tasks (3 datasets × 3 difficulties × 2 scenes),
reproduces the exact ``(init, goal, waypoint, demo_path)`` pair the eval
sampled — by replaying the deterministic RNG (``derive_seed`` + per-env
``torch.Generator`` on CUDA, the same path ``NovelPathDiscoveryEnv`` uses) —
then draws a walkable-grid overlay with the BFS-shortest corridor + the demo
polyline + S / waypoint / G markers (style mirrors
``doc/visualizations/npd-preprocess`` sample overlays).

Writes ``<out-dir>/overlays/<ds>_d<d>_env<i>.png`` + ``pairs_resolved.json``.

Run with the Isaac Sim python (needs torch + CUDA to match the eval's RNG):
    /home/user/isaacsim/python.sh render_task_overlays.py \
        --manifest-dir /tmp/phaseBend/data --out-dir <html-dir>

Experimental — lives under ``tests_jingwen/``, never shipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import deque
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

DATASETS = ["interioragent", "internscenes-gen", "scenesmith"]
DIFFS = [1, 2, 3]
SEED = 1024  # BaseSpatialEnvCfg.seed default (driver passes no env.seed)

_FORWARD_DX = [1, 0, -1, 0]
_FORWARD_DY = [0, 1, 0, -1]
_FORWARD_STEP_CELLS = 2

SCALE = 14   # px per grid cell
PAD = 2      # cells of margin


# -- RNG reproduction (matches spatial_gym.core.utils {seed,rng}) ---------------

def derive_seed(root: int, purpose: str, index: int = 0) -> int:
    d = hashlib.sha256(f"{root}:{purpose}:{index}".encode()).digest()[:4]
    return int.from_bytes(d, "big") % (2**31)


def reproduce_pair(pairs: list[dict], tier: int, var_id: int) -> dict:
    """Replay ``sample_pair_for_tier`` for one env (var_id), CUDA generator."""
    matching = [p for p in pairs if p["tier"] == tier]
    gen = torch.Generator(device="cuda").manual_seed(
        derive_seed(SEED, "pose", var_id)
    )
    pi = int(torch.randint(
        0, len(matching), (1,), device="cuda", generator=gen,
    ).item())
    return matching[pi]


# -- BFS + corridor (lifted from precompute_npd_demo.py — standalone) ----------

def _forward_bfs(start, walkable, adjacency):
    dist = {start: 0}
    queue = deque([start])
    while queue:
        s = queue.popleft()
        x, y, yaw = s
        d = dist[s]
        succs = []
        for ny in ((yaw + 1) % 4, (yaw - 1) % 4, (yaw + 2) % 4):
            if (x, y, ny) not in dist:
                succs.append((x, y, ny))
        cur = adjacency.get((x, y))
        if cur is not None and cur[yaw]:
            mx, my = x + _FORWARD_DX[yaw], y + _FORWARD_DY[yaw]
            mid = adjacency.get((mx, my))
            if mid is not None and mid[yaw]:
                ex, ey = mx + _FORWARD_DX[yaw], my + _FORWARD_DY[yaw]
                if (ex, ey) in walkable and (ex, ey, yaw) not in dist:
                    succs.append((ex, ey, yaw))
        for ns in succs:
            dist[ns] = d + 1
            queue.append(ns)
    return dist


def _reverse_bfs(target, walkable, adjacency):
    dist = {target: 0}
    queue = deque([target])
    while queue:
        s = queue.popleft()
        x, y, yaw = s
        d = dist[s]
        for py in ((yaw - 1) % 4, (yaw + 1) % 4, (yaw + 2) % 4):
            if (x, y, py) not in dist:
                dist[(x, y, py)] = d + 1
                queue.append((x, y, py))
        px = x - _FORWARD_STEP_CELLS * _FORWARD_DX[yaw]
        py_ = y - _FORWARD_STEP_CELLS * _FORWARD_DY[yaw]
        if (px, py_) not in walkable:
            continue
        cur = adjacency.get((px, py_))
        if cur is None or not cur[yaw]:
            continue
        mid = adjacency.get((px + _FORWARD_DX[yaw], py_ + _FORWARD_DY[yaw]))
        if mid is None or not mid[yaw]:
            continue
        if (px, py_, yaw) not in dist:
            dist[(px, py_, yaw)] = d + 1
            queue.append((px, py_, yaw))
    return dist


def _corridor_cells(dist_S, dist_G, L_opt):
    """Cells on any length-L_opt shortest S→G path (incl. forward-transit cells)."""
    state_corridor = {
        s for s, ds in dist_S.items()
        if dist_G.get(s) is not None and ds + dist_G[s] == L_opt
    }
    cells = set()
    for sx, sy, yaw in state_corridor:
        cells.add((sx, sy))
        dx, dy = _FORWARD_DX[yaw], _FORWARD_DY[yaw]
        ns = (sx + _FORWARD_STEP_CELLS * dx, sy + _FORWARD_STEP_CELLS * dy, yaw)
        if ns in state_corridor and dist_S.get(ns) == dist_S[(sx, sy, yaw)] + 1:
            cells.add((sx + dx, sy + dy))
    return cells


def _demo_polyline_cells(demo_path):
    """Ordered (ix, iy) cells the demo passes through, mid cells included."""
    out = []
    for i, s in enumerate(demo_path):
        out.append((s[0], s[1]))
        if i + 1 < len(demo_path):
            ns = demo_path[i + 1]
            if (ns[2] == s[2]
                    and abs(ns[0] - s[0]) + abs(ns[1] - s[1]) == _FORWARD_STEP_CELLS):
                out.append((s[0] + _FORWARD_DX[s[2]], s[1] + _FORWARD_DY[s[2]]))
    return out


# -- Overlay rendering (PIL — mirrors npd-preprocess sample overlays) ----------

def render_overlay(walkable_json: Path, pair: dict, caption: str,
                   out_path: Path) -> None:
    wd = json.loads(walkable_json.read_text())
    walkable = {(c[0], c[1]) for c in wd["cells"]}
    adjacency = {
        (int(k.split(",")[0]), int(k.split(",")[1])): v
        for k, v in wd.get("adjacency", {}).items()
    }
    init = tuple(pair["init"])
    goal = tuple(pair["goal"])
    wp = tuple(pair["waypoint"]) if pair.get("waypoint") else None
    demo_path = [tuple(s) for s in pair["demo_path"]]

    dist_S = _forward_bfs(init, walkable, adjacency)
    dist_G = _reverse_bfs(goal, walkable, adjacency)
    corridor = _corridor_cells(dist_S, dist_G, int(pair["L_opt"]))
    demo_cells = _demo_polyline_cells(demo_path)

    ix_min = min(c[0] for c in walkable)
    ix_max = max(c[0] for c in walkable)
    iy_min = min(c[1] for c in walkable)
    iy_max = max(c[1] for c in walkable)
    w = (ix_max - ix_min + 1 + 2 * PAD) * SCALE
    h = (iy_max - iy_min + 1 + 2 * PAD) * SCALE + 22  # +22 caption banner

    img = Image.new("RGBA", (w, h), (24, 24, 28, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    def tl(cx, cy):
        return ((cx - ix_min + PAD) * SCALE,
                (iy_max - cy + PAD) * SCALE + 22)

    def ctr(cx, cy):
        px, py = tl(cx, cy)
        return px + SCALE // 2, py + SCALE // 2

    for cx, cy in walkable:                       # walkable — gray
        px, py = tl(cx, cy)
        draw.rectangle([px + 1, py + 1, px + SCALE - 2, py + SCALE - 2],
                       fill=(180, 180, 180))
    for cx, cy in corridor:                       # BFS corridor — yellow
        px, py = tl(cx, cy)
        draw.rectangle([px + 1, py + 1, px + SCALE - 2, py + SCALE - 2],
                       fill=(255, 220, 50, 220))

    pts = [ctr(cx, cy) for cx, cy in demo_cells]  # demo — blue polyline
    if len(pts) >= 2:
        draw.line(pts, fill=(40, 100, 255), width=4, joint="curve")
    r = max(2, SCALE // 4)
    for px, py in pts:
        draw.ellipse([px - r, py - r, px + r, py + r],
                     fill=(40, 100, 255), outline=(255, 255, 255), width=1)

    if wp is not None:                            # waypoint — pink
        px, py = ctr(wp[0], wp[1])
        wr = max(SCALE // 2 - 1, 5)
        draw.ellipse([px - wr, py - wr, px + wr, py + wr],
                     fill=(255, 105, 180), outline=(120, 30, 80), width=1)

    sx, sy = tl(init[0], init[1])                 # S — green, G — red
    gx, gy = tl(goal[0], goal[1])
    draw.ellipse([sx - 1, sy - 1, sx + SCALE, sy + SCALE],
                 fill=(50, 220, 50), outline=(0, 80, 0), width=2)
    draw.ellipse([gx - 1, gy - 1, gx + SCALE, gy + SCALE],
                 fill=(240, 50, 50), outline=(80, 0, 0), width=2)

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, w, 22], fill=(0, 0, 0, 230))
    draw.text((6, 4), caption, fill=(255, 255, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out_path)


# -- Main ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-dir", type=Path, required=True,
                    help="Dir holding manifest_npd_<ds>_ablation.json.")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="HTML output dir (overlays/ + pairs_resolved.json here).")
    args = ap.parse_args()

    md = args.manifest_dir.resolve()
    out = args.out_dir.resolve()
    records: list[dict] = []

    for ds in DATASETS:
        mf = md / f"manifest_npd_{ds}_ablation.json"
        if not mf.exists():
            print(f"  SKIP {ds}: {mf} missing")
            continue
        scenes = json.loads(mf.read_text())["scenes"]
        # reproduce select_and_flatten_assets var ordering
        rng = random.Random(derive_seed(SEED, "asset"))
        order = rng.sample(list(range(len(scenes))), len(scenes))
        for env_id, sidx in enumerate(order):
            scene = scenes[sidx]
            pairs = json.loads((md / scene["pairs"]).read_text())["pairs"]
            walkable_json = md / scene["walkable_cells"]
            for d in DIFFS:
                pair = reproduce_pair(pairs, d, env_id)
                cap = (f"{ds} / {scene['id']} / d{d}  "
                       f"L_opt={pair['L_opt']} L_demo={pair['L_demo']} "
                       f"tier={pair['tier']}")
                png = out / "overlays" / f"{ds}_d{d}_env{env_id}.png"
                render_overlay(walkable_json, pair, cap, png)
                records.append({
                    "dataset": ds, "difficulty": d, "env": env_id,
                    "scene": scene["id"],
                    "init": pair["init"], "goal": pair["goal"],
                    "waypoint": pair.get("waypoint"),
                    "L_opt": pair["L_opt"], "L_demo": pair["L_demo"],
                    "overlay": f"overlays/{ds}_d{d}_env{env_id}.png",
                })
                print(f"  {cap}")

    (out / "pairs_resolved.json").write_text(json.dumps(records, indent=2))
    print(f"\n{len(records)} overlays -> {out}/overlays/")
    print(f"pairs_resolved.json -> {out}/pairs_resolved.json")


if __name__ == "__main__":
    main()
