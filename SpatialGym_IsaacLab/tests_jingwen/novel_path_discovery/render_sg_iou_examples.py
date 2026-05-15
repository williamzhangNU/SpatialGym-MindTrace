"""Render S+G first-person views for selected pairs, sorted by FOV-IoU.

Two modes (driven by CLI flags):

  --scene-id <id>       Render PNGs for ONE scene only, then exit.
                        Writes scene_dir/pair_meta.json so subsequent runs
                        and the html-build step can pick them up.

  --build-html          Skip Isaac Sim entirely. Walk OUT_DIR and assemble
                        index.html from all scene_dir/pair_meta.json files.

We split rendering across processes because reusing one Isaac Sim instance
across scene resets cumulatively leaks state and hangs after ~1 scene.
Shell wrapper: run_sg_iou_render.sh
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--records", type=str,
                    default="/home/user/jingwen/Data/sg_iou_analysis/sg_iou_records.json")
parser.add_argument("--out-dir", type=str,
                    default="/home/user/jingwen/Data/sg_iou_analysis")
parser.add_argument("--pairs-per-scene", type=int, default=5)
parser.add_argument("--camera-res", type=int, default=384)
parser.add_argument("--scene-id", type=str, default=None,
                    help="If set, render PNGs for ONLY this scene_id and exit.")
parser.add_argument("--build-html", action="store_true",
                    help="If set, skip Isaac Sim; build index.html from existing pair_meta.json files.")

# Only initialize AppLauncher in render mode (build-html doesn't need Isaac Sim)
RENDER_MODE = "--build-html" not in sys.argv

if RENDER_MODE:
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)

args = parser.parse_args()

if RENDER_MODE:
    args.enable_cameras = True
    args.headless = True
    app = AppLauncher(args).app

    # post-launch imports
    import gymnasium as gym
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import isaaclab.sim as sim_utils
    import spatial_gym.environmental  # noqa
    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (
        CameraRelocalizationEnvCfg,
    )
else:
    # build-html mode only needs PIL for the walkable overlay regen
    from PIL import Image, ImageDraw

OUT_DIR = Path(args.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ── 1. Load all S/G IoU records, sample 5 pairs per scene spanning IoU range ─

all_records = json.loads(Path(args.records).read_text())
print(f"Loaded {len(all_records)} pairs")

# Group by scene_id
by_scene: dict[str, list] = {}
for r in all_records:
    by_scene.setdefault(r["scene_id"], []).append(r)

# For each scene, pick 5 pairs spanning IoU range
selected = []
for scene_id, scene_recs in by_scene.items():
    scene_recs.sort(key=lambda r: r["iou"], reverse=True)
    n = len(scene_recs)
    if n == 0: continue
    if n <= args.pairs_per_scene:
        picks = scene_recs
    else:
        # quantile sampling
        indices = [int(round(i * (n - 1) / (args.pairs_per_scene - 1)))
                   for i in range(args.pairs_per_scene)]
        picks = [scene_recs[i] for i in indices]
    for p in picks:
        selected.append(p)

print(f"Selected {len(selected)} pairs total ({args.pairs_per_scene} per scene × {len(by_scene)} scenes)")


# ── 2. Per scene: build manifest + render S + G views in one env ─────────────

def build_manifest_for_scene(scene_dir: Path, dataset: str, scene_key: str) -> Path:
    """Construct a single-scene tmp manifest with diff_counts + dataset_type."""
    # Find parent scene_manifest.json
    for ancestor in [scene_dir.parent, scene_dir.parent.parent, scene_dir.parent.parent.parent]:
        cand = ancestor / "scene_manifest.json"
        if cand.exists():
            parent_manifest_path = cand
            break
    else:
        raise FileNotFoundError(f"no scene_manifest above {scene_dir}")

    parent_data = json.loads(parent_manifest_path.read_text())
    my_entry = next((s for s in parent_data["scenes"]
                     if s["id"] == scene_key or s["id"].endswith(scene_key)
                     or scene_key in s.get("usd", "")), None)
    if my_entry is None:
        raise RuntimeError(f"scene {scene_key} not in {parent_manifest_path}")

    manifest_dir = parent_manifest_path.parent
    for k in ("usd", "all_targets", "rooms", "walkable_cells",
              "difficulty_scores", "visibility", "sampled_targets"):
        if k in my_entry and my_entry[k] and not Path(my_entry[k]).is_absolute():
            my_entry[k] = str((manifest_dir / my_entry[k]).resolve())
    my_entry.setdefault("walkable_cells", str((scene_dir / "walkable_cells.json").resolve()))
    my_entry.setdefault("difficulty_scores", str((scene_dir / "difficulty_scores.json").resolve()))
    my_entry.setdefault("visibility", str((scene_dir / "visibility.json").resolve()))

    # difficulty_counts (from diff scores)
    diff = json.loads(Path(my_entry["difficulty_scores"]).read_text())
    counts = {"d1": 0, "d2": 0, "d3": 0}
    for p in diff.get("pairs", []):
        t = p.get("tier")
        if t:
            counts[f"d{t}"] = counts.get(f"d{t}", 0) + 1
    my_entry["difficulty_counts"] = counts
    my_entry["dataset_type"] = dataset

    # Override USD with full-scene file per dataset (the manifest only points to
    # near-empty background.usd; canonical full-scene paths come from validate_render):
    #   interioragent      → scene_dir/{scene_name}.usda
    #   internscenes-gen   → scene_dir/composed_scene.usd
    #   scenesmith         → scene_dir/mujoco/usd/scene_{scene_name}.usda
    full_usd: Path | None = None
    if dataset == "interioragent":
        full_usd = scene_dir / f"{scene_key}.usda"
    elif dataset == "internscenes-gen":
        full_usd = scene_dir / "composed_scene.usd"
    elif dataset == "scenesmith":
        full_usd = scene_dir / "mujoco" / "usd" / f"scene_{scene_key}.usda"
    if full_usd is not None and full_usd.exists():
        my_entry["usd"] = str(full_usd.resolve())
    else:
        print(f"  WARN: no full-scene USD found ({full_usd}); falling back to manifest's background.usd")

    tmp = Path(tempfile.mkdtemp(prefix="sg_iou_render_")) / "manifest.json"
    tmp.write_text(json.dumps({"scenes": [my_entry]}))
    return tmp


# Group selected pairs by scene
selected_by_scene: dict[str, list] = {}
for p in selected:
    selected_by_scene.setdefault(p["scene_id"], []).append(p)


def render_walkable_overlay(scene_dir: Path, S, G, out_path: Path,
                             scale: int = 14, pad: int = 4) -> None:
    """Top-down walkable grid with S (green) and G (red) marked.

    Matches visualize_demo_paths.render_overlay style so this HTML's overlay
    looks identical to the demo-comparison HTML one:
      - SCALE=14, PAD=4
      - dark navy bg, gray walkable cells with a 1px inner gap (forms grid lines)
      - S = filled green dot with dark outline, G = filled red dot, both centered on cell
    """
    with open(scene_dir / "walkable_cells.json") as f:
        wd = json.load(f)
    cells = {(c[0], c[1]) for c in wd["cells"]}
    xs = [c[0] for c in cells]; ys = [c[1] for c in cells]
    ix_min, ix_max = min(xs), max(xs)
    iy_min, iy_max = min(ys), max(ys)
    w = (ix_max - ix_min + 1 + 2 * pad) * scale
    h = (iy_max - iy_min + 1 + 2 * pad) * scale
    img = Image.new("RGB", (w, h), (24, 24, 28))
    draw = ImageDraw.Draw(img, "RGBA")
    for cx, cy in cells:
        px = (cx - ix_min + pad) * scale
        py = (iy_max - cy + pad) * scale
        draw.rectangle([px + 1, py + 1, px + scale - 2, py + scale - 2],
                       fill=(180, 180, 180))
    for pt, fill, outline in [(S, (50, 220, 50), (0, 80, 0)),
                                (G, (240, 50, 50), (80, 0, 0))]:
        cx_pt = (pt[0] - ix_min + pad) * scale + scale // 2
        cy_pt = (iy_max - pt[1] + pad) * scale + scale // 2
        r = max(scale // 2, 4)
        draw.ellipse([cx_pt - r, cy_pt - r, cx_pt + r, cy_pt + r],
                     fill=fill, outline=outline, width=2)
    img.save(out_path)


def render_one_scene(scene_id: str, pairs: list) -> list:
    """Render PNGs for all pairs in `pairs` (single scene). Returns pair_meta list."""
    print(f"\n=== {scene_id}: rendering {len(pairs)} pairs × 2 views ===")
    scene_dir = Path(pairs[0]["scene_dir"])
    dataset = pairs[0]["dataset"]
    scene_key = scene_dir.name

    tmp_manifest = build_manifest_for_scene(scene_dir, dataset, scene_key)

    n_views = 2 * len(pairs)
    cfg = CameraRelocalizationEnvCfg()
    cfg.manifest = str(tmp_manifest)
    cfg.difficulty = next(d for d in [1, 2, 3]
                          if json.loads(tmp_manifest.read_text())["scenes"][0]["difficulty_counts"][f"d{d}"] > 0)
    cfg.num_variations = 1
    cfg.num_repeats = n_views
    cfg.camera_width = args.camera_res
    cfg.camera_height = args.camera_res
    cfg.num_render_warmup = 24
    cfg.seed = 42
    # Quality rendering mode (Isaac Lab default is "balanced" — quality
    # enables better reflections, AO, etc. cf. how-to/configure_rendering)
    cfg.sim.render = sim_utils.RenderCfg(rendering_mode="quality")

    env = gym.make("SpatialGym-CameraRelocalization-v0", cfg=cfg).unwrapped
    env.reset()

    for i, p in enumerate(pairs):
        S = p["S"]; G = p["G"]
        env._pos_idx[2 * i, 0] = S[0]; env._pos_idx[2 * i, 1] = S[1]; env._yaw_idx[2 * i] = S[2]
        env._pos_idx[2 * i + 1, 0] = G[0]; env._pos_idx[2 * i + 1, 1] = G[1]; env._yaw_idx[2 * i + 1] = G[2]

    env._write_camera_poses()
    env.scene.write_data_to_sim()
    for _ in range(3):
        env.sim.step(render=True)
        env.scene.update(env.physics_dt)
    env._render_warmup()
    rgb = env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()

    scene_out = OUT_DIR / scene_id
    scene_out.mkdir(parents=True, exist_ok=True)
    scene_pair_meta = []
    for i, p in enumerate(pairs):
        s_png = f"pair_{i:02d}_S.png"
        g_png = f"pair_{i:02d}_G.png"
        Image.fromarray(rgb[2 * i].astype(np.uint8)).save(scene_out / s_png)
        Image.fromarray(rgb[2 * i + 1].astype(np.uint8)).save(scene_out / g_png)
        p_meta = dict(p)
        p_meta["S_png"] = f"{scene_id}/{s_png}"
        p_meta["G_png"] = f"{scene_id}/{g_png}"
        scene_pair_meta.append(p_meta)

    env.close()

    # Also regen walkable overlay per pair so each pair_meta is self-contained
    for i, p_meta in enumerate(scene_pair_meta):
        overlay_name = f"pair_{i:02d}_overlay.png"
        render_walkable_overlay(scene_dir, tuple(p_meta["S"]), tuple(p_meta["G"]),
                                 scene_out / overlay_name)
        p_meta["overlay_png"] = f"{scene_id}/{overlay_name}"

    (scene_out / "pair_meta.json").write_text(json.dumps(scene_pair_meta, indent=1))
    print(f"  rendered {len(pairs)} pairs OK — meta saved to {scene_out / 'pair_meta.json'}")
    return scene_pair_meta


all_pair_meta: list = []

if RENDER_MODE:
    # Render mode: process ONLY args.scene_id if set, else all (legacy behaviour — may hang)
    target_scenes = ([args.scene_id] if args.scene_id else sorted(selected_by_scene))
    for scene_id in target_scenes:
        if scene_id not in selected_by_scene:
            print(f"  SKIP {scene_id}: no pairs selected")
            continue
        try:
            scene_pair_meta = render_one_scene(scene_id, selected_by_scene[scene_id])
            all_pair_meta.extend(scene_pair_meta)
        except Exception as e:
            print(f"  RENDER FAIL {scene_id}: {e}")
            import traceback
            traceback.print_exc()

    # In single-scene mode we stop here; HTML build is a separate invocation.
    if args.scene_id:
        app.close()
        sys.exit(0)
else:
    # build-html mode: walk OUT_DIR and aggregate every scene's pair_meta.json
    for scene_dir in sorted(OUT_DIR.iterdir()):
        if not scene_dir.is_dir():
            continue
        meta_file = scene_dir / "pair_meta.json"
        if not meta_file.exists():
            print(f"  skip {scene_dir.name} (no pair_meta.json)")
            continue
        scene_pair_meta = json.loads(meta_file.read_text())
        all_pair_meta.extend(scene_pair_meta)
    print(f"build-html: aggregated {len(all_pair_meta)} pairs across {len(list(OUT_DIR.glob('*/pair_meta.json')))} scenes")


# ── 3. Sort all selected pairs by IoU desc, build HTML ──────────────────────

all_pair_meta.sort(key=lambda p: -p["iou"])

html = ['''<!DOCTYPE html><html><head><meta charset="utf-8">
<title>S/G state-state FOV-IoU — examples sorted by IoU descending</title>
<style>
body{font-family:sans-serif;padding:20px;max-width:1900px;margin:0 auto;color:#222}
h1{color:#2c3e50}h2{color:#34495e;font-size:18px}
.note{background:#f0f4f8;border-left:3px solid #89CFF0;padding:8px 12px;margin:12px 0;font-size:13px;color:#444}
.row{display:grid;grid-template-columns:200px 260px 1fr 1fr;gap:12px;
     align-items:start;padding:10px;border-bottom:1px solid #eee}
.row img{width:100%;height:auto;border:1px solid #ddd;border-radius:4px;display:block}
.iou{font-family:monospace;font-size:14px;font-weight:bold}
.iou.high{color:#c0392b}.iou.mid{color:#e67e22}.iou.low{color:#27ae60}
.meta{font-family:monospace;font-size:11px;color:#555;line-height:1.5}
.lbl{font-size:11px;color:#888;text-align:center}
</style></head><body>
<h1>S/G state-state FOV-IoU — sorted by IoU descending</h1>
<div class="note">
Sampled <b>{n_pairs}</b> pairs from <b>{n_scenes} scenes</b> (5 per scene spanning each scene's IoU range).
Each row shows: walkable overlay with S (green) and G (red) | S first-person view | G first-person view | metadata.
<br>
Pick a threshold by inspecting which IoU values correspond to "S and G see clearly different parts of scene"
vs "S and G see substantially the same area".
</div>

<div class="note" style="background:#fff8ea;border-color:#f9c66c">
<b>Distribution + threshold scan</b> (over all <b>19,393</b> eligible pairs in 13 scenes, mean IoU = 0.351):
<div style="display:grid;grid-template-columns:auto auto;gap:18px;align-items:start;margin-top:8px">
  <div><img src="distribution.png" style="max-width:560px;border:1px solid #ccc;border-radius:4px"></div>
  <div>
    <table style="border-collapse:collapse;font-size:13px;margin:0">
      <tr style="background:#f0f0f0;font-weight:bold"><th style="padding:5px 10px;border:1px solid #ddd">threshold (drop iou >)</th><th style="padding:5px 10px;border:1px solid #ddd">drop %</th><th style="padding:5px 10px;border:1px solid #ddd">keep %</th><th style="padding:5px 10px;border:1px solid #ddd">kept pairs</th></tr>
      <tr><td style="padding:5px 10px;border:1px solid #ddd;text-align:right;font-family:monospace">0.20</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">87.4%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">12.6%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">2,446</td></tr>
      <tr><td style="padding:5px 10px;border:1px solid #ddd;text-align:right;font-family:monospace">0.25</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">78.8%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">21.2%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">4,118</td></tr>
      <tr style="background:#fff3c4"><td style="padding:5px 10px;border:1px solid #ddd;text-align:right;font-family:monospace"><b>0.30</b></td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right"><b>64.3%</b></td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right"><b>35.7%</b></td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right"><b>6,917</b></td></tr>
      <tr><td style="padding:5px 10px;border:1px solid #ddd;text-align:right;font-family:monospace">0.35</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">48.2%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">51.8%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">10,054</td></tr>
      <tr style="background:#fff3c4"><td style="padding:5px 10px;border:1px solid #ddd;text-align:right;font-family:monospace"><b>0.40</b></td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right"><b>33.4%</b></td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right"><b>66.6%</b></td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right"><b>12,912</b></td></tr>
      <tr><td style="padding:5px 10px;border:1px solid #ddd;text-align:right;font-family:monospace">0.45</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">22.2%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">77.8%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">15,089</td></tr>
      <tr><td style="padding:5px 10px;border:1px solid #ddd;text-align:right;font-family:monospace">0.50</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">14.8%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">85.2%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">16,514</td></tr>
      <tr><td style="padding:5px 10px;border:1px solid #ddd;text-align:right;font-family:monospace">0.60</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">5.0%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">95.0%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">18,415</td></tr>
      <tr><td style="padding:5px 10px;border:1px solid #ddd;text-align:right;font-family:monospace">0.70</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">0.1%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">99.9%</td><td style="padding:5px 10px;border:1px solid #ddd;text-align:right">19,376</td></tr>
    </table>
    <div style="font-size:12px;color:#666;margin-top:8px;line-height:1.5">
      Candidate threshold range <b>0.3 – 0.4</b> looks reasonable (highlighted): drops 33–64% of pairs that are likely too easy.
    </div>
  </div>
</div>
</div>
'''.replace("{n_pairs}", str(len(all_pair_meta))).replace("{n_scenes}", str(len(selected_by_scene)))]

# Header
html.append('<div class="row" style="font-weight:bold;background:#eee;border-bottom:2px solid #ccc">')
html.append('<div>meta</div><div class="lbl">walkable + S/G</div>')
html.append('<div class="lbl">S view (init)</div><div class="lbl">G view (goal)</div></div>')

for p in all_pair_meta:
    iou = p["iou"]
    cls = "high" if iou > 0.5 else ("mid" if iou > 0.3 else "low")
    html.append('<div class="row">')
    S = p["S"]; G = p["G"]
    meta = (f'<div><span class="iou {cls}">IoU = {iou:.3f}</span><br>'
            f'<div class="meta">{p["scene_id"]}<br>'
            f'S=({S[0]},{S[1]},yaw={S[2]})<br>'
            f'G=({G[0]},{G[1]},yaw={G[2]})<br>'
            f'L_opt={p["L_opt"]} | tier=d{p.get("tier", "?")}</div></div>')
    html.append(meta)
    html.append(f'<div><img src="{p["overlay_png"]}"></div>')
    html.append(f'<div><img src="{p["S_png"]}"></div>')
    html.append(f'<div><img src="{p["G_png"]}"></div>')
    html.append('</div>')

html.append('</body></html>')
(OUT_DIR / "index.html").write_text("\n".join(html), encoding="utf-8")

print(f"\nDONE. {len(all_pair_meta)} pairs rendered.")
print(f"HTML: {OUT_DIR}/index.html")
print(f"URL:  http://localhost:8889/jingwen/Data/sg_iou_analysis/index.html")

if RENDER_MODE:
    app.close()
