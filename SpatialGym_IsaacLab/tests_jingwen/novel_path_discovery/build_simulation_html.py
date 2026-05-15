"""Build the demo-simulation HTML page.

For each `sim_*/demo_meta.json`:
  1. Regenerate the demo via §B v1.2 algorithm (same S, G)
  2. Render the walkable-grid overlay PNG (corridor + barriers + demo path)
  3. Embed into HTML alongside the rendered first-person keyframes + the
     full system prompt + simulated turn-0 user message

Run (no Isaac Lab needed):
    /root/miniconda3/envs/spatial_gym/bin/python \\
        /home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/tests_jingwen/novel_path_discovery/build_simulation_html.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (
    DATASETS, load_fov_cache, load_scene, render_overlay,
)
from compare_methods import generate_demo_waypoint

OUTPUT_DIR = Path("/home/user/jingwen/Data/novel_path_demo_viz")

# Sim runs we built earlier. (scene_dir_relative, sim_subdir, dataset, scene_key)
SIMS = [
    ("interioragent/kujiale_0003", "sim_kujiale_0003"),
    ("internscenes-gen/bedroom/12211", "sim_12211_bedroom"),
    ("scenesmith/room/scene_120", "sim_scene_120"),
]

# System prompt (v2 — copy of tracker_interaction.md §4b; no `look`, every-turn image)
SYSTEM_PROMPT = """You are a navigation agent in an indoor scene.

Objective: Reach the Goal cell from the Start by a path SHORTER than the demo you'll see. Episode auto-terminates with SUCCESS when you enter the Goal cell — there is no `done` action.

Image input:
  Turn 0 — DEMO: keyframe images of a SUBOPTIMAL tour from Start to Goal, each captioned with the action that produced it.
  Turn 1+ — CURRENT: your first-person view after each action sequence you submit.

Actions (chain multiple per turn, comma-separated; {step}m grid, 90° rotations):
  move_forward [N] — move N×{step}m forward (default 1; counts as N steps)
  turn_left        — rotate 90° counterclockwise (1 step)
  turn_right       — rotate 90° clockwise (1 step)
  turn_back        — rotate 180° (1 step)

Note: If `move_forward N` is blocked at any sub-step, the whole action reverts and any actions after it are dropped. If the reply fails to parse, the entire sequence is discarded (no steps charged).

Strategy:
  1. The demo is a SURVEY of the layout, not a route to copy — a shorter path between Start and Goal already exists; find it.
  2. Each turn, reply with one action or chain several — fewer turns = higher score, so plan ahead.

Examples:
  move_forward 3
  move_forward 3, turn_left, move_forward 2
  turn_back, move_forward 4

Reply with one or more comma-separated actions."""


def regenerate_overlay(sim_dir: Path, scene_dir: Path, dataset: str) -> dict:
    """Regenerate demo + overlay PNG for the (S, G) recorded in demo_meta.json.

    Uses Waypoint k=1 (the chosen production algorithm post 2026-05-14 senior meeting).
    """
    meta = json.loads((sim_dir / "demo_meta.json").read_text())
    scene_id = meta["scene_id"]
    S = tuple(meta["S"])
    G = tuple(meta["G"])
    scene = load_scene(scene_dir)
    fov_cache = load_fov_cache(scene_id)
    res = generate_demo_waypoint(
        S, G, scene.walkable, scene.adjacency, scene, scene_id, fov_cache,
        len_hi=1.75)
    overlay_path = sim_dir / "overlay.png"
    render_overlay(scene, res, S, G, overlay_path)
    return {**meta, "overlay": overlay_path.name}


def build_user_message_html(meta: dict, sim_subdir: str) -> str:
    """Render the demo-presentation user message (turn 0) the agent would receive."""
    out = ['<div class="msg user">']
    out.append('<div class="msg-label">User · turn 0 (demo presentation)</div>')
    out.append(f'<div class="msg-body">DEMO (suboptimal, length {meta["L_demo"]} steps):<br><br>')

    keyframes = meta["keyframes"]
    n = len(keyframes)
    for i, kf in enumerate(keyframes):
        if i == 0:
            label = "Frame 1 (Start state)"
        elif i == n - 1:
            # last frame is goal
            base = kf["label"].replace(" (Goal state)", "")
            label = f"Frame {i + 1} ({base}, Goal state)"
        else:
            label = f"Frame {i + 1} ({kf['label']})"
        out.append(f'<div class="frame-block"><div class="frame-label">{label}:</div>')
        out.append(f'<img src="{sim_subdir}/{kf["png"]}"></div>')
    out.append('<br>You are now at the Start state (your current view = Frame 1). '
               'Find a shorter path to the Goal cell.')
    out.append('</div></div>')
    return "\n".join(out)


def build_html(sim_metas: list[tuple[dict, str]]) -> str:
    out = ['''<!DOCTYPE html><html><head>
<meta charset="utf-8">
<title>Novel Path Demo — Simulation (turn-0 view)</title>
<style>
body{font-family:sans-serif;padding:20px;max-width:1400px;margin:0 auto;color:#222}
h1{color:#2c3e50}h2{color:#34495e;font-size:18px;margin-top:24px}
h3{color:#555;font-size:15px;margin:8px 0 4px}
.section{background:#fafafa;border-radius:8px;padding:18px;margin-bottom:24px;border:1px solid #eee}
.note{background:#f0f4f8;border-left:3px solid #89CFF0;padding:8px 12px;margin:12px 0;font-size:13px;color:#444}
.kv{font-family:monospace;font-size:12px;color:#555;margin:6px 0;line-height:1.6}
.split{display:grid;grid-template-columns:380px 1fr;gap:18px;align-items:start}
.split img{width:100%;border:1px solid #ddd;border-radius:4px}
.msg{background:white;border:1px solid #ccc;border-radius:8px;padding:12px;margin:10px 0}
.msg.system{background:#f6f0ff;border-color:#c7b2e0}
.msg.user{background:#e8f4ff;border-color:#a8c8e8}
.msg-label{font-size:12px;color:#666;font-weight:bold;text-transform:uppercase;margin-bottom:8px;letter-spacing:0.5px}
.msg-body{font-family:monospace;font-size:13px;white-space:pre-wrap;line-height:1.6}
.frame-block{display:inline-block;margin:8px 12px 8px 0;vertical-align:top}
.frame-label{font-size:11px;color:#444;margin-bottom:4px;font-family:monospace}
.frame-block img{width:240px;height:240px;object-fit:cover;border:1px solid #ccc;border-radius:4px}
code{background:#f4f4f4;padding:1px 5px;border-radius:3px;font-size:90%}
</style></head><body>
<h1>Novel Path Demo — Simulation (turn-0 view)</h1>
<div class="note">
This page shows what the agent <b>actually receives</b> at the start of an episode — the v2 system prompt
plus the user-turn-0 demo presentation (1 frame per keyframe with action labels;
consecutive forwards merged with cap=3). First-person images rendered via Isaac Lab
camera (camera_reloc env, headless quality-mode rendering). Walkable-grid overlay on the left shows
the corresponding corridor / waypoints / demo path for context.
<br><br>
<b>Demo algorithm</b>: <a href="../novel_path_demo_compare/index.html">Waypoint k=1</a>
(picked from 4-way comparison; pink dot = the single waypoint anchor w).
<br>
<a href="index.html">← Back to v1.2 algorithm visualization (barrier)</a>
</div>
''']

    for meta, sim_subdir in sim_metas:
        out.append('<div class="section">')
        out.append(f'<h2>{meta["dataset"]} / {meta["scene_key"]}</h2>')
        out.append('<div class="kv">')
        wp_strs = [f"({w[0]},{w[1]},yaw={w[2]})" for w in meta.get("waypoints", [])]
        wp_part = f'  waypoints=[{", ".join(wp_strs)}]' if wp_strs else (
            f'  #barriers={meta.get("n_barriers", "n/a")}')
        out.append(
            f'S=({meta["S"][0]},{meta["S"][1]},yaw={meta["S"][2]}) → '
            f'G=({meta["G"][0]},{meta["G"][1]},yaw={meta["G"][2]})  ·  '
            f'L_opt={meta["L_opt"]}  L_demo={meta["L_demo"]}  '
            f'grid-IoU={meta["grid_iou"]:.2f}  FOV-IoU={meta["fov_iou"]:.2f}'
            f'{wp_part}  #keyframes={meta["n_keyframes"]}'
        )
        out.append('</div>')

        # Two-column: overlay (left) + system prompt (right)
        out.append('<h3>Walkable-grid overlay (top-down) and system prompt</h3>')
        out.append('<div class="split">')
        out.append(f'<img src="{sim_subdir}/overlay.png">')
        out.append('<div class="msg system">')
        out.append('<div class="msg-label">System prompt (constant across turns)</div>')
        out.append(f'<div class="msg-body">{SYSTEM_PROMPT}</div>')
        out.append('</div>')
        out.append('</div>')

        # User turn-0 message with all keyframe images
        out.append('<h3>What the agent sees at turn 0 (demo presentation)</h3>')
        out.append(build_user_message_html(meta, sim_subdir))
        out.append('</div>')

    out.append('</body></html>')
    return "\n".join(out)


def main():
    sim_metas = []
    for scene_rel, sim_subdir in SIMS:
        sim_dir = OUTPUT_DIR / sim_subdir
        if not (sim_dir / "demo_meta.json").exists():
            print(f"[SKIP] {sim_dir} (no meta)")
            continue
        scene_dir = Path("/home/user/jingwen/Data/test_subset") / scene_rel
        # dataset = first segment of scene_rel
        dataset = scene_rel.split("/")[0]
        meta = regenerate_overlay(sim_dir, scene_dir, dataset)
        sim_metas.append((meta, sim_subdir))
        print(f"[ok] {sim_dir} overlay rendered, {len(meta['keyframes'])} keyframes")

    html = build_html(sim_metas)
    out_html = OUTPUT_DIR / "simulation.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"\nDONE. {out_html}")
    print(f"URL:  http://localhost:8889/jingwen/Data/novel_path_demo_viz/simulation.html")


if __name__ == "__main__":
    main()
