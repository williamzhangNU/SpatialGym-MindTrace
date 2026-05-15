"""Render keyframe images for one demo path via Isaac Lab.

Pipeline:
  1. Load scene + pick first ACCEPT pair via §B v1.2 algorithm
  2. Extract keyframes (merge consecutive forwards, cap=3)
  3. Build single-scene manifest, init camera_reloc env
  4. Override per-env poses to each keyframe state
  5. Render, save PNGs + demo_meta.json

Run (after `conda activate spatial_gym`):
    /home/user/isaacsim/python.sh \\
        /home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/tests_jingwen/novel_path_discovery/render_demo_simulation.py \\
        --dataset interioragent --scene-key kujiale_0003 \\
        --scene-dir /home/user/jingwen/Data/test_subset/interioragent/kujiale_0003 \\
        --out-dir /home/user/jingwen/Data/novel_path_demo_viz/sim_kujiale_0003
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

# ── argparse before AppLauncher.app is created ──────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True,
                    choices=["interioragent", "internscenes-gen", "scenesmith"])
parser.add_argument("--scene-key", required=True)
parser.add_argument("--scene-dir", required=True)
parser.add_argument("--out-dir", required=True)
parser.add_argument("--seed-offset", type=int, default=0)
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--camera-res", type=int, default=384)
parser.add_argument("--max-pairs", type=int, default=200)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

app = AppLauncher(args).app

# ── post-launch imports ──────────────────────────────────────────────────────
import gymnasium as gym
import numpy as np
from PIL import Image
import spatial_gym.environmental  # noqa: F401  (registers env)

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (  # noqa: E402
    load_scene, load_fov_cache, select_candidate_pairs,
)
from compare_methods import generate_demo_waypoint  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (  # noqa: E402
    CameraRelocalizationEnvCfg,
)


# ── 1. Pick demo ─────────────────────────────────────────────────────────────
scene_dir = Path(args.scene_dir)
scene_id = f"{args.dataset}__{args.scene_key}"
scene = load_scene(scene_dir)
fov_cache = load_fov_cache(scene_id)
candidates = select_candidate_pairs(
    scene.pairs,
    cap=args.max_pairs,
    seed=(abs(hash(scene_id)) & 0x7FFFFFFF) + args.seed_offset,
)
chosen = None
for p in candidates:
    S = tuple(p["init"])
    G = tuple(p["goal"])
    res = generate_demo_waypoint(
        S, G, scene.walkable, scene.adjacency, scene, scene_id, fov_cache,
        len_hi=1.75)
    if res.code == "ACCEPT" and len(res.waypoints) == 1:
        chosen = (S, G, res)
        break

if chosen is None:
    print(f"[ERROR] No waypoint-k=1 ACCEPT pair in {args.max_pairs} candidates for {scene_id}")
    app.close()
    sys.exit(1)

S, G, result = chosen
print(f"\n[demo] S={S} → G={G}  L_opt={result.L_opt}  L_demo={result.L_demo}  "
      f"grid-IoU={result.iou:.2f}  FOV-IoU={result.fov_iou:.2f}  "
      f"waypoint={result.waypoints[0]}")


# ── 2. Extract keyframes (merge consecutive forwards, cap=3) ─────────────────
def extract_keyframes(state_path: list[tuple[int, int, int]], cap: int = 3) -> list:
    """Return list of (state, label, action_str) where adjacent forwards are merged up to `cap`."""
    if not state_path:
        return []
    keyframes = [(state_path[0], "Start state", "")]
    for i in range(1, len(state_path)):
        prev = state_path[i - 1]
        cur = state_path[i]
        if cur[2] == prev[2]:
            last_state, last_lbl, last_action = keyframes[-1]
            if last_action.startswith("move_forward") and last_state[2] == cur[2]:
                cnt = int(last_action.split()[-1])
                if cnt < cap:
                    keyframes[-1] = (cur, f"after move_forward {cnt + 1}",
                                     f"move_forward {cnt + 1}")
                    continue
            keyframes.append((cur, "after move_forward 1", "move_forward 1"))
        else:
            yaw_diff = (cur[2] - prev[2]) % 4
            tname = {1: "turn_left", 3: "turn_right", 2: "turn_back"}[yaw_diff]
            keyframes.append((cur, f"after {tname}", tname))
    if len(keyframes) > 1:
        last_state, last_lbl, last_action = keyframes[-1]
        keyframes[-1] = (last_state, f"{last_lbl} (Goal state)", last_action)
    return keyframes


keyframes = extract_keyframes(result.demo_path, cap=3)
print(f"[demo] # keyframes = {len(keyframes)}")
for i, (state, label, action) in enumerate(keyframes):
    print(f"  [{i}] {label} @ ({state[0]},{state[1]},yaw={state[2]})  action='{action}'")


# ── 3. Single-scene manifest ─────────────────────────────────────────────────
# Walk up to find scene_manifest.json (handles nested structures)
parent_manifest_path = None
for ancestor in [scene_dir.parent, scene_dir.parent.parent, scene_dir.parent.parent.parent]:
    cand = ancestor / "scene_manifest.json"
    if cand.exists():
        parent_manifest_path = cand
        break
if parent_manifest_path is None:
    print(f"[ERROR] no scene_manifest.json found above {scene_dir}")
    app.close(); sys.exit(1)
parent_data = json.loads(parent_manifest_path.read_text())
my_entry = next((s for s in parent_data["scenes"] if s["id"] == args.scene_key), None)
if my_entry is None:
    # internscenes-gen / scenesmith may have nested paths; fall back to scanning
    my_entry = next(
        (s for s in parent_data["scenes"]
         if s["id"].endswith(args.scene_key) or args.scene_key in s.get("usd", "")),
        None,
    )
if my_entry is None:
    print(f"[ERROR] {args.scene_key} not in {parent_manifest_path}")
    app.close()
    sys.exit(1)

# Make USD/json paths absolute
manifest_dir = parent_manifest_path.parent
for k in ("usd", "all_targets", "rooms", "walkable_cells",
          "difficulty_scores", "visibility", "sampled_targets"):
    if k in my_entry and my_entry[k] and not Path(my_entry[k]).is_absolute():
        my_entry[k] = str((manifest_dir / my_entry[k]).resolve())
# Ensure preprocess artifacts present in entry
my_entry.setdefault("walkable_cells", str((scene_dir / "walkable_cells.json").resolve()))
my_entry.setdefault("difficulty_scores", str((scene_dir / "difficulty_scores.json").resolve()))
my_entry.setdefault("visibility", str((scene_dir / "visibility.json").resolve()))

# Compute difficulty_counts (camera_reloc filter_fn requires meta.difficulty_counts)
diff_counts: dict[str, int] = {"d1": 0, "d2": 0, "d3": 0}
for p in scene.pairs:
    tier = p.get("tier")
    if tier:
        diff_counts[f"d{tier}"] = diff_counts.get(f"d{tier}", 0) + 1
my_entry["difficulty_counts"] = diff_counts  # top-level: load_manifest puts non-id/usd fields into AssetEntry.meta
my_entry["dataset_type"] = args.dataset       # required by configure_lighting

# Override USD with full-scene file per dataset (manifest's usd is near-empty background.usd):
#   interioragent     → scene_dir/{scene_key}.usda
#   internscenes-gen  → scene_dir/composed_scene.usd
#   scenesmith        → scene_dir/mujoco/usd/scene_{scene_key}.usda
full_usd: Path | None = None
if args.dataset == "interioragent":
    full_usd = scene_dir / f"{args.scene_key}.usda"
elif args.dataset == "internscenes-gen":
    full_usd = scene_dir / "composed_scene.usd"
elif args.dataset == "scenesmith":
    full_usd = scene_dir / "mujoco" / "usd" / f"scene_{args.scene_key}.usda"
if full_usd is not None and full_usd.exists():
    my_entry["usd"] = str(full_usd.resolve())
    print(f"[setup] using full-scene USD: {full_usd}")
else:
    print(f"[setup] WARN: no full-scene USD ({full_usd}); falling back to manifest's background.usd")
# Pick a difficulty that's actually present
if diff_counts.get(f"d{args.difficulty}", 0) == 0:
    for d in (1, 2, 3):
        if diff_counts.get(f"d{d}", 0) > 0:
            args.difficulty = d
            print(f"[setup] difficulty fallback → d{d}")
            break

tmp_manifest = Path(tempfile.mkdtemp(prefix="demo_render_")) / "manifest.json"
tmp_manifest.write_text(json.dumps({"scenes": [my_entry]}))
print(f"[setup] tmp manifest: {tmp_manifest}")


# ── 4. Init env, override poses, render ─────────────────────────────────────
cfg = CameraRelocalizationEnvCfg()
cfg.manifest = str(tmp_manifest)
cfg.difficulty = args.difficulty
cfg.num_variations = 1
cfg.num_repeats = len(keyframes)
cfg.camera_width = args.camera_res
cfg.camera_height = args.camera_res
cfg.num_render_warmup = 24   # internscenes-gen + scenesmith path-tracing needs longer
cfg.seed = 42
# Quality rendering (better reflections / AO; default is "balanced")
cfg.sim.render = sim_utils.RenderCfg(rendering_mode="quality")

env = gym.make("SpatialGym-CameraRelocalization-v0", cfg=cfg).unwrapped
env.reset()
print(f"[env] initialised, num_envs={env.num_envs}")

# Override pos/yaw per env to each keyframe state
for i, (state, _, _) in enumerate(keyframes):
    env._pos_idx[i, 0] = state[0]
    env._pos_idx[i, 1] = state[1]
    env._yaw_idx[i] = state[2]

env._write_camera_poses()
env.scene.write_data_to_sim()
# Multiple sim steps for lighting/rendering settle
for _ in range(3):
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
env._render_warmup()
rgb = env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()  # (N, H, W, 3)
print(f"[env] rendered tensor shape: {rgb.shape}, mean pixel: {rgb.mean():.1f}")


# ── 5. Save PNGs + meta ──────────────────────────────────────────────────────
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

meta = {
    "scene_id": scene_id,
    "dataset": args.dataset,
    "scene_key": args.scene_key,
    "S": list(S),
    "G": list(G),
    "L_opt": result.L_opt,
    "L_demo": result.L_demo,
    "grid_iou": float(result.iou),
    "fov_iou": float(result.fov_iou),
    "algorithm": "waypoint_k1",
    "waypoints": [list(w) for w in result.waypoints],
    "n_demo_states": len(result.demo_path),
    "n_keyframes": len(keyframes),
    "keyframes": [],
}
for i, (state, label, action) in enumerate(keyframes):
    png_name = f"frame_{i:02d}.png"
    Image.fromarray(rgb[i].astype(np.uint8)).save(out_dir / png_name)
    meta["keyframes"].append({
        "index": i,
        "state": list(state),
        "label": label,
        "action": action,
        "png": png_name,
    })

(out_dir / "demo_meta.json").write_text(json.dumps(meta, indent=2))
print(f"\n[DONE] {out_dir}/demo_meta.json + {len(keyframes)} PNGs")

env.close()
app.close()
