"""Diagnostic: re-render scenesmith scene_047 with all default settings and
verify every light is actually present on the live stage after env.reset().

Goal: answer the user's question — "is only the DomeLight getting loaded? Is
the SphereLight missing? Is parallelism perturbing anything?"

What this does:
  1. Builds a subset manifest pointing at the real baked scene_047 USD.
  2. Spins up CameraRelocEnv with num_variations=1, num_repeats=6 (same shape
     as render_scenesmith_lights_cross.py + matches real parallel eval).
  3. After env.reset(), walks the live sim stage and enumerates EVERY light
     prim (any UsdLux type), dumping its full path + type + intensity +
     exposure + color + visibility. This tells us exactly what the renderer
     is actually seeing.
  4. Renders 6 goal-pose frames, composes them into a grid, saves to logs.
  5. Writes the stage dump next to the grid as a .txt for easy compare.

Exploration script — NOT part of any PR. Lives under tests_jingwen/ which is
gitignored.

Usage:
    /home/user/isaacsim/python.sh diag_scenesmith_native.py
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", type=str,
                    default="/home/user/jingwen/Data/manifest_test_mixed.json")
parser.add_argument("--scenesmith-id", type=str, default="scene_047")
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--n-tasks", type=int, default=6)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_scenesmith_diag"))
parser.add_argument("--thumb", type=int, default=320)
parser.add_argument("--gutter", type=int, default=10)
parser.add_argument("--camera-res", type=int, default=512)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

app = AppLauncher(args).app

# ── post-launch imports ──
import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Manual namespace extension workaround (see render_scenesmith_lights_cross.py)
import spatial_gym  # noqa: E402
_SG_NAMESPACES = [
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym",
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_figural/spatial_gym",
]
for _p in _SG_NAMESPACES:
    if _p not in spatial_gym.__path__:
        spatial_gym.__path__.append(_p)

import spatial_gym.environmental  # noqa: F401, E402


_LIGHT_TYPES = {
    "DomeLight", "DistantLight", "SphereLight", "RectLight",
    "DiskLight", "CylinderLight", "GeometryLight",
}


def build_subset_manifest(orig_manifest: str, scene_id: str) -> str:
    """Build a temp single-scene subset manifest. Meta paths resolved absolute."""
    raw = json.loads(Path(orig_manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    if scene_id not in by_id:
        raise ValueError(f"scene {scene_id} not in {orig_manifest}")
    entry = dict(by_id[scene_id])
    orig_dir = Path(orig_manifest).resolve().parent
    for key in ("usd", "walkable_cells", "difficulty_scores"):
        if key in entry and not Path(entry[key]).is_absolute():
            entry[key] = str((orig_dir / entry[key]).resolve())
    tmp_dir = Path(tempfile.mkdtemp(prefix="diag_scenesmith_manifest_"))
    out = tmp_dir / "subset.json"
    out.write_text(json.dumps({"scenes": [entry]}))
    return str(out)


def sample_pairs(diff_path: str, difficulty: int, n: int, seed: int) -> list[dict]:
    DIFF_RANGES = {1: (0.0, 5.0), 2: (5.0, 10.0), 3: (10.0, 50.0)}
    data = json.loads(Path(diff_path).read_text())
    d_min, d_max = DIFF_RANGES[difficulty]
    matching = [p for p in data.get("pairs", []) if d_min <= p["d"] <= d_max]
    return random.Random(seed).sample(matching, n)


def write_poses(env, pairs, key):
    for i, pair in enumerate(pairs):
        x, y, yaw = pair[key]
        env._pos_idx[i, 0] = x
        env._pos_idx[i, 1] = y
        env._yaw_idx[i] = yaw


def dump_all_lights(stage) -> list[str]:
    """Walk every prim on the live stage; dump all UsdLux lights with full attrs."""
    from pxr import UsdLux, Gf  # noqa: F401

    lines: list[str] = []
    count = 0
    for prim in stage.Traverse():
        tn = prim.GetTypeName()
        if tn not in _LIGHT_TYPES:
            continue
        count += 1
        path = prim.GetPath().pathString
        lines.append(f"[{count}] {tn}  @  {path}")

        def _read(attr_name: str, fallback_with_inputs: bool = True):
            a = prim.GetAttribute(attr_name)
            if a and a.IsValid() and a.HasAuthoredValue():
                return a.Get()
            if fallback_with_inputs and not attr_name.startswith("inputs:"):
                b = prim.GetAttribute(f"inputs:{attr_name}")
                if b and b.IsValid() and b.HasAuthoredValue():
                    return b.Get()
            return None

        for k in ["intensity", "exposure", "color", "diffuse", "specular",
                  "radius", "angle", "treatAsPoint", "texture:file"]:
            v = _read(k)
            if v is not None:
                lines.append(f"      {k} = {v}")

        vipr = prim.GetAttribute("visibleInPrimaryRay")
        if vipr and vipr.IsValid() and vipr.HasAuthoredValue():
            lines.append(f"      visibleInPrimaryRay = {vipr.Get()}")

        for op in ["xformOp:translate", "xformOp:rotateXYZ",
                   "xformOp:rotateXZY", "xformOp:scale"]:
            a = prim.GetAttribute(op)
            if a and a.IsValid() and a.HasAuthoredValue():
                lines.append(f"      {op} = {a.Get()}")

        active = prim.IsActive()
        vis = prim.GetAttribute("visibility")
        vis_val = vis.Get() if vis and vis.IsValid() else "(inherited)"
        lines.append(f"      active={active}  visibility={vis_val}")
        lines.append("")

    lines.insert(0, f"TOTAL LIGHTS ON LIVE STAGE: {count}")
    lines.insert(1, "")
    return lines


def render_pass(env):
    env._write_camera_poses()
    env.scene.write_data_to_sim()
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    env._render_warmup()
    return env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()


def compose_grid(imgs: list[np.ndarray], thumb: int, gutter: int,
                 title: str) -> Image.Image:
    cols = len(imgs)
    title_h = 28
    w = cols * thumb + (cols + 1) * gutter
    h = thumb + 2 * gutter + title_h
    bg = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(bg)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    draw.text((gutter, 6), title, fill=(0, 0, 0), font=font)
    for c, img in enumerate(imgs):
        x = gutter + c * (thumb + gutter)
        y = title_h + gutter
        im = Image.fromarray(img.astype(np.uint8)).resize(
            (thumb, thumb), Image.LANCZOS)
        bg.paste(im, (x, y))
    return bg


def main() -> None:
    subset = build_subset_manifest(args.manifest, args.scenesmith_id)
    scenes = json.loads(Path(subset).read_text())["scenes"]
    src_usd = scenes[0]["usd"]
    print(f"[diag] scenesmith USD (baked, real path): {src_usd}")
    print(f"[diag] subset manifest: {subset}")

    # Quick pre-env check: dump lights directly from the USD file
    from pxr import Usd
    pre_stage = Usd.Stage.Open(src_usd)
    print(f"[diag] pre-env: USD defaultPrim = {pre_stage.GetDefaultPrim().GetPath().pathString}")
    pre_dump = dump_all_lights(pre_stage)
    print("\n[diag] === USD FILE contents (before env init) ===")
    for line in pre_dump:
        print(line)

    pairs = sample_pairs(scenes[0]["difficulty_scores"],
                         args.difficulty, args.n_tasks, args.seed)

    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (
        CameraRelocEnvCfg,
    )

    cfg = CameraRelocEnvCfg()
    cfg.manifest = subset
    cfg.difficulty = args.difficulty
    cfg.num_variations = 1
    cfg.num_repeats = args.n_tasks
    cfg.camera_width = args.camera_res
    cfg.camera_height = args.camera_res
    cfg.seed = args.seed

    print(f"\n[diag] creating env (num_envs={cfg.num_variations * cfg.num_repeats}) ...")
    env = gym.make("SpatialGym-CameraReloc-v0", cfg=cfg).unwrapped
    env.reset()

    # Dump the LIVE stage that the renderer is actually using
    live_stage = env.sim.stage
    print(f"\n[diag] === LIVE SIM STAGE (after env.reset) ===")
    live_dump = dump_all_lights(live_stage)
    for line in live_dump:
        print(line)

    # Render
    write_poses(env, pairs, "goal")
    rgb = render_pass(env)
    imgs = [rgb[i] for i in range(args.n_tasks)]
    env.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid = compose_grid(
        imgs, thumb=args.thumb, gutter=args.gutter,
        title=f"scenesmith {args.scenesmith_id} — native bake, num_envs={args.n_tasks}",
    )
    out_png = args.out_dir / f"grid_scenesmith_{args.scenesmith_id}_native_diag.png"
    grid.save(out_png)
    print(f"\n[SAVED] {out_png}  ({grid.size[0]}×{grid.size[1]})")

    out_txt = args.out_dir / f"lights_dump_{args.scenesmith_id}.txt"
    out_txt.write_text(
        "=== USD FILE contents (before env init) ===\n"
        + "\n".join(pre_dump)
        + "\n\n=== LIVE SIM STAGE (after env.reset) ===\n"
        + "\n".join(live_dump)
    )
    print(f"[SAVED] {out_txt}")

    app.close()


if __name__ == "__main__":
    main()
