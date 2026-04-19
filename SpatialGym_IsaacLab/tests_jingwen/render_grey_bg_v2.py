"""Render internscenes 10038 with a grey backdrop baked into a temp USD.

Exploration script — NOT part of the PR. Lives under tests_jingwen/ which is
gitignored, so nothing here can leak.

Approach: open the scene USD offline, set the existing CameraReloc_DomeLight
``visibleInPrimaryRay`` to False, add a second dim grey DomeLight under the
defaultPrim, and Export to a temp USD. Then point the manifest at that temp
USD. Because the new dome exists in the USD *before* env.reset(), Isaac Lab's
fabric scene delegate picks it up — unlike runtime prim additions, which
fabric silently ignores.

Pass 1 renders a single grey level (0.2) to validate the approach. If the
backdrop pixel is grey (not black, not white), pass 2 renders 4 grey levels
and composes a comparison grid.

Usage:
    /home/user/isaacsim/python.sh render_grey_bg_v2.py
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
parser.add_argument("--scene-id", type=str, default="10038")
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--n-tasks", type=int, default=6)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_grey_v2"))
parser.add_argument("--thumb", type=int, default=320)
parser.add_argument("--gutter", type=int, default=10)
parser.add_argument("--camera-res", type=int, default=512)
parser.add_argument("--grey", type=float, default=0.2,
                    help="Single grey level for pass-1 validation")
parser.add_argument("--dome-intensity", type=float, default=1.0,
                    help="Grey dome intensity attr")
parser.add_argument("--dome-exposure", type=float, default=0.0,
                    help="Grey dome exposure attr (effective radiance = intensity*2^exposure*color)")
parser.add_argument("--fallback", type=str, default="none",
                    choices=["none", "path_order", "intensity", "replace"],
                    help="Fallback strategy if baseline fails")

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

app = AppLauncher(args).app

# ── post-launch imports ──
import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import spatial_gym.environmental  # noqa: F401


def patch_usd_with_grey_dome(src_usd: Path, grey: float,
                             fallback: str = "none",
                             dome_intensity: float = 1.0,
                             dome_exposure: float = 0.0) -> Path:
    """Open src_usd, inject grey backdrop dome, export to a temp file.

    Baseline: keep existing CameraReloc_DomeLight but flip vIPR=False; add a
    new dim grey dome under defaultPrim.

    Fallbacks:
        path_order: name new dome so it sorts before bake dome
        intensity:  use tiny color + high intensity to dominate selection
        replace:    remove bake dome entirely, grey dome is the only dome
    """
    from pxr import Usd, UsdLux, Sdf, Gf

    stage = Usd.Stage.Open(str(src_usd))
    if not stage:
        raise RuntimeError(f"could not open {src_usd}")

    dp = stage.GetDefaultPrim()
    if not dp.IsValid():
        raise RuntimeError(f"no defaultPrim in {src_usd}")
    base = dp.GetPath().pathString
    print(f"[patch] defaultPrim: {base}")

    bake_dome_path = f"{base}/CameraReloc_DomeLight"
    bake_dome = stage.GetPrimAtPath(bake_dome_path)
    if not bake_dome.IsValid():
        raise RuntimeError(f"expected {bake_dome_path} to exist in {src_usd}")

    if fallback == "replace":
        stage.RemovePrim(Sdf.Path(bake_dome_path))
        print(f"[patch] removed {bake_dome_path}")
    else:
        attr = bake_dome.GetAttribute("visibleInPrimaryRay")
        if not attr.IsValid():
            attr = bake_dome.CreateAttribute(
                "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool)
        attr.Set(False)
        print(f"[patch] {bake_dome_path} visibleInPrimaryRay=False")

    grey_name = ("AAA_GreyBackdropDome" if fallback == "path_order"
                 else "CameraReloc_GreyBackdropDome")
    grey_path = f"{base}/{grey_name}"
    grey_dome = UsdLux.DomeLight.Define(stage, grey_path)
    if fallback == "intensity":
        grey_dome.CreateIntensityAttr(1.0)
        grey_dome.CreateExposureAttr(10.0)
        grey_dome.CreateColorAttr(Gf.Vec3f(0.001, 0.001, 0.001))
    else:
        grey_dome.CreateIntensityAttr(dome_intensity)
        grey_dome.CreateExposureAttr(dome_exposure)
        grey_dome.CreateColorAttr(Gf.Vec3f(grey, grey, grey))
    grey_dome.GetPrim().CreateAttribute(
        "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
    print(f"[patch] added {grey_path} grey={grey} fallback={fallback}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="grey_bg_v2_"))
    tmp_usd = tmp_dir / src_usd.name
    stage.GetRootLayer().Export(str(tmp_usd))
    print(f"[patch] exported → {tmp_usd}")
    return tmp_usd


def build_patched_manifest(orig_manifest: str, scene_id: str,
                           patched_usd: Path) -> str:
    """Build a temp subset manifest whose single entry points at patched_usd.

    Keeps walkable_cells / difficulty_scores as absolute paths from the
    original manifest so the env can still find its metadata.
    """
    raw = json.loads(Path(orig_manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    if scene_id not in by_id:
        raise ValueError(f"scene {scene_id} not in {orig_manifest}")

    entry = dict(by_id[scene_id])
    orig_dir = Path(orig_manifest).resolve().parent
    for key in ("usd", "walkable_cells", "difficulty_scores"):
        if key in entry and not Path(entry[key]).is_absolute():
            entry[key] = str((orig_dir / entry[key]).resolve())
    entry["usd"] = str(patched_usd)

    tmp_dir = Path(tempfile.mkdtemp(prefix="grey_bg_v2_manifest_"))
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


def render_pass(env):
    env._write_camera_poses()
    env.scene.write_data_to_sim()
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    env._render_warmup()
    return env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()


def compose_single_grid(imgs: list[np.ndarray], thumb: int, gutter: int,
                        title: str) -> Image.Image:
    cols = 6
    rows = 1
    title_h = 28
    w = cols * thumb + (cols + 1) * gutter
    h = rows * thumb + (rows + 1) * gutter + title_h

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


def sample_backdrop_pixels(imgs: list[np.ndarray]) -> list[tuple[int, int, int]]:
    """Sample the top-center pixel of each thumbnail — usually backdrop."""
    samples = []
    for img in imgs:
        h, w = img.shape[:2]
        samples.append(tuple(int(v) for v in img[5, w // 2]))
    return samples


def main() -> None:
    raw = json.loads(Path(args.manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    orig_entry = by_id[args.scene_id]
    orig_dir = Path(args.manifest).resolve().parent
    src_usd = Path(orig_entry["usd"])
    if not src_usd.is_absolute():
        src_usd = (orig_dir / src_usd).resolve()
    print(f"[main] source USD: {src_usd}")

    # Step 1: patch the USD with grey backdrop
    patched_usd = patch_usd_with_grey_dome(
        src_usd, args.grey, args.fallback,
        dome_intensity=args.dome_intensity, dome_exposure=args.dome_exposure)

    # Step 2: build a manifest pointing at the patched USD
    subset_manifest = build_patched_manifest(
        args.manifest, args.scene_id, patched_usd)
    print(f"[main] subset manifest: {subset_manifest}")

    # Step 3: sample pairs from the ORIGINAL difficulty_scores file
    scenes = json.loads(Path(subset_manifest).read_text())["scenes"]
    pairs = sample_pairs(scenes[0]["difficulty_scores"],
                         args.difficulty, args.n_tasks, args.seed)

    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (
        CameraRelocEnvCfg,
    )

    cfg = CameraRelocEnvCfg()
    cfg.manifest = subset_manifest
    cfg.difficulty = args.difficulty
    cfg.num_variations = 1
    cfg.num_repeats = args.n_tasks
    cfg.camera_width = args.camera_res
    cfg.camera_height = args.camera_res
    cfg.seed = args.seed

    env = gym.make("SpatialGym-CameraReloc-v0", cfg=cfg).unwrapped
    env.reset()

    # Step 4: render 6 goal views
    write_poses(env, pairs, "goal")
    rgb = render_pass(env)
    env.close()

    imgs = [rgb[i] for i in range(args.n_tasks)]

    # Step 5: sample backdrop pixels for pass/fail signal
    samples = sample_backdrop_pixels(imgs)
    print(f"[verify] backdrop samples (top-center of each thumb):")
    for i, s in enumerate(samples):
        print(f"   thumb {i}: {s}")

    sums = [sum(s) for s in samples]
    if all(s < 6 for s in sums):
        verdict = "FAIL: backdrop is pure black (grey dome was ignored)"
    elif all(s > 720 for s in sums):
        verdict = "FAIL: backdrop is saturated white"
    elif all(30 < s < 600 for s in sums):
        verdict = "PASS: backdrop is grey"
    else:
        verdict = "PARTIAL: mixed — some thumbs may be showing scene content"
    print(f"[verify] {verdict}")

    # Step 6: save grid
    args.out_dir.mkdir(parents=True, exist_ok=True)
    title = (f"{args.scene_id} — grey={args.grey} fallback={args.fallback} "
             f"[{verdict.split(':')[0]}]")
    grid = compose_single_grid(imgs, thumb=args.thumb, gutter=args.gutter,
                               title=title)
    tag = f"{args.fallback}" if args.fallback != "none" else "baseline"
    out = (args.out_dir /
           f"grid_{args.scene_id}_grey{args.grey}_i{args.dome_intensity}_e{args.dome_exposure}_{tag}.png")
    grid.save(out)
    print(f"[SAVED] {out}  ({grid.size[0]}×{grid.size[1]})")

    app.close()


if __name__ == "__main__":
    main()
