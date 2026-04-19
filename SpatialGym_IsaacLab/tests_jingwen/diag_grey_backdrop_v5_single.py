"""Test single HDRI dome config — called by shell loop.

Usage:
    /home/user/isaacsim/python.sh diag_grey_backdrop_v5_single.py \
        --texture overcast --dome-i 100 --dome-e 1.0 --config-name overcast_eff200x
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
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
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_grey_v5"))
parser.add_argument("--thumb", type=int, default=256)
parser.add_argument("--gutter", type=int, default=8)
parser.add_argument("--camera-res", type=int, default=512)
parser.add_argument("--hdri-dir", type=str,
                    default="/home/user/jingwen/SpatialGym/logs")
# Single config params
parser.add_argument("--texture", type=str, required=True,
                    choices=["overcast", "sunset", "dusk"])
parser.add_argument("--dome-i", type=float, required=True)
parser.add_argument("--dome-e", type=float, required=True)
parser.add_argument("--dist-i", type=float, default=2.5)
parser.add_argument("--dist-e", type=float, default=11.0)
parser.add_argument("--dist-angle", type=float, default=0.53)
parser.add_argument("--config-name", type=str, required=True)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import spatial_gym  # noqa: E402
import spatial_gym.core  # noqa: E402
import spatial_gym.core.assets  # noqa: E402

def _select_and_flatten_assets(manifest_path, group="scenes", filter_fn=None):
    manifest = spatial_gym.core.assets.load_manifest(manifest_path)
    entries = manifest.get(group, [])
    if filter_fn is not None:
        entries = [e for e in entries if filter_fn(e)]
    return entries

spatial_gym.core.assets.select_and_flatten_assets = _select_and_flatten_assets
spatial_gym.core.select_and_flatten_assets = _select_and_flatten_assets

_SG_NS = [
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym",
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_figural/spatial_gym",
]
for _p in _SG_NS:
    if _p not in spatial_gym.__path__:
        spatial_gym.__path__.append(_p)

import spatial_gym.environmental  # noqa: F401, E402

_STALE = ["CameraReloc_DomeLight", "CameraReloc_DistantLight", "CameraReloc_PointLight"]

TEXTURES = {
    "overcast": "dreamstime_xxl_109753906_rgb.jpg",
    "sunset":   "dreamstime_xxl_179611287.jpg",
    "dusk":     "dreamstime_xxl_199053995.jpg",
}


def patch_usd(src_usd, hdri_path, dome_i, dome_e, dist_i, dist_e, dist_angle, name):
    from pxr import Usd, UsdLux, UsdGeom, Sdf, Gf

    tmp_dir = Path(tempfile.mkdtemp(prefix="diag_v5s_"))
    src_dir = src_usd.parent
    dst_dir = tmp_dir / src_dir.name
    shutil.copytree(str(src_dir), str(dst_dir))
    tmp_usd = dst_dir / src_usd.name

    hdri_dst = dst_dir / Path(hdri_path).name
    shutil.copy2(hdri_path, str(hdri_dst))

    stage = Usd.Stage.Open(str(tmp_usd))
    base = stage.GetDefaultPrim().GetPath().pathString

    for n in _STALE:
        p = Sdf.Path(f"{base}/{n}")
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)

    dome_path = f"{base}/CameraReloc_DomeLight"
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(dome_i)
    dome.CreateExposureAttr(dome_e)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)
    dome.CreateTextureFileAttr(f"./{Path(hdri_path).name}")
    dome.CreateTextureFormatAttr("latlong")
    dome.GetPrim().CreateAttribute(
        "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)

    dist_path = f"{base}/CameraReloc_DistantLight"
    dist = UsdLux.DistantLight.Define(stage, dist_path)
    dist.CreateIntensityAttr(dist_i)
    dist.CreateExposureAttr(dist_e)
    dist.CreateAngleAttr(dist_angle)
    dist.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dist_prim = stage.GetPrimAtPath(dist_path)
    xform = UsdGeom.Xformable(dist_prim)
    xform.AddRotateXYZOp()
    dist_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(25.0, 0.0, 160.0))

    eff = dome_i * (2 ** dome_e)
    print(f"[patch] {name}: dome i={dome_i} e={dome_e} (eff={eff:.0f}x), "
          f"dist i={dist_i} e={dist_e} angle={dist_angle}")

    stage.GetRootLayer().Save()
    return tmp_usd, tmp_dir


def build_manifest(orig_manifest, scene_id, override_usd):
    raw = json.loads(Path(orig_manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    entry = dict(by_id[scene_id])
    orig_dir = Path(orig_manifest).resolve().parent
    for key in ("usd", "walkable_cells", "difficulty_scores"):
        if key in entry and not Path(entry[key]).is_absolute():
            entry[key] = str((orig_dir / entry[key]).resolve())
    entry["usd"] = str(override_usd)
    tmp = Path(tempfile.mkdtemp(prefix="v5s_manifest_")) / "subset.json"
    tmp.write_text(json.dumps({"scenes": [entry]}))
    return str(tmp), tmp.parent


def main():
    raw = json.loads(Path(args.manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    orig_dir = Path(args.manifest).resolve().parent
    src = Path(by_id[args.scene_id]["usd"])
    if not src.is_absolute():
        src = (orig_dir / src).resolve()

    entry = next(s for s in raw["scenes"] if s["id"] == args.scene_id)
    diff_path = entry["difficulty_scores"]
    if not Path(diff_path).is_absolute():
        diff_path = str((orig_dir / diff_path).resolve())
    data = json.loads(Path(diff_path).read_text())
    d_min, d_max = {1: (0.0, 5.0), 2: (5.0, 10.0), 3: (10.0, 50.0)}[args.difficulty]
    matching = [p for p in data.get("pairs", []) if d_min <= p["d"] <= d_max]
    pairs = random.Random(args.seed).sample(matching, args.n_tasks)

    hdri_path = str(Path(args.hdri_dir) / TEXTURES[args.texture])
    patched, usd_tmp = patch_usd(
        src, hdri_path, args.dome_i, args.dome_e,
        args.dist_i, args.dist_e, args.dist_angle, args.config_name)
    manifest, manifest_tmp = build_manifest(args.manifest, args.scene_id, patched)

    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (
        CameraRelocEnvCfg,
    )
    env_cfg = CameraRelocEnvCfg()
    env_cfg.manifest = manifest
    env_cfg.difficulty = args.difficulty
    env_cfg.num_variations = 1
    env_cfg.num_repeats = args.n_tasks
    env_cfg.camera_width = args.camera_res
    env_cfg.camera_height = args.camera_res
    env_cfg.seed = args.seed

    env = gym.make("SpatialGym-CameraReloc-v0", cfg=env_cfg).unwrapped
    env.reset()

    # Write poses and render
    for i, pair in enumerate(pairs):
        x, y, yaw = pair["goal"]
        env._pos_idx[i, 0] = x
        env._pos_idx[i, 1] = y
        env._yaw_idx[i] = yaw

    env._write_camera_poses()
    env.scene.write_data_to_sim()
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    env._render_warmup()
    rgb = env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()
    imgs = [rgb[i] for i in range(args.n_tasks)]
    env.close()

    # Check backdrop
    sums = [sum(int(v) for v in img[5, img.shape[1]//2]) for img in imgs]
    if all(30 < s < 600 for s in sums):
        verdict = "PASS"
    elif all(s < 6 for s in sums):
        verdict = "FAIL_BLACK"
    elif all(s > 720 for s in sums):
        verdict = "FAIL_WHITE"
    else:
        verdict = "PARTIAL"

    eff = args.dome_i * (2 ** args.dome_e)
    label = f"{args.texture} i={args.dome_i}/e={args.dome_e} ({eff:.0f}x)"
    print(f"[result] {args.config_name}: {verdict}")

    # Save grid
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols = len(imgs)
    title = f"{args.scene_id} — {label} [{verdict}]"
    title_h = 28
    tw = cols * args.thumb + (cols + 1) * args.gutter
    th = args.thumb + 2 * args.gutter + title_h
    grid = Image.new("RGB", (tw, th), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    try:
        fnt = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except OSError:
        fnt = ImageFont.load_default()
    draw.text((args.gutter, 6), title, fill=(0, 0, 0), font=fnt)
    for c, img in enumerate(imgs):
        x = args.gutter + c * (args.thumb + args.gutter)
        y = title_h + args.gutter
        im = Image.fromarray(img.astype(np.uint8)).resize(
            (args.thumb, args.thumb), Image.LANCZOS)
        grid.paste(im, (x, y))
    out_png = args.out_dir / f"{args.config_name}.png"
    grid.save(out_png)
    print(f"[saved] {out_png}")

    # Cleanup
    shutil.rmtree(str(usd_tmp), ignore_errors=True)
    shutil.rmtree(str(manifest_tmp), ignore_errors=True)

    app.close()


if __name__ == "__main__":
    main()
