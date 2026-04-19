"""Test HDRI-textured dome for grey backdrop — v5b (fixed grayscale + wider range).

Root cause of v4's RED backdrop: overcast JPG was grayscale (mode=L, single channel).
Kit interprets single-channel as R-only → pure red dome. NOT an intensity issue.

interioragent reference: i=100, e=1.0 (eff=200×), texture=buikslotermeerplein_4k.hdr
  → works fine because it's a real HDR file with RGB channels

v5b tests:
  - Overcast: RGB-converted version (no longer grayscale)
  - Range: eff=20× to 200× (covering up to interioragent's settings)
  - Cleanup temp dirs between configs to avoid filling disk
  - 3 textures × 4 intensity levels = 12 configs

Usage:
    /home/user/isaacsim/python.sh diag_grey_backdrop_v5_hdri.py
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

# ── Monkey-patch select_and_flatten_assets ──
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

# Textures — overcast is RGB-converted (original was grayscale mode=L → red on Kit)
TEXTURES = {
    "overcast": "dreamstime_xxl_109753906_rgb.jpg",  # grey overcast sky (RGB)
    "sunset":   "dreamstime_xxl_179611287.jpg",       # blue sky + sunset
    "dusk":     "dreamstime_xxl_199053995.jpg",       # purple/blue dusk
}


def patch_usd(src_usd: Path, hdri_path: str, config: dict) -> Path:
    """Patch USD: strip old lights, add HDRI-textured dome + distant light."""
    from pxr import Usd, UsdLux, UsdGeom, Sdf, Gf

    tmp_dir = Path(tempfile.mkdtemp(prefix="diag_grey_v5_"))
    src_dir = src_usd.parent
    dst_dir = tmp_dir / src_dir.name
    shutil.copytree(str(src_dir), str(dst_dir))
    tmp_usd = dst_dir / src_usd.name

    # Copy HDRI into scene directory so relative path works
    hdri_dst = dst_dir / Path(hdri_path).name
    shutil.copy2(hdri_path, str(hdri_dst))

    stage = Usd.Stage.Open(str(tmp_usd))
    dp = stage.GetDefaultPrim()
    base = dp.GetPath().pathString

    # Remove old lights
    for name in _STALE:
        p = Sdf.Path(f"{base}/{name}")
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)

    name = config["name"]
    print(f"[patch] {name}")

    # Single dome with HDRI texture
    dome_path = f"{base}/CameraReloc_DomeLight"
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(config["dome_intensity"])
    dome.CreateExposureAttr(config["dome_exposure"])
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)
    dome.CreateTextureFileAttr(f"./{Path(hdri_path).name}")
    dome.CreateTextureFormatAttr("latlong")
    dome.GetPrim().CreateAttribute(
        "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
    eff = config["dome_intensity"] * (2 ** config["dome_exposure"])
    print(f"  dome: i={config['dome_intensity']} e={config['dome_exposure']} "
          f"(eff={eff:.0f}x) tex={Path(hdri_path).name}")

    # DistantLight — same as internscenes
    dist_path = f"{base}/CameraReloc_DistantLight"
    dist = UsdLux.DistantLight.Define(stage, dist_path)
    dist.CreateIntensityAttr(config["dist_intensity"])
    dist.CreateExposureAttr(config["dist_exposure"])
    dist.CreateAngleAttr(config["dist_angle"])
    dist.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    dist_prim = stage.GetPrimAtPath(dist_path)
    xform = UsdGeom.Xformable(dist_prim)
    xform.AddRotateXYZOp()
    dist_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(25.0, 0.0, 160.0))
    print(f"  dist: i={config['dist_intensity']} e={config['dist_exposure']} "
          f"angle={config['dist_angle']}")

    stage.GetRootLayer().Save()
    return tmp_usd, tmp_dir  # return tmp_dir for cleanup


def build_manifest(orig_manifest: str, scene_id: str, override_usd: Path) -> str:
    raw = json.loads(Path(orig_manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    entry = dict(by_id[scene_id])
    orig_dir = Path(orig_manifest).resolve().parent
    for key in ("usd", "walkable_cells", "difficulty_scores"):
        if key in entry and not Path(entry[key]).is_absolute():
            entry[key] = str((orig_dir / entry[key]).resolve())
    entry["usd"] = str(override_usd)
    tmp = Path(tempfile.mkdtemp(prefix="v5_manifest_")) / "subset.json"
    tmp.write_text(json.dumps({"scenes": [entry]}))
    return str(tmp), tmp.parent  # return manifest dir for cleanup


def sample_pairs(diff_path, difficulty, n, seed):
    data = json.loads(Path(diff_path).read_text())
    d_min, d_max = {1: (0.0, 5.0), 2: (5.0, 10.0), 3: (10.0, 50.0)}[difficulty]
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


def check_backdrop(imgs):
    sums = [sum(int(v) for v in img[5, img.shape[1]//2]) for img in imgs]
    if all(30 < s < 600 for s in sums):
        return "PASS"
    elif all(s < 6 for s in sums):
        return "FAIL_BLACK"
    elif all(s > 720 for s in sums):
        return "FAIL_WHITE"
    return "PARTIAL"


def _build_configs():
    """3 textures x 4 intensity levels = 12 configs.

    interioragent uses i=100, e=1.0 (eff=200x) with real HDR.
    Our JPGs are 8-bit (max pixel 1.0). Test 20x to 200x range.
    DistantLight unchanged from internscenes (carries room illumination).
    """
    intensity_levels = [
        # (dome_i, dome_e, dist_i, dist_e, dist_angle, label)
        (5.0,   2.0, 2.5, 11.0, 0.53, "eff20x"),     # 5×4 = 20×
        (10.0,  3.0, 2.5, 11.0, 0.53, "eff80x"),     # 10×8 = 80×
        (100.0, 0.0, 2.5, 11.0, 0.53, "eff100x"),    # 100×1 = 100×
        (100.0, 1.0, 2.5, 11.0, 0.53, "eff200x"),    # 100×2 = 200× (= interioragent)
    ]
    configs = []
    for tex_key, tex_file in TEXTURES.items():
        for di, de, disti, diste, dista, suffix in intensity_levels:
            eff = di * (2 ** de)
            configs.append({
                "name": f"{tex_key}_{suffix}",
                "label": f"{tex_key} i={di}/e={de} ({eff:.0f}x)",
                "texture": tex_file,
                "dome_intensity": di,
                "dome_exposure": de,
                "dist_intensity": disti,
                "dist_exposure": diste,
                "dist_angle": dista,
            })
    return configs

CONFIGS = _build_configs()


def main():
    raw = json.loads(Path(args.manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    orig_dir = Path(args.manifest).resolve().parent
    src = Path(by_id[args.scene_id]["usd"])
    if not src.is_absolute():
        src = (orig_dir / src).resolve()

    scenes_meta = json.loads(Path(args.manifest).read_text())
    entry = next(s for s in scenes_meta["scenes"] if s["id"] == args.scene_id)
    diff_path = entry["difficulty_scores"]
    if not Path(diff_path).is_absolute():
        diff_path = str((orig_dir / diff_path).resolve())
    pairs = sample_pairs(diff_path, args.difficulty, args.n_tasks, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    for ci, cfg in enumerate(CONFIGS):
        print(f"\n{'='*60}")
        print(f"[config {ci+1}/{len(CONFIGS)}] {cfg['name']}")
        print(f"{'='*60}")

        # Patch USD with this config's lights
        hdri_path = str(Path(args.hdri_dir) / cfg["texture"])
        patched, usd_tmp_dir = patch_usd(src, hdri_path, cfg)
        manifest, manifest_tmp_dir = build_manifest(
            args.manifest, args.scene_id, patched)

        # Create env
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

        # Render
        write_poses(env, pairs, "goal")
        rgb = render_pass(env)
        imgs = [rgb[i] for i in range(args.n_tasks)]
        env.close()

        verdict = check_backdrop(imgs)
        print(f"[result] {cfg['name']}: {verdict}")

        # Save individual grid
        cols = len(imgs)
        title = f"{args.scene_id} — {cfg['label']} [{verdict}]"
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
        out_png = args.out_dir / f"{cfg['name']}.png"
        grid.save(out_png)
        print(f"[saved] {out_png}")

        all_results.append({"name": cfg["name"], "label": cfg["label"],
                            "imgs": imgs, "verdict": verdict})

        # Cleanup temp dirs to avoid filling disk
        shutil.rmtree(str(usd_tmp_dir), ignore_errors=True)
        shutil.rmtree(str(manifest_tmp_dir), ignore_errors=True)
        print(f"[cleanup] removed temp dirs")

    # Summary grid
    n_configs = len(all_results)
    n_cols = args.n_tasks
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
        tfont = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = tfont = ImageFont.load_default()

    label_w = 340
    title_h = 30
    row_h = args.thumb + args.gutter
    w = label_w + args.gutter + n_cols * (args.thumb + args.gutter)
    h = title_h + n_configs * row_h + args.gutter
    bg = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(bg)
    draw.text((args.gutter, 6),
              f"internscenes {args.scene_id} — HDRI dome v5b "
              f"(3 tex x 4 levels, fixed RGB, 20-200x range)",
              fill=(0, 0, 0), font=tfont)
    for r, res in enumerate(all_results):
        y = title_h + r * row_h
        clr = (0, 128, 0) if res["verdict"] == "PASS" else (200, 0, 0)
        draw.text((8, y + args.thumb // 2 - 8),
                  f"{res['label']} [{res['verdict']}]", fill=clr, font=font)
        for c, img in enumerate(res["imgs"]):
            x = label_w + args.gutter + c * (args.thumb + args.gutter)
            im = Image.fromarray(img.astype(np.uint8)).resize(
                (args.thumb, args.thumb), Image.LANCZOS)
            bg.paste(im, (x, y))
    summary_path = args.out_dir / f"summary_{args.scene_id}_hdri_v5b.png"
    bg.save(summary_path)
    print(f"\n[SAVED] {summary_path}")

    app.close()


if __name__ == "__main__":
    main()
