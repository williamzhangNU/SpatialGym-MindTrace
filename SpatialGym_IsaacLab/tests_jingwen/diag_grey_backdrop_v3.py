"""Test multiple grey backdrop + lighting parameter combinations.

Single-session approach: boot env once with hybrid pxr+SceneCfg setup,
then mutate light attributes between renders to test different configs.

Each config varies:
  - grey dome: color (grey level / warm tint)
  - distant light: intensity, angle (wider = softer fill)

Output: one PNG per config + one summary grid of all configs.

Usage:
    /home/user/isaacsim/python.sh diag_grey_backdrop_v3.py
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
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_grey_v3"))
parser.add_argument("--thumb", type=int, default=256)
parser.add_argument("--gutter", type=int, default=8)
parser.add_argument("--camera-res", type=int, default=512)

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

# ── Monkey-patch select_and_flatten_assets for camera_reloc ──
from collections.abc import Callable  # noqa: E402

def _select_and_flatten_assets(
    manifest_path,
    group: str = "scenes",
    filter_fn: Callable | None = None,
) -> list:
    manifest = spatial_gym.core.assets.load_manifest(manifest_path)
    entries = manifest.get(group, [])
    if filter_fn is not None:
        entries = [e for e in entries if filter_fn(e)]
    return entries

spatial_gym.core.assets.select_and_flatten_assets = _select_and_flatten_assets
spatial_gym.core.select_and_flatten_assets = _select_and_flatten_assets

_SG_NAMESPACES = [
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym",
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_figural/spatial_gym",
]
for _p in _SG_NAMESPACES:
    if _p not in spatial_gym.__path__:
        spatial_gym.__path__.append(_p)

import spatial_gym.environmental  # noqa: F401, E402

# ── Test configurations ──
# Each config: name, grey_color (r,g,b), distant_intensity, distant_angle
CONFIGS = [
    # --- Group 1: vary grey level, default distant ---
    {
        "name": "A_grey0.2_default",
        "label": "grey=0.2  dist=2.5/0.53",
        "grey": (0.2, 0.2, 0.2),
        "dist_intensity": 2.5,
        "dist_angle": 0.53,
    },
    {
        "name": "B_grey0.35_default",
        "label": "grey=0.35  dist=2.5/0.53",
        "grey": (0.35, 0.35, 0.35),
        "dist_intensity": 2.5,
        "dist_angle": 0.53,
    },
    {
        "name": "C_grey0.5_default",
        "label": "grey=0.5  dist=2.5/0.53",
        "grey": (0.5, 0.5, 0.5),
        "dist_intensity": 2.5,
        "dist_angle": 0.53,
    },
    # --- Group 2: grey=0.3, vary distant compensation ---
    {
        "name": "D_grey0.3_dist5",
        "label": "grey=0.3  dist=5.0/0.53",
        "grey": (0.3, 0.3, 0.3),
        "dist_intensity": 5.0,
        "dist_angle": 0.53,
    },
    {
        "name": "E_grey0.3_wide3",
        "label": "grey=0.3  dist=2.5/3.0",
        "grey": (0.3, 0.3, 0.3),
        "dist_intensity": 2.5,
        "dist_angle": 3.0,
    },
    {
        "name": "F_grey0.3_dist5_wide2",
        "label": "grey=0.3  dist=5.0/2.0",
        "grey": (0.3, 0.3, 0.3),
        "dist_intensity": 5.0,
        "dist_angle": 2.0,
    },
    # --- Group 3: stronger distant + lighter grey ---
    {
        "name": "G_grey0.35_dist5_wide3",
        "label": "grey=0.35  dist=5.0/3.0",
        "grey": (0.35, 0.35, 0.35),
        "dist_intensity": 5.0,
        "dist_angle": 3.0,
    },
    {
        "name": "H_grey0.4_dist6_wide2",
        "label": "grey=0.4  dist=6.0/2.0",
        "grey": (0.4, 0.4, 0.4),
        "dist_intensity": 6.0,
        "dist_angle": 2.0,
    },
    # --- Group 4: warm grey tones ---
    {
        "name": "I_warmgrey_dist4_wide2",
        "label": "warm(0.35,0.30,0.25) dist=4.0/2.0",
        "grey": (0.35, 0.30, 0.25),
        "dist_intensity": 4.0,
        "dist_angle": 2.0,
    },
    {
        "name": "J_coolgrey_dist4_wide2",
        "label": "cool(0.25,0.30,0.35) dist=4.0/2.0",
        "grey": (0.25, 0.30, 0.35),
        "dist_intensity": 4.0,
        "dist_angle": 2.0,
    },
]


# ── Helpers (reused from diag_scenecfg_grey_backdrop.py) ──

_LIGHT_TYPES = {
    "DomeLight", "DistantLight", "SphereLight", "RectLight",
    "DiskLight", "CylinderLight", "GeometryLight",
}
_STALE = ["CameraReloc_DomeLight", "CameraReloc_DistantLight", "CameraReloc_PointLight"]


def strip_lights(src_usd: Path) -> Path:
    from pxr import Usd, Sdf
    tmp_dir = Path(tempfile.mkdtemp(prefix="diag_grey_v3_"))
    src_dir = src_usd.parent
    dst_dir = tmp_dir / src_dir.name
    shutil.copytree(str(src_dir), str(dst_dir))
    tmp_usd = dst_dir / src_usd.name
    stage = Usd.Stage.Open(str(tmp_usd))
    dp = stage.GetDefaultPrim()
    base = dp.GetPath().pathString
    for name in _STALE:
        p = Sdf.Path(f"{base}/{name}")
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)
            print(f"[strip] removed {p}")
    stage.GetRootLayer().Save()
    return tmp_usd


def build_subset_manifest(orig_manifest: str, scene_id: str,
                          override_usd: Path | None = None) -> str:
    raw = json.loads(Path(orig_manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    entry = dict(by_id[scene_id])
    orig_dir = Path(orig_manifest).resolve().parent
    for key in ("usd", "walkable_cells", "difficulty_scores"):
        if key in entry and not Path(entry[key]).is_absolute():
            entry[key] = str((orig_dir / entry[key]).resolve())
    if override_usd is not None:
        entry["usd"] = str(override_usd)
    tmp_dir = Path(tempfile.mkdtemp(prefix="diag_grey_v3_manifest_"))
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
    # render multiple steps for convergence
    for _ in range(3):
        env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    env._render_warmup()
    return env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()


def apply_config(stage, num_envs: int, cfg: dict):
    """Mutate grey dome color + distant light params on the live stage."""
    from pxr import Gf

    gr, gg, gb = cfg["grey"]

    for i in range(num_envs):
        base = f"/World/envs/env_{i}"

        # Mutate grey dome color
        grey_prim = stage.GetPrimAtPath(f"{base}/scene/CameraReloc_GreyBackdropDome")
        if grey_prim.IsValid():
            a = grey_prim.GetAttribute("inputs:color")
            if a.IsValid():
                a.Set(Gf.Vec3f(gr, gg, gb))

        # Mutate distant light intensity + angle
        dist_prim = stage.GetPrimAtPath(f"{base}/CameraReloc_DistantLight")
        if dist_prim.IsValid():
            ai = dist_prim.GetAttribute("inputs:intensity")
            if not ai or not ai.IsValid():
                ai = dist_prim.GetAttribute("intensity")
            if ai and ai.IsValid():
                ai.Set(cfg["dist_intensity"])

            aa = dist_prim.GetAttribute("inputs:angle")
            if not aa or not aa.IsValid():
                aa = dist_prim.GetAttribute("angle")
            if aa and aa.IsValid():
                aa.Set(cfg["dist_angle"])

    print(f"[apply] {cfg['name']}: grey=({gr},{gg},{gb}) "
          f"dist_i={cfg['dist_intensity']} dist_angle={cfg['dist_angle']}")


def check_backdrop(imgs) -> str:
    all_sums = []
    for img in imgs:
        h, w = img.shape[:2]
        px = img[5, w // 2]
        all_sums.append(sum(int(v) for v in px))
    if all(30 < s < 600 for s in all_sums):
        return "PASS"
    elif all(s < 6 for s in all_sums):
        return "FAIL_BLACK"
    elif all(s > 720 for s in all_sums):
        return "FAIL_WHITE"
    return "PARTIAL"


def compose_summary_grid(all_results, thumb, gutter):
    """Compose a multi-row grid: one row per config, n_tasks columns."""
    n_configs = len(all_results)
    n_cols = len(all_results[0]["imgs"])

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        title_font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = title_font = ImageFont.load_default()

    label_w = 280
    title_h = 30
    row_h = thumb + gutter
    w = label_w + gutter + n_cols * (thumb + gutter)
    h = title_h + n_configs * row_h + gutter

    bg = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(bg)
    draw.text((gutter, 6),
              f"internscenes {args.scene_id} — grey backdrop parameter sweep",
              fill=(0, 0, 0), font=title_font)

    for r, res in enumerate(all_results):
        y = title_h + r * row_h
        verdict = res["verdict"]
        color = (0, 128, 0) if verdict == "PASS" else (200, 0, 0)
        draw.text((8, y + thumb // 2 - 8),
                  f"{res['label']} [{verdict}]",
                  fill=color, font=font)
        for c, img in enumerate(res["imgs"]):
            x = label_w + gutter + c * (thumb + gutter)
            im = Image.fromarray(img.astype(np.uint8)).resize(
                (thumb, thumb), Image.LANCZOS)
            bg.paste(im, (x, y))

    return bg


def main() -> None:
    raw = json.loads(Path(args.manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    orig_dir = Path(args.manifest).resolve().parent

    src = Path(by_id[args.scene_id]["usd"])
    if not src.is_absolute():
        src = (orig_dir / src).resolve()

    # 1. Strip baked lights
    stripped = strip_lights(src)

    # 2. Build manifest + sample poses
    subset = build_subset_manifest(args.manifest, args.scene_id, stripped)
    scenes = json.loads(Path(subset).read_text())["scenes"]
    pairs = sample_pairs(scenes[0]["difficulty_scores"],
                         args.difficulty, args.n_tasks, args.seed)

    # 3. Build env with initial config (config A)
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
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

    # SceneCfg: white dome (illumination) + distant light
    cfg.scene.dome_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CameraReloc_DomeLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=2.0,
            exposure=10.0,
            color=(1.0, 1.0, 1.0),
        ),
    )

    _DIST_QUAT = (0.169532, 0.037584, 0.213151, 0.961464)
    cfg.scene.distant_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CameraReloc_DistantLight",
        spawn=sim_utils.DistantLightCfg(
            intensity=2.5,
            exposure=11.0,
            angle=0.53,
            color=(1.0, 1.0, 1.0),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(rot=_DIST_QUAT),
    )

    # Monkey-patch _setup_scene: set vIPR=False on white dome, create grey dome
    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env import CameraRelocEnv
    _orig_setup = CameraRelocEnv._setup_scene

    init_grey = CONFIGS[0]["grey"]

    def _patched_setup_scene(self_env):
        _orig_setup(self_env)
        from pxr import UsdLux, Sdf, Gf
        stage = self_env.sim.stage
        for i in range(self_env.num_envs):
            base = f"/World/envs/env_{i}"

            # Set vIPR=False on white dome
            white_prim = stage.GetPrimAtPath(f"{base}/CameraReloc_DomeLight")
            if white_prim.IsValid():
                attr = white_prim.GetAttribute("visibleInPrimaryRay")
                if not attr.IsValid():
                    attr = white_prim.CreateAttribute(
                        "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool)
                attr.Set(False)

            # Create grey backdrop dome via UsdLux under scene/
            grey_path = f"{base}/scene/CameraReloc_GreyBackdropDome"
            grey_dome = UsdLux.DomeLight.Define(stage, grey_path)
            grey_dome.CreateIntensityAttr(2.0)
            grey_dome.CreateExposureAttr(10.0)
            r, g, b = init_grey
            grey_dome.CreateColorAttr(Gf.Vec3f(r, g, b))
            grey_dome.GetPrim().CreateAttribute(
                "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)

    CameraRelocEnv._setup_scene = _patched_setup_scene

    # 4. Create env (single boot)
    env = gym.make("SpatialGym-CameraReloc-v0", cfg=cfg).unwrapped
    env.reset()

    stage = env.sim.stage
    num_envs = env.num_envs

    # 5. Set poses once
    write_poses(env, pairs, "goal")

    # 6. Loop through all configs
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []

    for ci, test_cfg in enumerate(CONFIGS):
        print(f"\n{'='*60}")
        print(f"[config {ci+1}/{len(CONFIGS)}] {test_cfg['name']}")
        print(f"{'='*60}")

        # Mutate light params on stage
        apply_config(stage, num_envs, test_cfg)

        # Render (re-set poses each time to be safe)
        write_poses(env, pairs, "goal")
        rgb = render_pass(env)
        imgs = [rgb[i] for i in range(args.n_tasks)]

        verdict = check_backdrop(imgs)
        print(f"[result] {test_cfg['name']}: {verdict}")

        # Save individual grid
        title = f"{args.scene_id} — {test_cfg['label']} [{verdict}]"
        cols = len(imgs)
        title_h = 28
        tw = cols * args.thumb + (cols + 1) * args.gutter
        th = args.thumb + 2 * args.gutter + title_h
        grid = Image.new("RGB", (tw, th), (255, 255, 255))
        draw = ImageDraw.Draw(grid)
        try:
            fnt = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except OSError:
            fnt = ImageFont.load_default()
        draw.text((args.gutter, 6), title, fill=(0, 0, 0), font=fnt)
        for c, img in enumerate(imgs):
            x = args.gutter + c * (args.thumb + args.gutter)
            y = title_h + args.gutter
            im = Image.fromarray(img.astype(np.uint8)).resize(
                (args.thumb, args.thumb), Image.LANCZOS)
            grid.paste(im, (x, y))

        out_png = args.out_dir / f"{test_cfg['name']}.png"
        grid.save(out_png)
        print(f"[saved] {out_png}")

        all_results.append({
            "name": test_cfg["name"],
            "label": test_cfg["label"],
            "imgs": imgs,
            "verdict": verdict,
        })

    env.close()

    # 7. Compose summary grid (all configs, one row each)
    summary = compose_summary_grid(all_results, thumb=args.thumb, gutter=args.gutter)
    summary_path = args.out_dir / f"summary_{args.scene_id}_all_configs.png"
    summary.save(summary_path)
    print(f"\n[SAVED] summary: {summary_path} ({summary.size[0]}x{summary.size[1]})")

    app.close()


if __name__ == "__main__":
    main()
