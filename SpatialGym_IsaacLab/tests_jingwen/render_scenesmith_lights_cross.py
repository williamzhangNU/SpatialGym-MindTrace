"""Render internscenes 10038 using scenesmith's lighting, side-by-side with
scenesmith scene_047's native render.

Exploration script — NOT part of any PR. Lives under tests_jingwen/ which is
gitignored.

Goal: see if unifying all datasets under scenesmith's lighting (peach
DomeLight + SphereLight point) gives acceptable visual results on non-
scenesmith scenes. If yes, we can use cross-dataset shared lighting in
mixed parallel runs; if no, fall back to same-dataset parallelism.

Approach: patch internscenes 10038's USD offline — strip the existing
CameraReloc_* lights, add scenesmith's lights under defaultPrim — export
to a temp USD, point manifest at it. scenesmith scene_047 is already baked
with scenesmith lights so it's rendered as-is.

Usage:
    /home/user/isaacsim/python.sh render_scenesmith_lights_cross.py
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
parser.add_argument("--internscenes-id", type=str, default="10038")
parser.add_argument("--scenesmith-id", type=str, default="scene_047")
parser.add_argument("--difficulty", type=int, default=1)
parser.add_argument("--n-tasks", type=int, default=6)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_scenesmith_cross"))
parser.add_argument("--thumb", type=int, default=320)
parser.add_argument("--gutter", type=int, default=10)
parser.add_argument("--camera-res", type=int, default=512)
parser.add_argument("--skip-internscenes", action="store_true")
parser.add_argument("--skip-scenesmith", action="store_true")

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

app = AppLauncher(args).app

# ── post-launch imports ──
import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Manual namespace extension — the three spatial_gym/__init__.py files aren't
# PEP 420 namespaces, so the core __init__.py blocks env/figural from being
# found. Append the other two paths to spatial_gym.__path__ so submodule
# resolution walks all three.
import spatial_gym  # noqa: E402
_SG_NAMESPACES = [
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_environmental/spatial_gym",
    "/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/source/spatial_gym_figural/spatial_gym",
]
for _p in _SG_NAMESPACES:
    if _p not in spatial_gym.__path__:
        spatial_gym.__path__.append(_p)

import spatial_gym.environmental  # noqa: F401, E402


_STALE = ["CameraReloc_DomeLight", "CameraReloc_DistantLight", "CameraReloc_PointLight"]


def patch_usd_with_scenesmith_lights(src_usd: Path) -> Path:
    """Strip CameraReloc_* lights from src_usd, add scenesmith's lights under
    defaultPrim, export to a temp file. Values match bake_scene_lighting.py
    _bake_scenesmith exactly (intensity=1.3, exposure=9.5, peach dome +
    SphereLight point at (4,1,6), intensity=100000, radius=0.02)."""
    from pxr import Usd, UsdLux, UsdGeom, Sdf, Gf

    stage = Usd.Stage.Open(str(src_usd))
    if not stage:
        raise RuntimeError(f"could not open {src_usd}")

    dp = stage.GetDefaultPrim()
    if not dp.IsValid():
        raise RuntimeError(f"no defaultPrim in {src_usd}")
    base = dp.GetPath().pathString
    print(f"[patch] defaultPrim: {base}")

    for name in _STALE:
        p = Sdf.Path(f"{base}/{name}")
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)
            print(f"[patch] removed {p}")

    dome_path = Sdf.Path(f"{base}/CameraReloc_DomeLight")
    dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(1.3)
    dome.CreateExposureAttr(9.5)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 0.855, 0.725))
    dome.CreateDiffuseAttr(1.0)
    dome.CreateSpecularAttr(1.0)
    print(f"[patch] + DomeLight {dome_path} (peach 1.3/9.5)")

    point_path = Sdf.Path(f"{base}/CameraReloc_PointLight")
    point = UsdLux.SphereLight.Define(stage, point_path)
    point.CreateIntensityAttr(100000.0)
    point.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    point.CreateTreatAsPointAttr(True)
    point.CreateRadiusAttr(0.02)
    point_prim = stage.GetPrimAtPath(point_path)
    xform = UsdGeom.Xformable(point_prim)
    xform.AddTranslateOp()
    point_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(4.0, 1.0, 6.0))
    print(f"[patch] + SphereLight {point_path} (100000 @ (4,1,6))")

    tmp_dir = Path(tempfile.mkdtemp(prefix="scenesmith_cross_"))
    tmp_usd = tmp_dir / src_usd.name
    stage.GetRootLayer().Export(str(tmp_usd))
    print(f"[patch] exported → {tmp_usd}")
    return tmp_usd


def build_manifest(orig_manifest: str, scene_id: str,
                   override_usd: Path | None) -> str:
    """Build a temp subset manifest with a single scene entry.

    If override_usd is given, that replaces the entry's usd path. Meta paths
    (walkable_cells, difficulty_scores) are always resolved against the
    original manifest dir.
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
    if override_usd is not None:
        entry["usd"] = str(override_usd)

    tmp_dir = Path(tempfile.mkdtemp(prefix="scenesmith_cross_manifest_"))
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


def compose_grid(imgs: list[np.ndarray], thumb: int, gutter: int,
                 title: str) -> Image.Image:
    cols = len(imgs)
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


def run_one(scene_id: str, subset_manifest: str, n_tasks: int,
            difficulty: int, seed: int, camera_res: int) -> list[np.ndarray]:
    scenes = json.loads(Path(subset_manifest).read_text())["scenes"]
    pairs = sample_pairs(scenes[0]["difficulty_scores"], difficulty, n_tasks, seed)

    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (
        CameraRelocEnvCfg,
    )

    cfg = CameraRelocEnvCfg()
    cfg.manifest = subset_manifest
    cfg.difficulty = difficulty
    cfg.num_variations = 1
    cfg.num_repeats = n_tasks
    cfg.camera_width = camera_res
    cfg.camera_height = camera_res
    cfg.seed = seed

    env = gym.make("SpatialGym-CameraReloc-v0", cfg=cfg).unwrapped
    env.reset()
    write_poses(env, pairs, "goal")
    rgb = render_pass(env)
    env.close()
    return [rgb[i] for i in range(n_tasks)]


def main() -> None:
    raw = json.loads(Path(args.manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    orig_dir = Path(args.manifest).resolve().parent

    # ── 1. Patch internscenes 10038 with scenesmith lights
    inter_src = Path(by_id[args.internscenes_id]["usd"])
    if not inter_src.is_absolute():
        inter_src = (orig_dir / inter_src).resolve()
    print(f"[main] internscenes source: {inter_src}")
    patched_inter = patch_usd_with_scenesmith_lights(inter_src)

    # ── 2. Manifests
    inter_manifest = build_manifest(args.manifest, args.internscenes_id, patched_inter)
    smith_manifest = build_manifest(args.manifest, args.scenesmith_id, None)
    print(f"[main] internscenes manifest → {inter_manifest}")
    print(f"[main] scenesmith manifest → {smith_manifest}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ── 3. Render internscenes 10038 with scenesmith lights
    print("\n[main] === render internscenes w/ scenesmith lights ===")
    inter_imgs = run_one(
        args.internscenes_id, inter_manifest, args.n_tasks,
        args.difficulty, args.seed, args.camera_res,
    )
    grid1 = compose_grid(
        inter_imgs, thumb=args.thumb, gutter=args.gutter,
        title=f"internscenes {args.internscenes_id} — scenesmith lights (peach dome 1.3/9.5 + sphere point)",
    )
    out1 = args.out_dir / f"grid_internscenes_{args.internscenes_id}_with_scenesmith_lights.png"
    grid1.save(out1)
    print(f"[SAVED] {out1}  ({grid1.size[0]}×{grid1.size[1]})")

    # ── 4. Render scenesmith scene_047 native
    print("\n[main] === render scenesmith native ===")
    smith_imgs = run_one(
        args.scenesmith_id, smith_manifest, args.n_tasks,
        args.difficulty, args.seed, args.camera_res,
    )
    grid2 = compose_grid(
        smith_imgs, thumb=args.thumb, gutter=args.gutter,
        title=f"scenesmith {args.scenesmith_id} — native bake",
    )
    out2 = args.out_dir / f"grid_scenesmith_{args.scenesmith_id}_native.png"
    grid2.save(out2)
    print(f"[SAVED] {out2}  ({grid2.size[0]}×{grid2.size[1]})")

    app.close()


if __name__ == "__main__":
    main()
