"""Diagnostic: render internscenes 10038 with scenesmith's lighting, same
full stage verification as diag_scenesmith_native.py.

Flow:
  1. Patch the real internscenes 10038 USD — strip CameraReloc_* lights, add
     scenesmith's DomeLight (peach 1.3/9.5) + SphereLight (100000 @(4,1,6))
     under defaultPrim — export to a temp USD.
  2. Dump the temp USD's lights so we can see the patch took.
  3. Build subset manifest pointing at the temp USD.
  4. Spin up CameraRelocEnv (num_variations=1, num_repeats=6 by default).
  5. After env.reset(), walk the live sim stage and dump EVERY light.
  6. Render a 6-pose grid, save grid + stage dump.

Exploration script — NOT part of any PR. Lives under tests_jingwen/ (gitignored).

Usage:
    /home/user/isaacsim/python.sh diag_internscenes_with_scenesmith_lights.py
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
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_scenesmith_diag"))
parser.add_argument("--thumb", type=int, default=320)
parser.add_argument("--gutter", type=int, default=10)
parser.add_argument("--camera-res", type=int, default=512)

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.headless = True

app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

# Namespace workaround (see render_scenesmith_lights_cross.py)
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
_STALE = ["CameraReloc_DomeLight", "CameraReloc_DistantLight", "CameraReloc_PointLight"]


def patch_usd_with_scenesmith_lights(src_usd: Path) -> Path:
    """Strip CameraReloc_* lights from src_usd, add scenesmith's lights under
    defaultPrim, export to temp. Values match bake_scene_lighting.py
    _bake_scenesmith exactly."""
    from pxr import Usd, UsdLux, UsdGeom, Sdf, Gf

    stage = Usd.Stage.Open(str(src_usd))
    if not stage:
        raise RuntimeError(f"could not open {src_usd}")
    dp = stage.GetDefaultPrim()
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

    tmp_dir = Path(tempfile.mkdtemp(prefix="diag_internscenes_smithlights_"))
    tmp_usd = tmp_dir / src_usd.name
    stage.GetRootLayer().Export(str(tmp_usd))
    print(f"[patch] exported → {tmp_usd}")
    return tmp_usd


def build_subset_manifest(orig_manifest: str, scene_id: str, override_usd: Path) -> str:
    raw = json.loads(Path(orig_manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    entry = dict(by_id[scene_id])
    orig_dir = Path(orig_manifest).resolve().parent
    for key in ("usd", "walkable_cells", "difficulty_scores"):
        if key in entry and not Path(entry[key]).is_absolute():
            entry[key] = str((orig_dir / entry[key]).resolve())
    entry["usd"] = str(override_usd)
    tmp_dir = Path(tempfile.mkdtemp(prefix="diag_internscenes_manifest_"))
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
    lines: list[str] = []
    count = 0
    for prim in stage.Traverse():
        tn = prim.GetTypeName()
        if tn not in _LIGHT_TYPES:
            continue
        count += 1
        path = prim.GetPath().pathString
        lines.append(f"[{count}] {tn}  @  {path}")

        def _read(attr_name: str):
            a = prim.GetAttribute(attr_name)
            if a and a.IsValid() and a.HasAuthoredValue():
                return a.Get()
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
        lines.append(f"      active={prim.IsActive()}")
        lines.append("")

    lines.insert(0, f"TOTAL LIGHTS ON STAGE: {count}")
    lines.insert(1, "")
    return lines


def render_pass(env):
    env._write_camera_poses()
    env.scene.write_data_to_sim()
    env.sim.step(render=True)
    env.scene.update(env.physics_dt)
    env._render_warmup()
    return env.scene["camera"].data.output["rgb"][..., :3].cpu().numpy()


def compose_grid(imgs, thumb, gutter, title):
    cols = len(imgs)
    title_h = 28
    w = cols * thumb + (cols + 1) * gutter
    h = thumb + 2 * gutter + title_h
    bg = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(bg)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    draw.text((gutter, 6), title, fill=(0, 0, 0), font=font)
    for c, img in enumerate(imgs):
        x = gutter + c * (thumb + gutter)
        y = title_h + gutter
        im = Image.fromarray(img.astype(np.uint8)).resize((thumb, thumb), Image.LANCZOS)
        bg.paste(im, (x, y))
    return bg


def main() -> None:
    # Resolve real internscenes USD
    raw = json.loads(Path(args.manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    orig_dir = Path(args.manifest).resolve().parent
    src = Path(by_id[args.scene_id]["usd"])
    if not src.is_absolute():
        src = (orig_dir / src).resolve()
    print(f"[diag] source internscenes USD: {src}")

    patched = patch_usd_with_scenesmith_lights(src)

    # Dump patched USD
    from pxr import Usd
    pre_stage = Usd.Stage.Open(str(patched))
    print(f"\n[diag] === PATCHED USD FILE ===")
    pre_dump = dump_all_lights(pre_stage)
    for ln in pre_dump:
        print(ln)

    subset = build_subset_manifest(args.manifest, args.scene_id, patched)
    scenes = json.loads(Path(subset).read_text())["scenes"]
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

    print(f"\n[diag] creating env (num_envs={cfg.num_variations * cfg.num_repeats})")
    env = gym.make("SpatialGym-CameraReloc-v0", cfg=cfg).unwrapped
    env.reset()

    print(f"\n[diag] === LIVE SIM STAGE ===")
    live_dump = dump_all_lights(env.sim.stage)
    for ln in live_dump:
        print(ln)

    write_poses(env, pairs, "goal")
    rgb = render_pass(env)
    imgs = [rgb[i] for i in range(args.n_tasks)]
    env.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid = compose_grid(
        imgs, thumb=args.thumb, gutter=args.gutter,
        title=(f"internscenes {args.scene_id} w/ scenesmith lights "
               f"(peach dome 1.3/9.5 + sphere point) — num_envs={args.n_tasks}"),
    )
    out_png = args.out_dir / f"grid_internscenes_{args.scene_id}_scenesmith_lights_diag.png"
    grid.save(out_png)
    print(f"\n[SAVED] {out_png}  ({grid.size[0]}×{grid.size[1]})")

    out_txt = args.out_dir / f"lights_dump_internscenes_{args.scene_id}_scenesmith.txt"
    out_txt.write_text(
        "=== PATCHED USD FILE ===\n"
        + "\n".join(pre_dump)
        + "\n\n=== LIVE SIM STAGE ===\n"
        + "\n".join(live_dump)
    )
    print(f"[SAVED] {out_txt}")

    app.close()


if __name__ == "__main__":
    main()
