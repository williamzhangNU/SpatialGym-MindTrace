"""PoC: Two-dome grey backdrop for internscenes via SceneCfg AssetBaseCfg.

Verifies that injecting two DomeLights at /World/ through SceneCfg (not USD
pre-bake) produces a visible grey backdrop while preserving illumination.

Approach:
  1. Strip baked CameraReloc_* lights from internscenes 10038 USD (temp copy).
  2. Monkey-patch CameraRelocSceneCfg to add three global lights at /World/:
     - Illumination DomeLight (white, vIPR=False)
     - Grey backdrop DomeLight (grey=0.2, vIPR=True)
     - DistantLight (N× compensated intensity)
  3. env.reset() → render 6-pose grid.
  4. Sample top-center backdrop pixels → PASS if grey (not black, not white).

Exploration script — NOT part of any PR. Lives under tests_jingwen/ (gitignored).

Usage:
    /home/user/isaacsim/python.sh diag_scenecfg_grey_backdrop.py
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
                    default=Path("/home/user/jingwen/SpatialGym/logs/grids_scenecfg_grey"))
parser.add_argument("--thumb", type=int, default=320)
parser.add_argument("--gutter", type=int, default=10)
parser.add_argument("--camera-res", type=int, default=512)
parser.add_argument("--grey", type=float, default=0.2)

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

# camera_relocalization_env uses a simpler select_and_flatten_assets API than
# main's version. Patch it in so the env can init without modifying shared code.
from collections.abc import Callable  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

def _select_and_flatten_assets(
    manifest_path: str | _Path,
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


_LIGHT_TYPES = {
    "DomeLight", "DistantLight", "SphereLight", "RectLight",
    "DiskLight", "CylinderLight", "GeometryLight",
}
_STALE = ["CameraReloc_DomeLight", "CameraReloc_DistantLight", "CameraReloc_PointLight"]


def strip_lights(src_usd: Path) -> Path:
    """Remove ALL CameraReloc_* lights from src_usd → temp copy.

    Copies the ENTIRE parent directory tree to temp (preserves payload
    references like Payload/Contents.usda), then modifies in-place.
    """
    from pxr import Usd, Sdf

    tmp_dir = Path(tempfile.mkdtemp(prefix="diag_scenecfg_grey_"))
    src_dir = src_usd.parent
    dst_dir = tmp_dir / src_dir.name
    shutil.copytree(str(src_dir), str(dst_dir))
    tmp_usd = dst_dir / src_usd.name
    print(f"[strip] copied {src_dir} → {dst_dir}")

    stage = Usd.Stage.Open(str(tmp_usd))
    dp = stage.GetDefaultPrim()
    base = dp.GetPath().pathString
    print(f"[strip] defaultPrim: {base}")

    removed = 0
    for name in _STALE:
        p = Sdf.Path(f"{base}/{name}")
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)
            print(f"[strip] removed {p}")
            removed += 1
    print(f"[strip] removed {removed} light(s)")

    stage.GetRootLayer().Save()
    print(f"[strip] saved → {tmp_usd}")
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
    tmp_dir = Path(tempfile.mkdtemp(prefix="diag_scenecfg_grey_manifest_"))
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
        for op in ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:orient"]:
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
    raw = json.loads(Path(args.manifest).read_text())
    by_id = {s["id"]: s for s in raw["scenes"]}
    orig_dir = Path(args.manifest).resolve().parent

    src = Path(by_id[args.scene_id]["usd"])
    if not src.is_absolute():
        src = (orig_dir / src).resolve()
    print(f"[main] source USD: {src}")

    # 1. Strip all CameraReloc_* lights from the scene USD
    stripped = strip_lights(src)

    # Verify stripped USD has zero CameraReloc lights
    from pxr import Usd
    pre_stage = Usd.Stage.Open(str(stripped))
    print(f"\n[main] === STRIPPED USD ===")
    pre_dump = dump_all_lights(pre_stage)
    for ln in pre_dump:
        print(ln)

    # 2. Build manifest pointing at stripped USD
    subset = build_subset_manifest(args.manifest, args.scene_id, stripped)
    scenes = json.loads(Path(subset).read_text())["scenes"]
    pairs = sample_pairs(scenes[0]["difficulty_scores"],
                         args.difficulty, args.n_tasks, args.seed)

    # 3. Build env config with SceneCfg global lights at /World/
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

    n = cfg.num_variations * cfg.num_repeats

    # === Hybrid: SceneCfg spawns white dome + distant, then pxr API adds
    # grey dome and fixes vIPR BEFORE sim.reset() via _setup_scene patch ===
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

    # Monkey-patch _setup_scene to use pxr UsdLux API for vIPR fix + grey dome
    from spatial_gym.environmental.camera_relocalization.camera_relocalization_env import CameraRelocEnv
    _orig_setup = CameraRelocEnv._setup_scene

    grey_val = args.grey

    def _patched_setup_scene(self_env):
        _orig_setup(self_env)
        from pxr import UsdLux, Sdf, Gf
        stage = self_env.sim.stage
        for i in range(self_env.num_envs):
            base = f"/World/envs/env_{i}"

            # Set vIPR=False on white dome (using proper schema attribute)
            white_prim = stage.GetPrimAtPath(f"{base}/CameraReloc_DomeLight")
            if white_prim.IsValid():
                attr = white_prim.GetAttribute("visibleInPrimaryRay")
                if not attr.IsValid():
                    attr = white_prim.CreateAttribute(
                        "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool)
                attr.Set(False)
                print(f"[patch] {base}/CameraReloc_DomeLight vIPR=False")

            # Create grey backdrop dome via UsdLux INSIDE scene/ sub-prim
            # (matching exact path of USD pre-bake which works)
            grey_path = f"{base}/scene/CameraReloc_GreyBackdropDome"
            grey_dome = UsdLux.DomeLight.Define(stage, grey_path)
            grey_dome.CreateIntensityAttr(2.0)
            grey_dome.CreateExposureAttr(10.0)
            grey_dome.CreateColorAttr(Gf.Vec3f(grey_val, grey_val, grey_val))
            grey_dome.GetPrim().CreateAttribute(
                "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
            print(f"[patch] created {grey_path} via UsdLux (vIPR=True)")

    CameraRelocEnv._setup_scene = _patched_setup_scene

    print(f"\n[main] creating env (num_envs={n})")
    print(f"[main] Hybrid: SceneCfg white dome + pxr API grey dome (grey={args.grey})")
    print(f"  dome_light:    white 2.0/10.0 → vIPR=False (via pxr patch)")
    print(f"  grey_backdrop: grey={args.grey} 2.0/10.0 vIPR=True (via UsdLux.Define)")
    print(f"  distant_light: 2.5/11.0 angle=0.53 (native, N× via clone)")

    env = gym.make("SpatialGym-CameraReloc-v0", cfg=cfg).unwrapped
    env.reset()

    # 4. Dump the live stage lights
    print(f"\n[main] === LIVE SIM STAGE ===")
    live_dump = dump_all_lights(env.sim.stage)
    for ln in live_dump:
        print(ln)

    # 5. Render
    write_poses(env, pairs, "goal")
    rgb = render_pass(env)
    imgs = [rgb[i] for i in range(args.n_tasks)]
    env.close()

    # 6. Verify backdrop pixels
    print(f"\n[main] === BACKDROP PIXEL TEST ===")
    for i, img in enumerate(imgs):
        h, w = img.shape[:2]
        px = tuple(int(v) for v in img[5, w // 2])
        s = sum(px)
        status = "GREY" if 30 < s < 600 else ("BLACK" if s < 6 else "WHITE/BRIGHT")
        print(f"  thumb {i}: px={px} sum={s} → {status}")

    all_sums = [sum(int(v) for v in img[5, img.shape[1] // 2]) for img in imgs]
    if all(30 < s < 600 for s in all_sums):
        verdict = "PASS"
    elif all(s < 6 for s in all_sums):
        verdict = "FAIL_BLACK"
    elif all(s > 720 for s in all_sums):
        verdict = "FAIL_WHITE"
    else:
        verdict = "PARTIAL"
    print(f"\n[main] VERDICT: {verdict}")

    # 7. Save
    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid = compose_grid(
        imgs, thumb=args.thumb, gutter=args.gutter,
        title=(f"internscenes {args.scene_id} — hybrid pxr+SceneCfg "
               f"(grey={args.grey}, UsdLux vIPR) [{verdict}]"),
    )
    out_png = args.out_dir / f"grid_{args.scene_id}_hybrid_pxr_scene_grey{args.grey}.png"
    grid.save(out_png)
    print(f"\n[SAVED] {out_png}  ({grid.size[0]}×{grid.size[1]})")

    out_txt = args.out_dir / f"lights_dump_{args.scene_id}_hybrid_pxr_scene_grey{args.grey}.txt"
    out_txt.write_text(
        "=== STRIPPED USD ===\n"
        + "\n".join(pre_dump)
        + "\n\n=== LIVE SIM STAGE ===\n"
        + "\n".join(live_dump)
        + f"\n\n=== VERDICT: {verdict} ===\n"
    )
    print(f"[SAVED] {out_txt}")

    app.close()


if __name__ == "__main__":
    main()
