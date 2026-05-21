"""Render the 4 exported mental-rotation base ``.usdz`` files for verification.

Loads each self-contained package as-is (no rescaling — they are already at
their final radius-~1 m size) and renders a 3/4 view, then stitches a 2×2
montage. Confirms geometry, scale and whether bundled materials survived.

Run via Isaac Sim python::

    /home/user/isaacsim/python.sh render_bases.py --headless
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Render exported base usdz files.")
parser.add_argument("--bases-dir", type=str, default="/home/user/jingwen/Data/mental_rotation_bases")
parser.add_argument("--res", type=int, default=800)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402

GRID_ENV_URL = "/Isaac/Environments/Grid/default_environment.usd"


def _bbox(stage, prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lo = np.array([rng.GetMin()[i] for i in range(3)])
    hi = np.array([rng.GetMax()[i] for i in range(3)])
    return lo, hi, (lo + hi) * 0.5


def main() -> int:
    bases = sorted(Path(args.bases_dir).glob("base_*.usd"))
    print(f"[render_bases] {len(bases)} base usd files", flush=True)

    sim_cfg = sim_utils.SimulationCfg(dt=1 / 60, device=args.device)
    sim_cfg.render = sim_utils.RenderCfg(rendering_mode="quality")
    sim = SimulationContext(sim_cfg)
    stage = sim.stage

    add_reference_to_stage(get_assets_root_path() + GRID_ENV_URL, "/World/Background")
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Dome"))
    dome.CreateIntensityAttr(1.5)
    dome.CreateExposureAttr(9.0)
    dist = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/Distant"))
    dist.CreateIntensityAttr(2.0)
    dist.CreateExposureAttr(10.0)
    UsdGeom.Xformable(dist.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(25, 0, 160))

    camera = Camera(CameraCfg(
        prim_path="/World/Cam", update_period=0.0, height=args.res, width=args.res,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955,
                                         clipping_range=(0.05, 1e6)),
    ))
    sim.reset()

    tiles: list[tuple[Image.Image, str]] = []
    for i, usdz in enumerate(bases):
        prim_path = f"/World/Base_{i}"
        add_reference_to_stage(f"file://{usdz}", prim_path)
        for _ in range(10):
            simulation_app.update()
        lo, hi, center = _bbox(stage, stage.GetPrimAtPath(prim_path))
        extent = float(np.max(hi - lo))
        d = (3.5 + extent * 0.5) * 0.5
        eye = center + np.array([d, d, d * 0.8])
        camera.set_world_poses_from_view(
            eyes=torch.tensor([eye], dtype=torch.float32, device=sim.device),
            targets=torch.tensor([center], dtype=torch.float32, device=sim.device),
        )
        sim.step()
        for _ in range(12):
            sim.render()
        camera.update(sim.get_physics_dt())
        rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
        label = f"{usdz.stem}  ({hi[0]-lo[0]:.1f}x{hi[1]-lo[1]:.1f}x{hi[2]-lo[2]:.1f}m)"
        tiles.append((Image.fromarray(rgb), label))
        stage.RemovePrim(prim_path)
        print(f"[render_bases] {i + 1}/{len(bases)} {label}", flush=True)

    # 2x2 montage
    T, LB = args.res, 46
    canvas = Image.new("RGB", (2 * T, 2 * (T + LB)), (245, 245, 247))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for i, (im, lab) in enumerate(tiles):
        x, y = (i % 2) * T, (i // 2) * (T + LB)
        canvas.paste(im, (x, y))
        draw.rectangle([x, y + T, x + T, y + T + LB], fill=(28, 28, 30))
        tb = draw.textbbox((0, 0), lab, font=font)
        draw.text((x + (T - (tb[2] - tb[0])) // 2, y + T + 11), lab, fill=(255, 255, 255), font=font)
    out = Path(args.bases_dir) / "_preview_bases.png"
    canvas.save(out)
    print(f"[render_bases] montage -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
