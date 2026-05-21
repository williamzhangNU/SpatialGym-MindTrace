"""Size experiment — render the MR table base at radius 1.25 m and 1.50 m.

PR-safe / standalone: references the repo's existing table0008 base USD
*read-only* with an extra uniform scale, renders it in a Mental-Rotation-style
dark booth with a stand-in object raised to sit above the (bigger) table, and
writes a side-by-side montage. Nothing under assets/ or source/ is modified.

    <isaac-sim>/python.sh size_exp_render.py --headless
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Table-base size experiment.")
parser.add_argument("--res", type=int, default=900)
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
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402

REPO = Path("/home/user/jingwen/SpatialGym/SpatialGym_IsaacLab")
TABLE_USD = REPO / "assets/scenes/mental_rotation_studio/table_bases/base_kujiale0003_table0008.usd"
OUT = Path(__file__).resolve().parent / "size_exp"

BOOTH_HALF, BOOTH_H = 5.0, 7.0
WALL_MAT = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.05, 0.06), roughness=0.95)
FLOOR_MAT = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.13, 0.13, 0.14), roughness=0.9)
OBJ_MAT = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6), roughness=0.85)
OBJ_GAP = 0.25  # object floats this far above the tabletop

# (label, extra uniform scale on the radius-1 m base) — net radius in metres.
FACTORS = [("radius 1.25 m", 1.25), ("radius 1.50 m", 1.50)]


def _look_at_quat(eye, target):
    d = [target[i] - eye[i] for i in range(3)]
    inv = 1.0 / math.sqrt(sum(c * c for c in d))
    fx, fy, fz = d[0] * inv, d[1] * inv, d[2] * inv
    w, qx, qy, qz = 1.0 - fz, fy, -fx, 0.0
    n = 1.0 / math.sqrt(w * w + qx * qx + qy * qy + qz * qz)
    return (w * n, qx * n, qy * n, qz * n)


def _bbox(stage, prim):
    c = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    r = c.ComputeWorldBound(prim).ComputeAlignedRange()
    lo = np.array([r.GetMin()[i] for i in range(3)])
    hi = np.array([r.GetMax()[i] for i in range(3)])
    return lo, hi


def main() -> int:
    OUT.mkdir(exist_ok=True)
    sim_cfg = sim_utils.SimulationCfg(dt=1 / 60, device=args.device)
    sim_cfg.render = sim_utils.RenderCfg(rendering_mode="quality", antialiasing_mode="DLAA")
    sim = SimulationContext(sim_cfg)
    stage = sim.stage

    walls = {
        "Floor": ((10, 10, 0.02), (0, 0, 0), FLOOR_MAT),
        "Ceiling": ((10, 10, 0.02), (0, 0, BOOTH_H), WALL_MAT),
        "LeftWall": ((0.03, 10, BOOTH_H), (-BOOTH_HALF, 0, BOOTH_H / 2), WALL_MAT),
        "RightWall": ((0.03, 10, BOOTH_H), (BOOTH_HALF, 0, BOOTH_H / 2), WALL_MAT),
        "BackWall": ((10, 0.03, BOOTH_H), (0, -BOOTH_HALF, BOOTH_H / 2), WALL_MAT),
        "FrontWall": ((10, 0.03, BOOTH_H), (0, BOOTH_HALF, BOOTH_H / 2), WALL_MAT),
    }
    for name, (size, pos, mat) in walls.items():
        c = sim_utils.CuboidCfg(size=size, visual_material=mat)
        c.func(f"/World/Booth/{name}", c, translation=pos)
    dome = sim_utils.DomeLightCfg(intensity=600.0, color=(0.85, 0.90, 1.00))
    dome.func("/World/Lights/Dome", dome)
    aim = (0.0, 0.0, 1.6)  # nominal — both object heights are close to this
    key = sim_utils.DiskLightCfg(intensity=200000.0, color=(1.00, 0.92, 0.78), radius=0.70)
    key.func("/World/Lights/Key", key, translation=(0, 0, 4.5),
             orientation=_look_at_quat((0, 0, 4.5), aim))
    rim = sim_utils.DiskLightCfg(intensity=35000.0, color=(0.83, 0.91, 1.00), radius=0.22)
    rim.func("/World/Lights/Rim", rim, translation=(3.0, 2.5, 4.5),
             orientation=_look_at_quat((3.0, 2.5, 4.5), aim))

    camera = Camera(CameraCfg(
        prim_path="/World/Cam", update_period=0.0, height=args.res, width=args.res,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955,
                                         clipping_range=(0.05, 1e6)),
    ))
    sim.reset()

    tiles: list[tuple[Image.Image, str]] = []
    for label, factor in FACTORS:
        add_reference_to_stage(f"file://{TABLE_USD}", "/World/Table")
        xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Table"))
        xf.AddScaleOp().Set(Gf.Vec3d(factor, factor, factor))
        for _ in range(10):
            simulation_app.update()
        _, hi = _bbox(stage, stage.GetPrimAtPath("/World/Table"))
        top = float(hi[2])

        # stand-in object raised to float just above the (bigger) tabletop
        obj_h = 0.5
        obj_z = top + OBJ_GAP + obj_h / 2
        obj = sim_utils.CuboidCfg(size=(0.6, 0.4, obj_h), visual_material=OBJ_MAT)
        obj.func("/World/StandIn", obj, translation=(0, 0, obj_z))

        eye = (-4.0, 0.0, obj_z)
        camera.set_world_poses_from_view(
            eyes=torch.tensor([eye], dtype=torch.float32, device=sim.device),
            targets=torch.tensor([[0.0, 0.0, obj_z]], dtype=torch.float32, device=sim.device),
        )
        sim.step()
        for _ in range(16):
            sim.render()
        camera.update(sim.get_physics_dt())
        rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
        cap = f"{label}   table  diam {2 * factor:.2f} m  x  height {top:.2f} m"
        tiles.append((Image.fromarray(rgb), cap))
        print(f"[size_exp] {cap}  (object centre z={obj_z:.2f} m)", flush=True)
        stage.RemovePrim("/World/StandIn")
        stage.RemovePrim("/World/Table")

    T, LB = args.res, 48
    canvas = Image.new("RGB", (2 * T, T + LB), (245, 245, 247))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for i, (im, cap) in enumerate(tiles):
        x = i * T
        canvas.paste(im, (x, 0))
        draw.rectangle([x, T, x + T, T + LB], fill=(28, 28, 30))
        tb = draw.textbbox((0, 0), cap, font=font)
        draw.text((x + (T - (tb[2] - tb[0])) // 2, T + 12), cap, fill=(255, 255, 255), font=font)
    out = OUT / "_size_compare.png"
    canvas.save(out)
    print(f"[size_exp] montage -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
