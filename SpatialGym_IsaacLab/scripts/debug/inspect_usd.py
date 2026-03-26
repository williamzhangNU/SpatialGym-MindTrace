"""Inspect a USD asset: up-axis, 3D bounding box, size, and voxel structure.

Checks general USD properties. If --check-voxel is passed, also verifies that
the USD is a valid voxelized asset: has /Root xform with identity transform,
contains a PointInstancer, bbox is centered at origin and within [-0.5, 0.5].

Run:
    python scripts/debug/inspect_usd.py --usd-path /path/to/asset.usd [--headless]
    python scripts/debug/inspect_usd.py --usd-path /path/to/voxel.usd --check-voxel [--headless]
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Inspect a USD asset.")
parser.add_argument("--usd-path", type=str, required=True, help="Path to the USD file.")
parser.add_argument("--check-voxel", action="store_true", help="Verify voxel USD structure and constraints.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)

# --- imports after AppLauncher init ---
import omni.usd
from pxr import Gf, Usd, UsdGeom

from isaaclab.sim import SimulationContext

# Open stage and compute bbox
asset_stage = Usd.Stage.Open(args.usd_path)
up_axis = UsdGeom.GetStageUpAxis(asset_stage)

bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
bbox_range = bbox_cache.ComputeWorldBound(asset_stage.GetPseudoRoot()).ComputeAlignedRange()
bb_min = bbox_range.GetMin()
bb_max = bbox_range.GetMax()
size = bbox_range.GetSize()

print(f"\nUSD:    {args.usd_path}")
print(f"Up:     {up_axis}")
print(f"Min:    ({bb_min[0]:.4f}, {bb_min[1]:.4f}, {bb_min[2]:.4f})")
print(f"Max:    ({bb_max[0]:.4f}, {bb_max[1]:.4f}, {bb_max[2]:.4f})")
print(f"Size:   ({size[0]:.4f}, {size[1]:.4f}, {size[2]:.4f})")

# --- Voxel USD verification ---
if args.check_voxel:
    print("\n--- Voxel checks ---")
    errors: list[str] = []

    # Check /Root xform exists and is default prim
    root_prim = asset_stage.GetPrimAtPath("/Root")
    if not root_prim.IsValid():
        errors.append("/Root prim not found")
    else:
        default_prim = asset_stage.GetDefaultPrim()
        if default_prim.GetPath() != root_prim.GetPath():
            errors.append(f"defaultPrim is {default_prim.GetPath()}, expected /Root")

        # Root must have identity transform — all offsets baked into voxel coords
        root_xform = UsdGeom.Xformable(root_prim)
        local_xform = root_xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        identity = Gf.Matrix4d(1.0)
        if not Gf.IsClose(local_xform, identity, 1e-6):
            errors.append(f"/Root has non-identity transform: {local_xform}")
        else:
            print("[OK] /Root has identity transform")

    # Check PointInstancer exists
    instancer_prim = asset_stage.GetPrimAtPath("/Root/VoxelInstancer")
    if not instancer_prim.IsValid() or not instancer_prim.IsA(UsdGeom.PointInstancer):
        errors.append("/Root/VoxelInstancer PointInstancer not found")
    else:
        instancer = UsdGeom.PointInstancer(instancer_prim)
        positions = instancer.GetPositionsAttr().Get()
        n = len(positions) if positions else 0
        print(f"[OK] PointInstancer found: {n} instances")

        # Check bbox centered at origin and within [-0.5, 0.5]
        if positions:
            import numpy as np
            pts = np.array(positions)
            center = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
            center_err = np.abs(center).max()
            if center_err > 0.05:
                errors.append(f"Bbox center offset from origin: {center} (max err={center_err:.4f})")
            else:
                print(f"[OK] Bbox center near origin: ({center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f})")

            pts_max = np.abs(pts).max()
            if pts_max > 0.55:  # small tolerance beyond 0.5
                errors.append(f"Points exceed [-0.5, 0.5] range: max abs = {pts_max:.4f}")
            else:
                print(f"[OK] All points within [-0.5, 0.5] (max abs = {pts_max:.4f})")

    # Check customData metadata
    if root_prim.IsValid():
        num_voxels = root_prim.GetCustomDataByKey("num_voxels")
        cube_size = root_prim.GetCustomDataByKey("cube_size")
        if num_voxels:
            print(f"[OK] num_voxels = {num_voxels}")
        else:
            errors.append("Missing customData: num_voxels")
        if cube_size:
            print(f"[OK] cube_size = {cube_size}")
        else:
            errors.append("Missing customData: cube_size")

    print(f"[INFO] Up axis: {up_axis}")

    # Summary
    if errors:
        print(f"\nFAILED — {len(errors)} error(s):")
        for e in errors:
            print(f"  - {e}")
        if args.headless:
            app_launcher.app.close()
            sys.exit(1)
    else:
        print("\nAll voxel checks PASSED.")

# If GUI mode, spawn the asset and keep the viewer open
if not args.headless:
    sim = SimulationContext()
    sim.set_camera_view(eye=[2.0, 2.0, 2.0], target=[0.0, 0.0, 0.0])

    live_stage = omni.usd.get_context().get_stage()
    live_stage.GetRootLayer().subLayerPaths.append(args.usd_path)

    sim.reset()
    print("\nGUI open — close the window to exit.")
    while sim.app.is_running():
        sim.step()

app_launcher.app.close()
