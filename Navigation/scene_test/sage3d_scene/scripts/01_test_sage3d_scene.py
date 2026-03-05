"""
Test loading and exploring a SAGE-3D scene in Isaac Sim (GUI explore).

Opens one scene from a scene folder. Prefers: .usda (built scene with gauss + collision),
then .usdz (3DGS), then *_collision.usd. Keeps GUI open for exploration (default: not headless).
"""

import argparse
import os
from isaacsim import SimulationApp

parser = argparse.ArgumentParser(description="Test loading a SAGE-3D scene (GUI explore)")
parser.add_argument(
    "--scene_dir",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/SAGE-3D/0001_839920",
    help="SAGE-3D scene folder containing .usda, .usdz, or *_collision.usd.",
)
parser.add_argument(
    "--scene_path",
    type=str,
    default=None,
    help="Full path to scene file to open. If set, overrides scene_dir lookup.",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run in headless mode (no GUI).",
)
args = parser.parse_args()

simulation_app = SimulationApp({"headless": args.headless})

print("=" * 80)
print("SAGE-3D Scene Test (GUI explore)")
print("=" * 80)

from isaacsim.core.utils.stage import open_stage, get_current_stage
from pxr import UsdGeom


def _find_scene_file(scene_dir: str) -> str:
    """Prefer .usda (full scene), then .usdz, then *_collision.usd."""
    if not os.path.isdir(scene_dir):
        return ""
    for suffix in (".usda", ".usdz"):
        for name in sorted(os.listdir(scene_dir)):
            if name.endswith(suffix):
                path = os.path.join(scene_dir, name)
                if os.path.isfile(path):
                    return path
    for name in sorted(os.listdir(scene_dir)):
        if name.endswith("_collision.usd"):
            path = os.path.join(scene_dir, name)
            if os.path.isfile(path):
                return path
    return ""


scene_dir = os.path.abspath(args.scene_dir)
if args.scene_path:
    scene_path = os.path.abspath(args.scene_path)
else:
    scene_path = _find_scene_file(scene_dir)

print(f"\nScene dir: {scene_dir}")
print(f"Scene path: {scene_path}")

if not scene_path or not os.path.isfile(scene_path):
    print("ERROR: No scene file found.")
    if not args.scene_path:
        print("  Looked for .usda, .usdz, or *_collision.usd in scene_dir.")
        print("  Tip: run build_sage3d_usda.py first to create .usda, or set --scene_path.")
    simulation_app.close()
    raise SystemExit(1)

print("\n" + "-" * 80)
print("Loading SAGE-3D scene...")
print("-" * 80)

try:
    if not open_stage(scene_path):
        print(f"ERROR: Could not load scene: {scene_path}")
        simulation_app.close()
        raise SystemExit(1)
except Exception as e:
    print(f"ERROR: Exception while loading scene: {e}")
    import traceback
    traceback.print_exc()
    simulation_app.close()
    raise SystemExit(1)

print("Scene loaded successfully.")

stage = get_current_stage()
prim_count = 0
mesh_count = 0
xform_count = 0
for prim in stage.Traverse():
    prim_count += 1
    if prim.IsA(UsdGeom.Mesh):
        mesh_count += 1
    elif prim.IsA(UsdGeom.Xform):
        xform_count += 1

print("\n" + "=" * 80)
print("Scene Information")
print("=" * 80)
print(f"Total prims: {prim_count}")
print(f"  Meshes: {mesh_count}")
print(f"  Xforms: {xform_count}")
print(f"File size: {os.path.getsize(scene_path) / (1024 * 1024):.2f} MB")
print("=" * 80)
print("SAGE-3D scene loaded. GUI will stay open for exploration.")
print("=" * 80)

if not args.headless:
    print("\nGUI window is open. Press Ctrl+C in terminal to exit.")
    try:
        while simulation_app.is_running():
            simulation_app.update()
    except KeyboardInterrupt:
        print("\nExiting...")
else:
    print("\nRunning in headless mode, closing...")

simulation_app.close()
