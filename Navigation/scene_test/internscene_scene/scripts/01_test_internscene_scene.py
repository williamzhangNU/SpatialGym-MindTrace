"""
Test loading and exploring an InternScenes scene (full mesh, USD-based).

This script:
- Opens a converted InternScenes USD scene (e.g., 02b33df9-be2b-2d54-9062-1253be3ce186/02b33df9-be2b-2d54-9062-1253be3ce186.usd)
- Prints basic scene statistics (prims / meshes)
- Keeps the Isaac Sim GUI window open so you can explore the scene manually.
"""

import argparse
import os
from isaacsim import SimulationApp

parser = argparse.ArgumentParser(description="Test loading an InternScenes scene (GUI explore)")
parser.add_argument(
    "--scan_id",
    type=str,
    default="arkitscenes/Training/45663363",
    help="InternScenes scene ID (e.g., 'arkitscenes/Training/45663363' or 'scannet/scene0000_00').",
)
parser.add_argument(
    "--scene_root",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/intern-scenes/converted",
    help="Root directory where converted InternScenes scenes are stored.",
)
parser.add_argument(
    "--scene_path",
    type=str,
    default=None,
    help="Full path to USD scene file (overrides scene_root/scan_id if provided).",
)
parser.add_argument(
    "--bbox",
    action="store_true",
    help="Load bbox scene instead of full scene.",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run in headless mode (no GUI window).",
)
args = parser.parse_args()

# Create simulation app (GUI mode by default unless headless is specified)
simulation_app = SimulationApp({"headless": args.headless})

print("=" * 80)
print("InternScenes Scene Test (GUI explore only)")
print("=" * 80)

from isaacsim.core.utils.stage import open_stage, get_current_stage
from pxr import UsdGeom

# Determine the scene file path
if args.scene_path:
    scene_path = args.scene_path
else:
    # Default path: converted directory
    # Handle scan_id with slashes (e.g., "arkitscenes/Training/45663363")
    base_dir = args.scene_root
    # Replace slashes with underscores for directory name
    safe_scan_id = args.scan_id.replace("/", "_")
    scene_dir = os.path.join(base_dir, safe_scan_id)
    # Extract the last part of scan_id for filename (e.g., "45663363" from "arkitscenes/Training/45663363")
    filename_base = args.scan_id.split("/")[-1]
    # Choose between full scene and bbox scene
    if args.bbox:
        scene_path = os.path.join(scene_dir, f"{filename_base}_bbox.usd")
    else:
        scene_path = os.path.join(scene_dir, f"{filename_base}.usd")

print(f"\nScan ID: {args.scan_id}")
print(f"Scene path: {scene_path}")

# Check if file exists
if not os.path.exists(scene_path):
    print(f"ERROR: Scene file not found: {scene_path}")
    print("\nPlease ensure:")
    print("  1. The scene has been converted using convert_internscenes_scene.py")
    print("  2. The USD file is in: <converted>/<scan_id>/<scan_id>.usd")
    print("  3. Or provide the full path using --scene_path")
    simulation_app.close()
    raise SystemExit(1)

# Load the environment
print("\n" + "-" * 80)
print("Loading InternScenes scene...")
print("-" * 80)

try:
    scene_path = os.path.abspath(scene_path)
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

print("✓ Scene loaded successfully!")

# Basic scene info
stage = get_current_stage()
prim_count = 0
mesh_count = 0
light_count = 0
xform_count = 0
for prim in stage.Traverse():
    prim_count += 1
    if prim.IsA(UsdGeom.Mesh):
        mesh_count += 1
    elif "Light" in prim.GetTypeName():
        light_count += 1
    elif prim.IsA(UsdGeom.Xform):
        xform_count += 1

print("\n" + "=" * 80)
print("Scene Information")
print("=" * 80)
print(f"Total prims in scene: {prim_count}")
print(f"  - Meshes: {mesh_count}")
print(f"  - Xforms: {xform_count}")
print(f"  - Lights: {light_count}")
print(f"Scene file size: {os.path.getsize(scene_path) / (1024*1024):.2f} MB")

# Check if scene has objects (not just structure)
if mesh_count > 10:  # Structure meshes (floor, wall, ceiling) + objects
    print(f"\n✓ Scene appears to have objects (not just structure)")
else:
    print(f"\n⚠ Warning: Scene may only contain structure meshes (floor/wall/ceiling)")
    print(f"  This might indicate objects were not converted properly.")

print("\n" + "=" * 80)
print("✓ InternScenes scene loaded. GUI will stay open for exploration.")
print("=" * 80)

# Keep GUI open for exploration
if not args.headless:
    print("\nGUI window is open. You can now explore the scene!")
    print("Use the viewport controls to move around. Press Ctrl+C in the terminal to exit.")
    try:
        while simulation_app.is_running():
            simulation_app.update()
    except KeyboardInterrupt:
        print("\nExiting...")
else:
    print("\nRunning in headless mode, closing...")

simulation_app.close()
