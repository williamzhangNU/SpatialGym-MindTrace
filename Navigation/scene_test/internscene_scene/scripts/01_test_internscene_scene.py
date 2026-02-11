"""
Test loading an InternScenes layout room and keep the GUI open for exploration.

This script is intentionally simpler than the HSSD/HM3D tests:
- It only opens the USD in Isaac Sim (no Replicator / syntheticdata pipeline)
- It does NOT try to render / save preview images (to avoid plugin crashes)
- The GUI window stays open until you close it / Ctrl+C, so you can explore.
"""

import argparse
import os
from isaacsim import SimulationApp


# Parse arguments
parser = argparse.ArgumentParser(description="Test loading an InternScenes room (layout-based, GUI explore)")
parser.add_argument(
    "--scan_id",
    type=str,
    default="02b33df9-be2b-2d54-9062-1253be3ce186",
    help="InternScenes 3RScan ID under Layout_info/3rscan (default: 02b33df9-be2b-2d54-9062-1253be3ce186)",
)
parser.add_argument(
    "--component",
    type=str,
    default="floor",
    choices=["floor", "ceiling", "wall"],
    help="Which converted USD component to load (floor/ceiling/wall). Default: floor",
)
parser.add_argument(
    "--scene_path",
    type=str,
    default=None,
    help="Full path to USD scene file (overrides scan_id/component if provided)",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run in headless mode (no GUI window)",
)
args = parser.parse_args()

# Create simulation app (GUI mode by default unless headless is specified)
simulation_app = SimulationApp({"headless": args.headless})

print("=" * 80)
print("InternScenes Layout Room Test (GUI explore only)")
print("=" * 80)

from isaacsim.core.utils.stage import open_stage, get_current_stage
from pxr import UsdGeom

# Determine the scene file path
if args.scene_path:
    scene_path = args.scene_path
else:
    base_dir = "/home/user/jingwen/Data/scene_assets/intern-scenes/converted"
    scene_dir = os.path.join(base_dir, args.scan_id)
    scene_path = os.path.join(scene_dir, f"{args.component}.usd")

print(f"\nScan ID   : {args.scan_id}")
print(f"Component : {args.component}")
print(f"Scene path: {scene_path}")

# Check if file exists
if not os.path.exists(scene_path):
    print(f"ERROR: Scene file not found: {scene_path}")
    print("\nPlease ensure:")
    print("  1. Layout_info.tar.gz has been extracted for the given scan_id")
    print("  2. The GLB files under StructureMesh/ have been converted using convert_internscenes_layout.sh")
    print("  3. The USD file is in: intern-scenes/converted/<scan_id>/<component>.usd")
    print("  4. Or provide the full path using --scene_path")
    simulation_app.close()
    raise SystemExit(1)

# Load the environment
print("\n" + "-" * 80)
print("Loading InternScenes room...")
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

# Basic scene info (similar style to other scripts, but no rendering)
stage = get_current_stage()
prim_count = 0
mesh_count = 0
for prim in stage.Traverse():
    prim_count += 1
    if prim.IsA(UsdGeom.Mesh):
        mesh_count += 1

print("\n" + "=" * 80)
print("Scene Information")
print("=" * 80)
print(f"Total prims in scene: {prim_count}")
print(f"  - Meshes: {mesh_count}")
print(f"Scene file size: {os.path.getsize(scene_path) / (1024*1024):.2f} MB")
print("\n" + "=" * 80)
print("✓ InternScenes room loaded. GUI will stay open for exploration.")
print("=" * 80)

# Keep GUI open for exploration (no Replicator / syntheticdata involved)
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




