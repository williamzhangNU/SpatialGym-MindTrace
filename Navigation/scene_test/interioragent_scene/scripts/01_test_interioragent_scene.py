"""
Test loading and exploring an InteriorAgent scene (full mesh, USD-based).

This script:
- Opens a top-level InteriorAgent USD/USDA scene (e.g., kujiale_0003/kujiale_0003.usda)
- Prints basic scene statistics (prims / meshes)
- Keeps the Isaac Sim GUI window open so you can explore the scene manually.
"""

import argparse
import os
from isaacsim import SimulationApp


parser = argparse.ArgumentParser(description="Test loading an InteriorAgent scene (GUI explore)")
parser.add_argument(
    "--scene_name",
    type=str,
    default="kujiale_0021",
    help="InteriorAgent scene folder name (e.g., 'kujiale_0003').",
)
parser.add_argument(
    "--scene_root",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/interioragent-scenes",
    help="Root directory where InteriorAgent scenes are stored.",
)
parser.add_argument(
    "--scene_path",
    type=str,
    default=None,
    help="Full path to USD/USDA scene file (overrides scene_root/scene_name if provided).",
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
print("InteriorAgent Scene Test (GUI explore only)")
print("=" * 80)

from isaacsim.core.utils.stage import open_stage, get_current_stage
from pxr import UsdGeom

# Determine the scene file path
if args.scene_path:
    scene_path = args.scene_path
else:
    # Default top-level USDA for a scene: kujiale_xxxx/kujiale_xxxx.usda
    base_dir = args.scene_root
    scene_dir = os.path.join(base_dir, args.scene_name)
    # Try .usda first, then .usd as a fallback
    usda_path = os.path.join(scene_dir, f"{args.scene_name}.usda")
    usd_path = os.path.join(scene_dir, f"{args.scene_name}.usd")
    if os.path.exists(usda_path):
        scene_path = usda_path
    else:
        scene_path = usd_path

print(f"\nScene name: {args.scene_name}")
print(f"Scene path: {scene_path}")

# Check if file exists
if not os.path.exists(scene_path):
    print(f"ERROR: Scene file not found: {scene_path}")
    print("\nPlease ensure:")
    print("  1. The InteriorAgent dataset has been downloaded into:")
    print("       /home/user/jingwen/Data/scene_assets/interioragent-scenes")
    print("  2. The scene folder exists, e.g.:")
    print("       /home/user/jingwen/Data/scene_assets/interioragent-scenes/kujiale_0003")
    print("  3. The top-level file is named 'kujiale_xxxx.usda' or 'kujiale_xxxx.usd'")
    simulation_app.close()
    raise SystemExit(1)

# Load the environment
print("\n" + "-" * 80)
print("Loading InteriorAgent scene...")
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
print("✓ InteriorAgent scene loaded. GUI will stay open for exploration.")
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



