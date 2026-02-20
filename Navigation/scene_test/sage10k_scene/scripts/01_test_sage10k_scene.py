"""
Test loading and exploring a SAGE-10k composed scene USD.
"""

import argparse
import os
from isaacsim import SimulationApp

parser = argparse.ArgumentParser(description="Test loading a SAGE-10k scene (GUI explore)")
parser.add_argument(
    "--scene_dir",
    type=str,
    default="/home/user/jingwen/Data/scene_assets/SAGE-10k/scenes/20251213_020526_layout_84b703fb",
    help="SAGE-10k scene folder containing part USD files.",
)
parser.add_argument(
    "--scene_path",
    type=str,
    default=None,
    help="Full path to composed USD/USDA file. If missing, can auto-compose from --scene_dir.",
)
parser.add_argument(
    "--auto_compose",
    action="store_true",
    help="If composed scene file does not exist, compose it automatically from part USD files.",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run in headless mode (no GUI window).",
)
args = parser.parse_args()

simulation_app = SimulationApp({"headless": args.headless})

print("=" * 80)
print("SAGE-10k Scene Test (GUI explore only)")
print("=" * 80)

from isaacsim.core.utils.stage import open_stage, get_current_stage
from pxr import Usd, UsdGeom


def _find_part_usd_files(scene_dir: str, output_path: str):
    files = []
    output_abs = os.path.abspath(output_path)
    for name in sorted(os.listdir(scene_dir)):
        if not name.endswith(".usd"):
            continue
        path = os.path.abspath(os.path.join(scene_dir, name))
        if path == output_abs:
            continue
        files.append(path)
    return files


def _compose_scene(scene_dir: str, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    part_files = _find_part_usd_files(scene_dir, output_path)
    if not part_files:
        raise RuntimeError(f"No part USD files found in scene dir: {scene_dir}")

    composed = Usd.Stage.CreateNew(output_path)
    UsdGeom.SetStageUpAxis(composed, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(composed, "/World")
    composed.SetDefaultPrim(world.GetPrim())

    sublayers = [os.path.relpath(path, os.path.dirname(output_path)) for path in part_files]
    root_layer = composed.GetRootLayer()
    root_layer.subLayerPaths = sublayers
    root_layer.Save()
    print(f"Composed sublayers: {len(sublayers)}")
    print(f"Output USD: {output_path}")

scene_dir = os.path.abspath(args.scene_dir)
if args.scene_path:
    scene_path = os.path.abspath(args.scene_path)
else:
    scene_path = os.path.join(scene_dir, "scene_composed.usda")

if not os.path.exists(scene_path) and args.auto_compose:
    print("\nComposed scene not found. Composing in-process...")
    try:
        _compose_scene(scene_dir, scene_path)
    except Exception as e:
        print(f"ERROR: Failed to compose scene USD: {e}")
        print("ERROR: Failed to compose scene USD.")
        simulation_app.close()
        raise SystemExit(1)

print(f"\nScene dir: {scene_dir}")
print(f"Scene path: {scene_path}")

if not os.path.exists(scene_path):
    print(f"ERROR: Scene file not found: {scene_path}")
    print("Tip: run with --auto_compose or run 00_compose_sage10k_scene_usd.py first.")
    simulation_app.close()
    raise SystemExit(1)

print("\n" + "-" * 80)
print("Loading composed SAGE-10k scene...")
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

print("✓ Scene loaded successfully!")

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
print(f"Total prims in scene: {prim_count}")
print(f"  - Meshes: {mesh_count}")
print(f"  - Xforms: {xform_count}")
print(f"Scene file size: {os.path.getsize(scene_path) / (1024 * 1024):.2f} MB")
print("\n" + "=" * 80)
print("✓ SAGE-10k scene loaded. GUI will stay open for exploration.")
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


