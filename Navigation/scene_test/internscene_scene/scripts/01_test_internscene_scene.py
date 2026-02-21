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

# Enhance lighting - increase intensity of existing lights
print("\n" + "-" * 80)
print("Enhancing lighting...")
print("-" * 80)

try:
    from pxr import UsdLux
    
    stage = get_current_stage()
    lights_enhanced = 0
    
    # Find and enhance all lights
    for prim in stage.Traverse():
        if "Light" in prim.GetTypeName():
            lights_enhanced += 1
            light_type = prim.GetTypeName()
            path = str(prim.GetPath())
            
            # Increase intensity
            intensity_attr = prim.GetAttribute("inputs:intensity")
            if intensity_attr:
                current_intensity = intensity_attr.Get()
                if current_intensity is None:
                    current_intensity = 1.0
                
                # Increase intensity (multiply by 3-5x for better visibility)
                new_intensity = current_intensity * 4.0
                intensity_attr.Set(new_intensity)
                print(f"  {light_type} at {path}:")
                print(f"    Intensity: {current_intensity} -> {new_intensity}")
            
            # For DomeLight, also increase exposure if available
            if light_type == "DomeLight":
                exposure_attr = prim.GetAttribute("inputs:exposure")
                if exposure_attr:
                    current_exposure = exposure_attr.Get()
                    if current_exposure is None:
                        current_exposure = 0.0
                    # Increase exposure by 2 stops (add 2.0)
                    new_exposure = current_exposure + 2.0
                    exposure_attr.Set(new_exposure)
                    print(f"    Exposure: {current_exposure} -> {new_exposure}")
    
    if lights_enhanced > 0:
        print(f"\n  ✓ Enhanced {lights_enhanced} lights")
    else:
        print("  ⚠ No lights found to enhance")
        
except Exception as e:
    print(f"  ⚠ Could not enhance lights: {e}")
    import traceback
    traceback.print_exc()

# Basic scene info
stage = get_current_stage()
prim_count = 0
mesh_count = 0
light_count = 0
xform_count = 0
lights_info = []

for prim in stage.Traverse():
    prim_count += 1
    if prim.IsA(UsdGeom.Mesh):
        mesh_count += 1
    elif "Light" in prim.GetTypeName():
        light_count += 1
        # Collect light information
        light_info = {
            "path": str(prim.GetPath()),
            "name": prim.GetName(),
            "type": prim.GetTypeName(),
            "attributes": {}
        }
        # Get all attributes
        for attr in prim.GetAttributes():
            attr_name = attr.GetName()
            try:
                value = attr.Get()
                if value is not None:
                    light_info["attributes"][attr_name] = value
            except:
                pass
        lights_info.append(light_info)
    elif prim.IsA(UsdGeom.Xform):
        xform_count += 1

print("\n" + "=" * 80)
print("Scene Information")
print("=" * 80)
print(f"Total prims in scene: {prim_count}")
print(f"  - Meshes: {mesh_count}")
print(f"  - Xforms: {xform_count}")
print(f"  - Lights: {light_count}")

# Print detailed light information
if lights_info:
    print("\n" + "-" * 80)
    print("Light Prims in Scene:")
    print("-" * 80)
    for i, light in enumerate(lights_info, 1):
        print(f"\nLight {i}:")
        print(f"  Path: {light['path']}")
        print(f"  Name: {light['name']}")
        print(f"  Type: {light['type']}")
        if light['attributes']:
            print(f"  Attributes:")
            for attr_name, attr_value in light['attributes'].items():
                print(f"    {attr_name}: {attr_value}")
        else:
            print(f"  Attributes: (none)")
else:
    print("\n⚠ No lights found in scene")

print(f"\nScene file size: {os.path.getsize(scene_path) / (1024*1024):.2f} MB")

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
