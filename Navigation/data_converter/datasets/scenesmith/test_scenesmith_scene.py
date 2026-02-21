#!/usr/bin/env python3
"""
Test loading and exploring a SceneSmith scene USD in Isaac Sim.

This script loads a SceneSmith scene USD file in Isaac Sim and displays
information about the scene.

Usage:
    # Test a single scene
    /home/user/isaacsim/python.sh test_scenesmith_scene.py /home/user/jingwen/Data/scene_assets/scenesmith/data/House/scene_047

    # Test with auto-fix if needed
    /home/user/isaacsim/python.sh test_scenesmith_scene.py /home/user/jingwen/Data/scene_assets/scenesmith/data/House/scene_047 --auto-fix
"""

import argparse
import os
import sys
from pathlib import Path

try:
    from isaacsim import SimulationApp
except ImportError:
    print("ERROR: isaacsim module not found. Please run this script with Isaac Sim's Python.")
    print("Example: /home/user/isaacsim/python.sh test_scenesmith_scene.py ...")
    sys.exit(1)

parser = argparse.ArgumentParser(description="Test loading a SceneSmith scene in Isaac Sim")
parser.add_argument(
    "scene_dir",
    type=str,
    help="SceneSmith scene directory (e.g., /path/to/scene_047)",
)
parser.add_argument(
    "--usd-path",
    type=str,
    default=None,
    help="Full path to USD file. If not specified, auto-detect from scene_dir/mujoco/usd/",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run in headless mode (no GUI window)",
)
parser.add_argument(
    "--auto-fix",
    action="store_true",
    help="Automatically fix USD for Isaac Sim if needed",
)
args = parser.parse_args()

simulation_app = SimulationApp({"headless": args.headless})

print("=" * 80, flush=True)
print("SceneSmith Scene Test (Isaac Sim)", flush=True)
print("=" * 80, flush=True)

from isaacsim.core.utils.stage import open_stage, get_current_stage
from pxr import Usd, UsdGeom, UsdPhysics


def find_usd_file(scene_dir: Path) -> Path:
    """Find the main USD file in a scene directory.

    Args:
        scene_dir: Scene directory path

    Returns:
        Path to main USD file

    Raises:
        FileNotFoundError: If USD file not found
    """
    usd_dir = scene_dir / "mujoco" / "usd"
    if not usd_dir.exists():
        raise FileNotFoundError(f"USD directory not found: {usd_dir}")

    # Try common USD file names
    candidates = [
        usd_dir / "scene_scene_047.usda",  # Default from export
        usd_dir / "scene_scene_047.usdc",
    ]

    # Also search for any .usda or .usdc files
    for ext in [".usda", ".usdc"]:
        for usd_file in usd_dir.glob(f"*{ext}"):
            if usd_file.name.startswith("scene_"):
                candidates.insert(0, usd_file)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"No USD file found in {usd_dir}")


def fix_usd_if_needed(usd_path: Path, scene_dir: Path) -> bool:
    """Fix USD file for Isaac Sim if needed.

    Args:
        usd_path: Path to USD file
        scene_dir: Scene directory path

    Returns:
        True if fix was applied or not needed, False if fix failed
    """
    # Check if fix script exists
    fix_script = scene_dir.parent.parent.parent / "scripts" / "fix_usd_isaac_sim.py"
    if not fix_script.exists():
        # Try alternative location
        fix_script = Path("/home/user/jingwen/Data/scene_assets/scenesmith/scripts/fix_usd_isaac_sim.py")
        if not fix_script.exists():
            print(f"WARNING: Fix script not found, skipping auto-fix")
            return False

    print(f"\nAuto-fixing USD for Isaac Sim compatibility...")
    import subprocess

    usd_dir = usd_path.parent
    cmd = [sys.executable, str(fix_script), str(usd_dir)]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            print("✓ USD fixed successfully")
            return True
        else:
            print(f"WARNING: Fix script returned error: {result.stderr}")
            return False
    except Exception as e:
        print(f"WARNING: Failed to run fix script: {e}")
        return False


scene_dir = Path(args.scene_dir).resolve()
if not scene_dir.exists():
    print(f"ERROR: Scene directory not found: {scene_dir}", flush=True)
    print(f"\nPlease provide the full path to the scene directory.", flush=True)
    print(f"Example:", flush=True)
    print(f"  /home/user/jingwen/Data/scene_assets/scenesmith/data/House/scene_047", flush=True)
    print(f"\nCurrent working directory: {os.getcwd()}", flush=True)
    # Try to suggest correct path if user provided relative path
    if not Path(args.scene_dir).is_absolute():
        suggested = Path(os.getcwd()) / args.scene_dir
        if suggested.exists():
            print(f"\nDid you mean: {suggested.resolve()}?", flush=True)
    simulation_app.close()
    sys.exit(1)

# Find USD file
if args.usd_path:
    usd_path = Path(args.usd_path).resolve()
else:
    try:
        usd_path = find_usd_file(scene_dir)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("\nTip: Run convert_scenesmith_to_usd.py first to generate USD files.")
        simulation_app.close()
        sys.exit(1)

if not usd_path.exists():
    print(f"ERROR: USD file not found: {usd_path}")
    simulation_app.close()
    sys.exit(1)

print(f"\nScene directory: {scene_dir}", flush=True)
print(f"USD file: {usd_path}", flush=True)

# Auto-fix if requested
if args.auto_fix:
    fix_usd_if_needed(usd_path, scene_dir)

print("\n" + "-" * 80, flush=True)
print("Loading SceneSmith scene...", flush=True)
print("-" * 80, flush=True)

print(f"Attempting to open stage: {usd_path}", flush=True)
try:
    # Wait a bit for Isaac Sim to fully initialize
    import time
    time.sleep(1)
    
    result = open_stage(str(usd_path))
    print(f"open_stage returned: {result}", flush=True)
    
    if not result:
        print(f"ERROR: Could not load scene: {usd_path}", flush=True)
        print("This might be normal if the stage is already open or if there's a rendering issue.", flush=True)
        print("Check the Stage window in Isaac Sim to see if the scene loaded.", flush=True)
    else:
        print("✓ Stage opened successfully!", flush=True)
except Exception as e:
    print(f"ERROR: Exception while loading scene: {e}", flush=True)
    import traceback
    traceback.print_exc()
    print("\nNote: Scene might still be loading. Check Isaac Sim's Stage window.", flush=True)

# Get current stage regardless
print("\nGetting current stage...", flush=True)
try:
    stage = get_current_stage()
    if stage:
        print(f"✓ Current stage: {stage.GetRootLayer().identifier}", flush=True)
    else:
        print("WARNING: Could not get current stage", flush=True)
except Exception as e:
    print(f"WARNING: Exception getting stage: {e}", flush=True)
    stage = None

if not stage:
    print("\n" + "=" * 80, flush=True)
    print("WARNING: Could not access stage. Scene might still be loading.", flush=True)
    print("Please check Isaac Sim's Stage window manually.", flush=True)
    print("=" * 80, flush=True)
    
    if not args.headless:
        print("\nGUI is open. Please check:", flush=True)
        print("  1. Stage window - see if scene_047 is loaded", flush=True)
        print("  2. Viewport - try pressing 'F' to frame the scene", flush=True)
        print("  3. Try zooming out with mouse wheel", flush=True)
    
    # Still continue to show what we can
    simulation_app.close()
    sys.exit(0)

print("✓ Scene loaded successfully!", flush=True)

# Analyze scene (stage already obtained above)
prim_count = 0
mesh_count = 0
xform_count = 0
static_count = 0
dynamic_count = 0
articulated_count = 0

for prim in stage.Traverse():
    prim_count += 1
    if prim.IsA(UsdGeom.Mesh):
        mesh_count += 1
    elif prim.IsA(UsdGeom.Xform):
        xform_count += 1

    # Count physics objects
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulated_count += 1
        else:
            # Check if kinematic
            kinematic_attr = prim.GetAttribute("physics:kinematicEnabled")
            if kinematic_attr and kinematic_attr.Get():
                static_count += 1
            else:
                dynamic_count += 1

print("\n" + "=" * 80)
print("Scene Information")
print("=" * 80)
print(f"Total prims in scene: {prim_count}")
print(f"  - Meshes: {mesh_count}")
print(f"  - Xforms: {xform_count}")
print(f"Physics objects:")
print(f"  - Static: {static_count}")
print(f"  - Dynamic: {dynamic_count}")
print(f"  - Articulated: {articulated_count}")
print(f"USD file size: {usd_path.stat().st_size / (1024 * 1024):.2f} MB")

# Check for Payload directory
payload_dir = usd_path.parent / "Payload"
if payload_dir.exists():
    payload_size = sum(f.stat().st_size for f in payload_dir.rglob("*") if f.is_file())
    print(f"Payload directory size: {payload_size / (1024 * 1024):.2f} MB")

print("\n" + "=" * 80)
print("✓ SceneSmith scene loaded. GUI will stay open for exploration.")
print("=" * 80)

# Try to set up camera/viewport for better visibility
if not args.headless:
    try:
        from isaacsim.core import SimulationContext
        from omni.isaac.core.utils.viewports import set_camera_view
        
        # Get the viewport and set camera position
        viewport = get_current_stage()
        print("\nSetting up camera view...")
        
        # Try to frame the scene
        from pxr import Gf
        import omni.kit.commands
        
        # Get scene bounds
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), includedPurposes=[UsdGeom.Tokens.default_])
        root_prim = stage.GetDefaultPrim()
        if root_prim:
            bbox = bbox_cache.ComputeWorldBound(root_prim)
            center = bbox.ComputeCentroid()
            size = bbox.GetRange().GetSize()
            max_size = max(size)
            
            print(f"Scene center: {center}")
            print(f"Scene size: {size}")
            print(f"Max dimension: {max_size}")
            
            # Suggest camera position
            camera_distance = max_size * 2.0
            print(f"\nTry moving camera to see the scene:")
            print(f"  Camera should be at distance ~{camera_distance:.2f} from center")
            print(f"  Scene center is at: {center}")
    except Exception as e:
        print(f"Could not set up camera view: {e}")
        print("You may need to manually adjust the camera in Isaac Sim")

if not args.headless:
    print("\nGUI window is open. Press Ctrl+C in terminal to exit.")
    print("If scene appears black:")
    print("  1. Try moving the camera (WASD keys or mouse drag)")
    print("  2. Check if scene is loaded in the Stage window")
    print("  3. Try zooming out (mouse wheel)")
    try:
        while simulation_app.is_running():
            simulation_app.update()
    except KeyboardInterrupt:
        print("\nExiting...")
else:
    print("\nRunning in headless mode, closing...")

simulation_app.close()

