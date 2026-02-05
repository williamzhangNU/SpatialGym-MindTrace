"""
Step 2: Test loading and previewing an environment
This script loads a specific environment and renders a preview
Isaac Sim will automatically download the environment if needed
"""

import argparse
import os
import sys
from isaacsim import SimulationApp

# Parse arguments
parser = argparse.ArgumentParser(description="Test loading an Isaac Sim environment")
parser.add_argument(
    "--env_url",
    type=str,
    default="/Isaac/Environments/Hospital/hospital.usd",
    help="Path to the environment USD file (relative to assets root)",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run in headless mode (no GUI window)",
)
parser.add_argument(
    "--save_image",
    type=str,
    default=None,
    help="Save preview image to this path",
)
args = parser.parse_args()

# Create simulation app (GUI mode by default unless headless is specified)
simulation_app = SimulationApp({"headless": args.headless})

print("=" * 80)
print("Step 2: Testing Environment Loading")
print("=" * 80)

import omni.replicator.core as rep
import omni.usd
import numpy as np
from PIL import Image
from isaacsim.core.utils.stage import open_stage, get_current_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import UsdGeom

# Get assets root path
assets_root_path = get_assets_root_path()
if assets_root_path is None:
    print("ERROR: Could not get assets root path!")
    simulation_app.close()
    exit(1)

env_path = assets_root_path + args.env_url
print(f"\nEnvironment: {args.env_url}")
print(f"Full path: {env_path}")

# Load the environment (Isaac Sim will download if needed)
print("\n" + "-" * 80)
print("Loading environment (this may download resources if needed)...")
print("-" * 80)

try:
    if not open_stage(env_path):
        print(f"ERROR: Could not load environment: {args.env_url}")
        print("This might mean:")
        print("  1. The environment path is incorrect")
        print("  2. Network connection is needed to download the environment")
        print("  3. The environment does not exist in the Nucleus server")
        simulation_app.close()
        exit(1)
except Exception as e:
    print(f"ERROR: Exception while loading environment: {e}")
    simulation_app.close()
    exit(1)

print("✓ Environment loaded successfully!")

# Disable capture on play
rep.orchestrator.set_capture_on_play(False)

# Create a camera to render the scene
print("\n" + "-" * 80)
print("Setting up camera and rendering...")
print("-" * 80)

stage = get_current_stage()

# Create a camera with a good overview position for indoor scenes
cam = rep.create.camera(
    position=(15, 15, 8),  # Higher and further back for better indoor scene overview
    look_at=(0, 0, 0),  # Look at origin
)

# Create render product
resolution = (512, 512)
rp = rep.create.render_product(cam, resolution, name="preview_camera")

# Initialize replicator
rep.orchestrator.preview()

# Get RGB annotator
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach(rp)

# Wait for the scene to load and stabilize
print("Waiting for scene to stabilize...")
for i in range(100):
    simulation_app.update()
    if i % 20 == 0:
        print(f"  Frame {i}/100...")

# Render the scene
print("Rendering preview...")
rep.orchestrator.step(rt_subframes=8)

# Get the image
rgb_data = rgb_annot.get_data()
if isinstance(rgb_data, np.ndarray):
    img_array = rgb_data
else:
    img_array = rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data)

# Convert to PIL Image
img = Image.fromarray(img_array)

# Save or display
if args.save_image:
    output_path = args.save_image
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    img.save(output_path)
    print(f"\n✓ Preview image saved to: {output_path}")
else:
    print("\nPreview rendered. (Use --save_image to save the image)")

# Print scene info
print("\n" + "=" * 80)
print("Scene Information")
print("=" * 80)

# Count prims in the scene
prim_count = 0
mesh_count = 0
light_count = 0
for prim in stage.Traverse():
    prim_count += 1
    if prim.IsA(UsdGeom.Mesh):
        mesh_count += 1
    elif "Light" in prim.GetTypeName():  # Check if prim is a light type
        light_count += 1

print(f"Total prims in scene: {prim_count}")
print(f"  - Meshes: {mesh_count}")
print(f"  - Lights: {light_count}")
print(f"Image resolution: {resolution}")
print(f"Image shape: {img_array.shape}")

# Cleanup - follow proper order: wait first, then detach annotator, then destroy render product
print("\nCleaning up...")
try:
    rep.orchestrator.wait_until_complete()
    rgb_annot.detach()
except Exception as e:
    print(f"  Warning: Error during annotator cleanup: {e}")

try:
    rp.destroy()
except Exception as e:
    print(f"  Warning: Error during render product cleanup: {e}")

print("\n" + "=" * 80)
print("✓ Environment test complete!")
print("=" * 80)

# Keep running if not headless and not saving
if not args.headless and args.save_image is None:
    print("\nGUI window should be visible. Press Ctrl+C to exit...")
    try:
        while simulation_app.is_running():
            simulation_app.update()
    except KeyboardInterrupt:
        print("\nExiting...")
else:
    print("\nTest complete. (Use --headless=false to see GUI window)")

simulation_app.close()

