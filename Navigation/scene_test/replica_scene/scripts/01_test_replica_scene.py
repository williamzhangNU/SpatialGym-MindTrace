"""
Test loading and previewing a Replica scene
This script loads a converted Replica USD scene and renders a preview
Replica scenes come in PLY format, converted via PLY -> OBJ -> USD
"""

import argparse
import os
import sys
from isaacsim import SimulationApp

# Parse arguments
parser = argparse.ArgumentParser(description="Test loading a Replica scene")
parser.add_argument(
    "--scene_name",
    type=str,
    default="apartment_0",
    help="Replica scene name (e.g., 'apartment_0', 'office_0', 'room_0'). Default: apartment_0",
)
parser.add_argument(
    "--scene_path",
    type=str,
    default=None,
    help="Full path to USD scene file (overrides scene_name if provided)",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run in headless mode (no GUI window)",
)
parser.add_argument(
    "--save_image",
    type=str,
    default="auto",
    help="Save preview image to this path. Use 'auto' (default) to auto-generate path, 'none' to disable saving",
)
args = parser.parse_args()

# Create simulation app (GUI mode by default unless headless is specified)
simulation_app = SimulationApp({"headless": args.headless})

print("=" * 80)
print("Replica Scene Test")
print("=" * 80)

import omni.replicator.core as rep
import omni.usd
import numpy as np
from PIL import Image
from isaacsim.core.utils.stage import open_stage, get_current_stage
from pxr import UsdGeom

# Determine the scene file path
if args.scene_path:
    scene_path = args.scene_path
else:
    # Default path: converted directory
    base_dir = "/home/user/jingwen/Data/scene_assets/replica-scenes/converted"
    scene_dir = os.path.join(base_dir, args.scene_name)
    scene_path = os.path.join(scene_dir, f"{args.scene_name}.usd")

print(f"\nScene name: {args.scene_name}")
print(f"Scene path: {scene_path}")

# Check if file exists
if not os.path.exists(scene_path):
    print(f"ERROR: Scene file not found: {scene_path}")
    print("\nPlease ensure:")
    print("  1. The scene has been downloaded from Replica dataset")
    print("  2. The scene has been converted using convert_replica_scenes.sh")
    print("     (PLY -> OBJ -> USD conversion)")
    print("  3. The USD file is in: <converted>/<scene_name>/<scene_name>.usd")
    print("  4. Or provide the full path using --scene_path")
    print("\nAvailable Replica scenes:")
    print("  - apartment_0, apartment_1, apartment_2")
    print("  - office_0, office_1, office_2, office_3, office_4")
    print("  - room_0, room_1, room_2")
    print("  - hotel_0")
    print("  - frl_apartment_0-5, frl_office_0-4")
    simulation_app.close()
    exit(1)

# Load the environment
print("\n" + "-" * 80)
print("Loading Replica scene...")
print("-" * 80)

try:
    # Convert to absolute path if needed
    scene_path = os.path.abspath(scene_path)
    if not open_stage(scene_path):
        print(f"ERROR: Could not load scene: {scene_path}")
        simulation_app.close()
        exit(1)
    print(f"✓ Scene loaded: {scene_path}")
except Exception as e:
    print(f"ERROR: Failed to load scene: {e}")
    simulation_app.close()
    exit(1)

# Wait for the stage to be ready
for _ in range(10):
    simulation_app.update()

# Get stage information
stage = get_current_stage()
print(f"\nStage root: {stage.GetRootLayer().identifier}")

# Count prims in the scene
def count_prims(prim, count=0):
    count += 1
    for child in prim.GetChildren():
        count = count_prims(child, count)
    return count

root_prim = stage.GetPseudoRoot()
total_prims = count_prims(root_prim) - 1  # Subtract root
print(f"Total prims in scene: {total_prims}")

# Count lights
light_count = 0
for prim in stage.Traverse():
    if "Light" in prim.GetTypeName():
        light_count += 1
print(f"Lights in scene: {light_count}")

# Setup camera and rendering
print("\n" + "-" * 80)
print("Setting up camera and rendering...")
print("-" * 80)

# Create camera with appropriate position for indoor scenes
camera_position = (5, 5, 2)  # Adjusted for indoor navigation scenes
look_at = (0, 0, 0)

camera = rep.create.camera(
    position=camera_position,
    look_at=look_at,
)

# Create render product
resolution = (1024, 1024)
render_product = rep.create.render_product(camera, resolution=resolution)
print(f"✓ Camera created at {camera_position}, looking at {look_at}")
print(f"✓ Render product created: {resolution}")

# Setup RGB annotator
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
rgb_annot.attach([render_product])

# Initialize Replicator
rep.orchestrator.set_capture_on_play(False)

# Render a few frames to ensure everything is ready
print("\nRendering frames...")
for i in range(30):
    simulation_app.update()

# Capture image
print("Capturing image...")
rep.orchestrator.step()

# Get the rendered image
rgb_data = rgb_annot.get_data()

if rgb_data is None:
    print("ERROR: Failed to capture RGB data")
    simulation_app.close()
    exit(1)

# Convert to numpy array (handle both dict and direct array returns)
if isinstance(rgb_data, np.ndarray):
    image_array = rgb_data
else:
    image_array = rgb_data.get("data", rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data))

print(f"✓ Image captured: shape={image_array.shape}, dtype={image_array.dtype}")

# Save image
if args.save_image and args.save_image.lower() != "none":
    if args.save_image.lower() == "auto":
        output_dir = "/home/user/jingwen/SpatialGym/Navigation/scene_test/replica_scene/output/previews"
        os.makedirs(output_dir, mode=0o755, exist_ok=True)
        output_path = os.path.join(output_dir, f"replica_{args.scene_name}_preview.png")
    else:
        output_path = args.save_image

    try:
        # Convert to uint8 if needed
        if image_array.dtype != np.uint8:
            if image_array.max() <= 1.0:
                image_array = (image_array * 255).astype(np.uint8)
            else:
                image_array = image_array.astype(np.uint8)

        # Convert RGB to PIL Image
        image = Image.fromarray(image_array)
        image.save(output_path)
        print(f"✓ Preview saved: {output_path}")
    except PermissionError as e:
        print(f"⚠ Permission error saving image: {e}")
        print(f"  Try running: sudo chown -R user:users {os.path.dirname(output_path)}")
    except Exception as e:
        print(f"⚠ Error saving image: {e}")

# Display GPU information
try:
    import torch

    if torch.cuda.is_available():
        print(f"\nGPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("\nGPU: Not available (using CPU)")
except:
    print("\nGPU: Information not available")

print("\n" + "=" * 80)
print("Scene loaded successfully!")
print("=" * 80)

# If not headless, keep the window open for exploration
if not args.headless:
    print("\nGUI window is open. Explore the scene!")
    print("Close the window or press Ctrl+C to exit.")
    try:
        while simulation_app.is_running():
            simulation_app.update()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
else:
    print("\nRunning in headless mode, closing...")

# Cleanup
try:
    if simulation_app.is_running():
        rep.orchestrator.wait_until_complete()
        if rgb_annot is not None:
            rgb_annot.detach()
        if render_product is not None:
            render_product.destroy()
except Exception as e:
    print(f"Warning during cleanup: {e}")

simulation_app.close()

