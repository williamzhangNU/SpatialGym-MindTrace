"""
Test loading and previewing an HM3D scene
This script loads a converted HM3D USD scene and renders a preview
HM3D scenes come in GLB format (same as HSSD), so we can use the same conversion process
"""

import argparse
import os
import sys
from isaacsim import SimulationApp

# Parse arguments
parser = argparse.ArgumentParser(description="Test loading an HM3D scene")
parser.add_argument(
    "--scene_id",
    type=str,
    default="00337-CFVBbU9Rsyb",
    help="HM3D scene ID (e.g., '00337-CFVBbU9Rsyb'). Default: 00337-CFVBbU9Rsyb",
)
parser.add_argument(
    "--scene_path",
    type=str,
    default=None,
    help="Full path to USD scene file (overrides scene_id if provided)",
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
print("HM3D Scene Test")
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
    # Default path: converted directory (scene_id has a default value now)
    # Note: scene_id is the directory name (e.g., "00337-CFVBbU9Rsyb")
    # but the USD file name is based on the GLB file name (e.g., "CFVBbU9Rsyb.usd")
    base_dir = "/home/user/jingwen/Data/scene_assets/habitat-matterport-3dresearch/scenes/converted"
    scene_dir = os.path.join(base_dir, args.scene_id)
    
    # Try to find the USD file in the scene directory
    # The USD file name matches the GLB file name (without the scene_id prefix)
    if os.path.isdir(scene_dir):
        # Look for .usd files in the directory
        usd_files = [f for f in os.listdir(scene_dir) if f.endswith('.usd')]
        if usd_files:
            scene_path = os.path.join(scene_dir, usd_files[0])
        else:
            # Fallback: try scene_id.usd (for compatibility)
            scene_path = os.path.join(scene_dir, f"{args.scene_id}.usd")
    else:
        scene_path = os.path.join(scene_dir, f"{args.scene_id}.usd")

print(f"\nScene ID: {args.scene_id if args.scene_id else 'N/A'}")
print(f"Scene path: {scene_path}")

# Check if file exists
if not os.path.exists(scene_path):
    print(f"ERROR: Scene file not found: {scene_path}")
    print("\nPlease ensure:")
    print("  1. The scene has been downloaded from HM3D dataset")
    print("  2. The scene has been converted using glb2usd.py")
    print("  3. The USD file is in: <converted>/<scene_id>/<scene_id>.usd")
    print("  4. Or provide the full path using --scene_path")
    print("\nNote: HM3D scenes come in GLB format, same conversion process as HSSD")
    simulation_app.close()
    exit(1)

# Load the environment
print("\n" + "-" * 80)
print("Loading HM3D scene...")
print("-" * 80)

try:
    # Convert to absolute path if needed
    scene_path = os.path.abspath(scene_path)
    if not open_stage(scene_path):
        print(f"ERROR: Could not load scene: {scene_path}")
        simulation_app.close()
        exit(1)
except Exception as e:
    print(f"ERROR: Exception while loading scene: {e}")
    import traceback
    traceback.print_exc()
    simulation_app.close()
    exit(1)

print("✓ Scene loaded successfully!")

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
rp = rep.create.render_product(cam, resolution, name="hm3d_preview_camera")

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
if args.save_image and args.save_image.lower() != "none":
    if args.save_image.lower() == "auto":
        # Auto-generate output path based on script location
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(script_dir, "output", "previews")
        os.makedirs(output_dir, exist_ok=True, mode=0o755)
        scene_name = args.scene_id if args.scene_id else os.path.splitext(os.path.basename(scene_path))[0]
        output_path = os.path.join(output_dir, f"hm3d_{scene_name}_preview.png")
    else:
        output_path = args.save_image
    
    output_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else "."
    os.makedirs(output_dir, exist_ok=True, mode=0o755)
    
    try:
        img.save(output_path)
    except PermissionError as e:
        print(f"\nERROR: Permission denied when saving image to: {output_path}")
        print(f"Please run: chown -R user:users {os.path.dirname(output_path)}")
        print(f"Or use: ./fix_output_permissions.sh")
        raise
    print(f"\n✓ Preview image saved to: {output_path}")
else:
    print("\nPreview rendered. (Image not saved)")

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
print(f"\nScene file size: {os.path.getsize(scene_path) / (1024*1024):.1f} MB")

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
print("✓ HM3D scene test complete!")
print("=" * 80)

# Keep running if not headless (allow user to explore the scene)
# Even if image was saved, keep window open for exploration
if not args.headless:
    print("\n" + "=" * 80)
    print("GUI window is open. You can now explore the scene!")
    print("Press Ctrl+C to exit...")
    print("=" * 80)
    try:
        while simulation_app.is_running():
            simulation_app.update()
    except KeyboardInterrupt:
        print("\nExiting...")
else:
    print("\nTest complete. (Remove --headless flag to see GUI window and explore)")

simulation_app.close()

