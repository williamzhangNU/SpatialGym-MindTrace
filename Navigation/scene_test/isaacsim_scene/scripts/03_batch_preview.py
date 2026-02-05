"""
Step 3: Batch preview all available environments
This script loads and previews each environment from the list
"""

import os
import sys
from isaacsim import SimulationApp

# Create simulation app (GUI mode to see all environments)
simulation_app = SimulationApp({"headless": False})

print("=" * 80)
print("Step 3: Batch Preview Indoor Navigation Scenes")
print("=" * 80)

# Print GPU information before importing Isaac Sim modules
print("\nSystem Information:")
try:
    import subprocess
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], 
                          capture_output=True, text=True, timeout=5)
    if result.returncode == 0:
        gpu_info = result.stdout.strip()
        print(f"  GPU: {gpu_info}")
    else:
        print(f"  GPU: Could not query (nvidia-smi failed)")
except Exception as e:
    print(f"  GPU: Could not query ({e})")

import omni.replicator.core as rep
import omni.usd
import numpy as np
from PIL import Image
from isaacsim.core.utils.stage import open_stage, get_current_stage, create_new_stage
from isaacsim.storage.native import get_assets_root_path

# Check RTX/GPU rendering settings (after Isaac Sim modules are loaded)
try:
    import omni.kit.app
    app = omni.kit.app.get_app()
    if app:
        # Check RTX rendering status
        rtx_enabled = app.get_setting("/rtx/enabled")
        renderer = app.get_setting("/rtx/rendermode")
        print(f"  RTX Enabled: {rtx_enabled}")
        print(f"  Renderer Mode: {renderer}")
        print(f"  ✓ Isaac Sim is configured to use GPU for rendering")
    else:
        print(f"  Note: Could not access app settings")
except Exception as e:
    print(f"  Note: Could not check RTX settings: {e}")
print()

# Get assets root path
assets_root_path = get_assets_root_path()
if assets_root_path is None:
    print("ERROR: Could not get assets root path!")
    simulation_app.close()
    exit(1)

# Read the list of indoor navigation scenes
script_dir = os.path.dirname(__file__)
env_list_file = os.path.join(script_dir, "..", "configs", "indoor_scenes.txt")

if not os.path.exists(env_list_file):
    print(f"ERROR: Indoor navigation scenes file not found: {env_list_file}")
    print("Please make sure indoor_scenes.txt exists in configs/")
    print(f"Looking for: {env_list_file}")
    simulation_app.close()
    exit(1)

# Parse the environment list (read all lines starting with /Isaac/)
environments = []
with open(env_list_file, "r") as f:
    for line in f:
        line = line.strip()
        if line and line.startswith("/Isaac/") and line.endswith(".usd"):
            environments.append(line)

if len(environments) == 0:
    print(f"WARNING: No environments found in {env_list_file}")
    print("Please run 01_list_environments.py first!")
    simulation_app.close()
    exit(1)

print(f"\nFound {len(environments)} environments to preview")
print("Press Enter after each environment loads to continue to the next one...")

output_dir = os.path.join(script_dir, "..", "output", "previews")
os.makedirs(output_dir, exist_ok=True, mode=0o755)  # Ensure directory is writable
# Make sure we have write permissions
try:
    test_file = os.path.join(output_dir, ".test_write")
    with open(test_file, "w") as f:
        f.write("test")
    os.remove(test_file)
except PermissionError:
    print(f"ERROR: Cannot write to output directory: {output_dir}")
    print("Please fix permissions with: chmod -R 755 " + os.path.dirname(output_dir))
    simulation_app.close()
    exit(1)

# Variables to track render products across iterations
rp = None
rgb_annot = None

# Preview each environment
for i, env_url in enumerate(environments, 1):
    print("\n" + "=" * 80)
    print(f"Environment {i}/{len(environments)}: {env_url}")
    print("=" * 80)
    
    # Cleanup previous render products before creating new stage (except for first iteration)
    if i > 1 and rp is not None and rgb_annot is not None:
        print("  Cleaning up previous render products...")
        try:
            rep.orchestrator.wait_until_complete()
        except Exception as e:
            print(f"    Warning: Error waiting for orchestrator: {e}")
        
        try:
            rgb_annot.detach()
        except Exception as e:
            print(f"    Warning: Error detaching annotator: {e}")
        
        try:
            rp.destroy()
        except Exception as e:
            print(f"    Warning: Error destroying render product: {e}")
        
        rp = None
        rgb_annot = None
    
    env_path = assets_root_path + env_url
    
    # Create a new stage for each environment
    create_new_stage()
    
    # Load the environment
    print(f"Loading {env_url}...")
    try:
        if not open_stage(env_path):
            print(f"  ✗ Failed to load {env_url}, skipping...")
            # Clean up any partially created render products
            if rp is not None:
                try:
                    rp.destroy()
                except:
                    pass
                rp = None
            if rgb_annot is not None:
                try:
                    rgb_annot.detach()
                except:
                    pass
                rgb_annot = None
            continue
        print(f"  ✓ Loaded successfully!")
    except Exception as e:
        print(f"  ✗ Error loading {env_url}: {e}, skipping...")
        # Clean up any partially created render products
        if rp is not None:
            try:
                rp.destroy()
            except:
                pass
            rp = None
        if rgb_annot is not None:
            try:
                rgb_annot.detach()
            except:
                pass
            rgb_annot = None
        continue
    
    # Setup camera and render
    rep.orchestrator.set_capture_on_play(False)
    stage = get_current_stage()
    
    # Adjust camera position based on scene type for better view
    # For indoor scenes, try to get a good overview angle
    cam = rep.create.camera(
        position=(15, 15, 8),  # Higher and further back for indoor scenes
        look_at=(0, 0, 0),  # Look at origin
    )
    
    resolution = (512, 512)
    rp = rep.create.render_product(cam, resolution, name=f"preview_camera_{i}")
    rep.orchestrator.preview()
    
    rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annot.attach(rp)
    
    # Wait for scene to stabilize
    print("  Waiting for scene to stabilize...")
    try:
        for frame in range(100):
            if not simulation_app.is_running():
                print("  ✗ Simulation app stopped, aborting...")
                break
            simulation_app.update()
            if frame % 20 == 0:
                print(f"    Frame {frame}/100...")
        
        if not simulation_app.is_running():
            print("  ✗ Simulation app stopped, skipping remaining scenes...")
            break
        
        # Render multiple frames for better quality and longer display
        print("  Rendering preview (this will take a few seconds)...")
        for render_frame in range(5):  # Render 5 frames
            if not simulation_app.is_running():
                break
            rep.orchestrator.step(rt_subframes=8)
            simulation_app.update()
    except Exception as e:
        print(f"  ✗ Error during rendering: {e}")
        # Continue to cleanup and next scene
        if i < len(environments):
            continue
    
    # Get and save image (use the last rendered frame)
    rgb_data = rgb_annot.get_data()
    if isinstance(rgb_data, np.ndarray):
        img_array = rgb_data
    else:
        img_array = rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data)
    
    img = Image.fromarray(img_array)
    
    # Save preview
    env_name = env_url.split("/")[-1].replace(".usd", "")
    preview_path = os.path.join(output_dir, f"{i:02d}_{env_name}.png")
    try:
        img.save(preview_path)
        print(f"  ✓ Preview saved to: {preview_path}")
    except PermissionError as e:
        print(f"  ✗ ERROR: Cannot save preview image: {e}")
        print(f"    Path: {preview_path}")
        print(f"    Please fix permissions: chmod -R 755 {os.path.dirname(output_dir)}")
        continue  # Skip to next environment instead of crashing
    except Exception as e:
        print(f"  ✗ ERROR: Failed to save preview: {e}")
        continue  # Skip to next environment
    
    # Scene stats
    prim_count = sum(1 for _ in stage.Traverse())
    print(f"  Scene contains {prim_count} prims")
    
    # Keep the scene displayed for a longer time
    print(f"\n  ✓ Environment {i}/{len(environments)} loaded and rendered.")
    print(f"  Scene is now displayed in the Isaac Sim window.")
    
    if i < len(environments) and simulation_app.is_running():
        import time
        # Keep the scene visible for 10 seconds by updating the simulation
        print(f"  Keeping scene visible for 10 seconds (rendering continuously)...")
        start_time = time.time()
        frame_count = 0
        try:
            while time.time() - start_time < 10 and simulation_app.is_running():
                simulation_app.update()  # Keep the window responsive and rendering
                frame_count += 1
                if frame_count % 60 == 0:  # Print every ~1 second (assuming 60fps)
                    elapsed = int(time.time() - start_time)
                    remaining = 10 - elapsed
                    if remaining > 0:
                        print(f"    ({remaining} seconds remaining...)")
            if simulation_app.is_running():
                print("  (10 seconds elapsed, continuing to next scene...)\n")
            else:
                print("  (Simulation stopped, exiting...)\n")
                break
        except Exception as e:
            print(f"  ✗ Error during display: {e}")
            continue
    
    # Note: Cleanup will happen at the beginning of next iteration
    # For the last scene, cleanup after the loop

# Final cleanup for the last scene
if rp is not None and rgb_annot is not None:
    print("\nCleaning up final render products...")
    try:
        rep.orchestrator.wait_until_complete()
        rgb_annot.detach()
        rp.destroy()
    except Exception as e:
        print(f"  Warning: Error during final cleanup: {e}")

print("\n" + "=" * 80)
print("✓ Batch preview complete!")
print(f"All previews saved to: {output_dir}")
print("=" * 80)

simulation_app.close()

