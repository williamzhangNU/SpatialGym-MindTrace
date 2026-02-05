"""
Step 1: List available Isaac Sim environments
This script recursively searches for all USD environment files using omni.client
"""

# 分别统计了isaacsim自带的场景和物体(props), 保存在configs文件夹下
# 场景文件保存在available_scenes.txt中
# 物体文件保存在available_props.txt中

import os
import sys
from isaacsim import SimulationApp

# Create simulation app (headless for faster listing)
simulation_app = SimulationApp({"headless": True})

import omni.client
from isaacsim.storage.native import get_assets_root_path

print("=" * 80)
print("Step 1: Listing Available Isaac Sim Environments")
print("=" * 80)


def is_scene_file(relative_path):
    """
    Determine if a USD file is a scene file (environment) or a prop/object file
    
    Scene files:
    - Not in Props/ directory
    - Not in .thumbs/ directory
    - Not a thumb file
    - Usually at root level of environment directory or in Scenario/Stage directories
    
    Returns: (is_scene, category)
    """
    path_lower = relative_path.lower()
    
    # Definitely not scene files
    if "/props/" in path_lower:
        return False, "prop"
    if ".thumbs/" in path_lower or path_lower.endswith(".thumb.usd"):
        return False, "thumbnail"
    if "/materials/" in path_lower or "/textures/" in path_lower:
        return False, "material"
    
    # Likely scene files
    # Main environment files (directly in environment folder or Scenario folder)
    if any(keyword in path_lower for keyword in [
        "/environments/",
        "/scenario/",
        "/stage/",
        "navigation",
        "warehouse",
        "office",
        "hospital",
        "grid",
        "room"
    ]):
        return True, "scene"
    
    # If we're not sure, check the path depth and structure
    # Scene files are usually at shallow depth (2-3 levels)
    depth = len(relative_path.split("/"))
    if depth <= 4 and not any(skip in path_lower for skip in ["props", "materials", "textures"]):
        return True, "scene"
    
    # Default: treat as prop if uncertain
    return False, "unknown"


def get_usd_files_recursive(folder_path, base_path, scene_files, prop_files, max_depth=5, current_depth=0):
    """
    Recursively search for USD files in a directory by actually listing contents
    Categorizes files into scenes vs props
    
    Args:
        folder_path: Full path to search
        base_path: Base assets path (to compute relative paths)
        scene_files: List to append scene files to
        prop_files: List to append prop files to
        max_depth: Maximum recursion depth
        current_depth: Current recursion depth
    """
    if current_depth >= max_depth:
        return
    
    try:
        result, entries = omni.client.list(folder_path)
        if result != omni.client.Result.OK:
            return
        
        # First, collect all USD files in current directory
        usd_files = []
        subdirs = []
        
        for entry in entries:
            entry_path = f"{folder_path}/{entry.relative_path}"
            
            # Check if it's a USD file
            if entry.relative_path.endswith((".usd", ".usda", ".usdc")):
                usd_files.append((entry_path, entry.relative_path))
            
            # Collect subdirectories to search
            elif entry.flags & omni.client.ItemFlags.CAN_HAVE_CHILDREN:
                # Skip obvious non-scene directories (but still search to find props)
                skip_keywords = ["materials", "textures", "meshescache", ".cache"]
                entry_lower = entry.relative_path.lower()
                
                # Always search Props directories to catalog them, but mark files as props
                # Skip material/texture directories
                should_skip = current_depth >= 3 and any(kw in entry_lower for kw in skip_keywords)
                
                if not should_skip:
                    subdirs.append(entry_path)
        
        # Process USD files found in this directory
        for entry_path, entry_name in usd_files:
            if entry_path.startswith(base_path):
                relative_path = entry_path[len(base_path):]
                
                # Categorize the file
                is_scene, category = is_scene_file(relative_path)
                
                if is_scene:
                    if relative_path not in scene_files:
                        scene_files.append(relative_path)
                        indent = "  " * (current_depth + 1)
                        print(f"{indent}🎬 Scene: {relative_path}")
                else:
                    if relative_path not in prop_files:
                        prop_files.append(relative_path)
                        # Only print props at higher levels to reduce noise
                        if current_depth <= 2:
                            indent = "  " * (current_depth + 1)
                            print(f"{indent}📦 Prop:  {relative_path}")
        
        # Recursively search subdirectories
        for subdir_path in subdirs:
            get_usd_files_recursive(subdir_path, base_path, scene_files, prop_files, max_depth, current_depth + 1)
    
    except Exception as e:
        # Print error but continue
        indent = "  " * (current_depth + 1)
        print(f"{indent}⚠ Error listing {folder_path}: {e}")


# Get assets root path (this returns a URL)
assets_root_path = get_assets_root_path()
if assets_root_path is None:
    print("ERROR: Could not get assets root path!")
    simulation_app.close()
    exit(1)

print(f"\nAssets root path: {assets_root_path}")

# Known environment paths from tutorials and examples
# Try common naming patterns for each environment type
known_env_urls = [
    # Warehouse environments
    "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse.usd",
    "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd",
    # Grid environments
    "/Isaac/Environments/Grid/default_environment.usd",
    "/Isaac/Environments/Grid/gridroom_black.usd",
    # Room environments
    "/Isaac/Environments/Simple_Room/simple_room.usd",
    # Office environments (try different naming patterns)
    "/Isaac/Environments/Office/office.usd",
    "/Isaac/Environments/Office/Office.usd",
    "/Isaac/Environments/Office/office_01.usd",
    # Hospital environments (try different naming patterns)
    "/Isaac/Environments/Hospital/hospital.usd",
    "/Isaac/Environments/Hospital/Hospital.usd",
    "/Isaac/Environments/Hospital/hospital_01.usd",
    # ROS2 navigation scenarios
    "/Isaac/Samples/ROS2/Scenario/multiple_robot_carter_hospital_navigation.usd",
    "/Isaac/Samples/ROS2/Scenario/multiple_robot_carter_office_navigation.usd",
    "/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd",
    # Digital Twin (may be in NVIDIA assets)
    "/NVIDIA/Assets/DigitalTwin/Assets/Warehouse/Digital_Twin_Warehouse_small_warehouse.usd",
]

# Directories to search for environments
search_directories = [
    "/Isaac/Environments",  # Main environments directory
    "/Isaac/Samples/ROS2/Scenario",  # Navigation scenarios  
    "/Isaac/Samples",  # General samples (may contain environments)
]

print("\n" + "=" * 80)
print("Recursively listing and categorizing USD files...")
print("=" * 80)
print("🎬 = Scene files (environments)")
print("📦 = Prop/Object files")
print("=" * 80)

scene_files = []
prop_files = []

# Search in main directories - actually list what's there
for search_dir in search_directories:
    search_path = assets_root_path + search_dir
    print(f"\n📁 Searching in: {search_dir}")
    print("-" * 80)
    get_usd_files_recursive(search_path, assets_root_path, scene_files, prop_files, max_depth=4)

# Also check known paths directly (as a supplement)
print("\n" + "=" * 80)
print("Double-checking known environment paths from tutorials...")
print("=" * 80)

for env_url in known_env_urls:
    # Only check if not already found in either list
    if env_url not in scene_files and env_url not in prop_files:
        env_full_path = assets_root_path + env_url
        result, stat_result = omni.client.stat(env_full_path)
        if result == omni.client.Result.OK:
            is_scene, category = is_scene_file(env_url)
            if is_scene:
                scene_files.append(env_url)
                print(f"  🎬 Also found (known scene): {env_url}")
            else:
                prop_files.append(env_url)
                print(f"  📦 Also found (known prop): {env_url}")

# Sort results for better readability
scene_files.sort()
prop_files.sort()

# Save results
output_dir = os.path.dirname(os.path.dirname(__file__))
os.makedirs(os.path.dirname(os.path.join(output_dir, "configs", "scenes.txt")), exist_ok=True)

# Save scene files (main output for navigation tasks)
scenes_file = os.path.join(output_dir, "configs", "available_scenes.txt")
with open(scenes_file, "w") as f:
    f.write("Available Isaac Sim Scene Files (Environments) for Navigation\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Assets root: {assets_root_path}\n\n")
    f.write(f"Total scene files found: {len(scene_files)}\n\n")
    f.write("Scene Files (use these for navigation tasks):\n")
    f.write("-" * 80 + "\n")
    for scene in scene_files:
        f.write(f"{scene}\n")

# Save prop files (for reference, but not used for loading environments)
props_file = os.path.join(output_dir, "configs", "available_props.txt")
with open(props_file, "w") as f:
    f.write("Available Isaac Sim Prop/Object Files (for reference only)\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Total prop files found: {len(prop_files)}\n\n")
    f.write("Prop/Object Files (not used for scene loading):\n")
    f.write("-" * 80 + "\n")
    for prop in prop_files:
        f.write(f"{prop}\n")

# Print summary
print("\n" + "=" * 80)
print("Summary")
print("=" * 80)
print(f"🎬 Scene files (environments): {len(scene_files)}")
print(f"📦 Prop/Object files: {len(prop_files)}")
print(f"📊 Total files: {len(scene_files) + len(prop_files)}")

print("\n" + "=" * 80)
print("Top Scene Files (Environments for Navigation):")
print("=" * 80)
for i, scene in enumerate(scene_files[:30], 1):  # Show first 30
    print(f"  {i:2d}. {scene}")
if len(scene_files) > 30:
    print(f"  ... and {len(scene_files) - 30} more scene files")

print(f"\n✓ Scene files saved to: {scenes_file}")
print(f"✓ Prop files saved to: {props_file}")
print("\n💡 Use scene files for loading environments in navigation tasks!")
print("   Next step: Run 02_test_environment.py to test loading a scene")

simulation_app.close()
