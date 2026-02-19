#!/usr/bin/env python3
"""
Compose InternScenes GLB scene using official compose_scenes.py logic.

This script:
1. Uses the official InternScenes compose_scenes.py to generate a GLB scene
2. Copies StructureMesh (floor/wall/ceiling) from input to output directory
3. Converts GLB to USD using Blender glb2usd.py

Usage:
    # In conda environment 'internscenes':
    python compose_official_scene.py \
        --scene-name scannet/scene0000_00 \
        --internscenes-root /home/user/jingwen/Data/scene_assets/InternScenes \
        --glb2usd-script /home/user/jingwen/SpatialGym/Navigation/data_converter/scene_format_convert/glb2usd.py

    # Or for arkitscenes:
    python compose_official_scene.py \
        --scene-name arkitscenes/Training/45663363 \
        --internscenes-root /home/user/jingwen/Data/scene_assets/InternScenes \
        --glb2usd-script /home/user/jingwen/SpatialGym/Navigation/data_converter/scene_format_convert/glb2usd.py
"""

import os
import sys
import shutil
import subprocess
import argparse
from pathlib import Path


def fix_objaverse_symlinks(asset_library_dir):
    """Create symlinks for nested objaverse/objaverse/ directory structure."""
    objaverse_base = os.path.join(asset_library_dir, 'objaverse')
    nested_dir = os.path.join(objaverse_base, 'objaverse')
    
    if not os.path.isdir(nested_dir):
        return
    
    import glob
    created = 0
    for glb in glob.glob(os.path.join(nested_dir, '*.glb')):
        basename = os.path.basename(glb)
        link_path = os.path.join(objaverse_base, basename)
        if not os.path.exists(link_path):
            os.symlink(os.path.join('objaverse', basename), link_path)
            created += 1
    
    if created > 0:
        print(f"[fix_objaverse] Created {created} symlinks for nested objaverse structure")


def copy_structure_mesh(scene_info_dir, scene_name, output_dir):
    """Copy StructureMesh from input data directory to output directory."""
    input_structure_dir = os.path.join(scene_info_dir, scene_name, 'StructureMesh')
    output_structure_dir = os.path.join(output_dir, 'StructureMesh')
    
    if not os.path.isdir(input_structure_dir):
        print(f"[StructureMesh] Not found in input: {input_structure_dir}")
        return False
    
    # Copy StructureMesh to output directory (where official code expects it)
    if os.path.exists(output_structure_dir):
        shutil.rmtree(output_structure_dir)
    shutil.copytree(input_structure_dir, output_structure_dir)
    print(f"[StructureMesh] Copied from {input_structure_dir} to {output_structure_dir}")
    return True


def compose_scene(internscenes_root, scene_name, use_texture=True, add_floor=True, add_wall=True, add_ceiling=True):
    """Compose GLB scene using official compose_scenes.py logic."""
    BASE_DIR = Path(internscenes_root)
    sys.path.insert(0, str(BASE_DIR))
    
    # Support two layouts:
    # 1) Original repo: InternScenes/InternScenes_Real2Sim/...
    # 2) Your layout:   InternScenes_Real2Sim/... directly under BASE_DIR
    try:
        import InternScenes.InternScenes_Real2Sim.compose_scenes as cs  # type: ignore
    except ModuleNotFoundError:
        # Fall back to direct package under BASE_DIR
        sys.path.insert(0, str(BASE_DIR / "InternScenes_Real2Sim"))
        import InternScenes_Real2Sim.compose_scenes as cs  # type: ignore
    
    # Override paths to point to actual data locations
    cs.ASSET_LIBRARY_FOLDER = str(BASE_DIR / 'data' / 'asset_library')
    cs.SCENE_INFO_DIR       = str(BASE_DIR / 'data' / 'Layout_info')
    cs.SCENE_SAVE_DIR       = str(BASE_DIR / 'tutorial' / 'examples' / 'composed_scenes')
    
    print(f"[compose] Using paths:")
    print(f"  ASSET_LIBRARY: {cs.ASSET_LIBRARY_FOLDER}")
    print(f"  SCENE_INFO_DIR: {cs.SCENE_INFO_DIR}")
    print(f"  SCENE_SAVE_DIR: {cs.SCENE_SAVE_DIR}")
    
    # Fix objaverse nested directory
    fix_objaverse_symlinks(cs.ASSET_LIBRARY_FOLDER)
    
    # Create output directory
    output_dir = BASE_DIR / 'tutorial' / 'examples' / 'composed_scenes' / scene_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[compose] Output directory: {output_dir}")
    
    # Copy StructureMesh BEFORE composing (official code expects it in output dir)
    # Only copy if at least one structure component is needed
    if add_floor or add_wall or add_ceiling:
        copy_structure_mesh(cs.SCENE_INFO_DIR, scene_name, str(output_dir))
    
    # Compose scene (use the same module `cs` we already imported above)
    scene_composer = cs.SceneComposer()
    
    print(f"\n[compose] Composing scene: {scene_name}")
    print(f"[compose] Structure options: floor={add_floor}, wall={add_wall}, ceiling={add_ceiling}")
    scene_composer.compose_one_scene(
        scene_name,
        use_texture=use_texture,
        add_floor=add_floor,
        add_wall=add_wall,
        add_ceiling=add_ceiling,
    )
    
    glb_path = output_dir / 'glb_scene.glb'
    if glb_path.exists():
        print(f"[compose] ✓ GLB saved: {glb_path}")
        return str(glb_path)
    else:
        print(f"[compose] ✗ GLB not found: {glb_path}")
        return None


def convert_glb_to_usd(glb_path, glb2usd_script):
    """Convert GLB to USD using Blender glb2usd.py."""
    if not os.path.exists(glb_path):
        print(f"[glb2usd] GLB not found: {glb_path}")
        return None
    
    output_dir = os.path.dirname(glb_path)
    usd_path = os.path.join(output_dir, 'glb_scene.usd')
    
    print(f"\n[glb2usd] Converting: {glb_path}")
    print(f"[glb2usd] To: {usd_path}")
    
    # Run Blender conversion
    cmd = [
        'blender', '-b', '-P', glb2usd_script, '--',
        glb_path,
        output_dir
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if os.path.exists(usd_path):
        size_mb = os.path.getsize(usd_path) / (1024 * 1024)
        print(f"[glb2usd] ✓ USD created: {usd_path} ({size_mb:.1f} MB)")
        return usd_path
    else:
        print(f"[glb2usd] ✗ USD not created")
        if result.stderr:
            print(f"[glb2usd] Error: {result.stderr[-500:]}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Compose InternScenes GLB scene using official logic and convert to USD',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--scene-name', required=True,
                        help='Scene name (e.g., "scannet/scene0000_00" or "arkitscenes/Training/45663363")')
    parser.add_argument('--internscenes-root', required=True,
                        help='Path to InternScenes repository root')
    parser.add_argument('--glb2usd-script', required=True,
                        help='Path to Blender glb2usd.py script')
    parser.add_argument('--no-texture', action='store_true',
                        help='Disable texture loading')
    parser.add_argument('--no-structure', action='store_true',
                        help='Skip all structure (floor/wall/ceiling) - shortcut for --no-floor --no-wall --no-ceiling')
    parser.add_argument('--no-floor', action='store_true',
                        help='Skip floor')
    parser.add_argument('--no-wall', action='store_true',
                        help='Skip wall')
    parser.add_argument('--no-ceiling', action='store_true',
                        help='Skip ceiling')
    
    args = parser.parse_args()
    
    # Determine structure flags
    if args.no_structure:
        # If --no-structure is set, disable all
        add_floor = False
        add_wall = False
        add_ceiling = False
    else:
        # Otherwise, use individual flags
        add_floor = not args.no_floor
        add_wall = not args.no_wall
        add_ceiling = not args.no_ceiling
    
    # Compose GLB
    glb_path = compose_scene(
        args.internscenes_root,
        args.scene_name,
        use_texture=not args.no_texture,
        add_floor=add_floor,
        add_wall=add_wall,
        add_ceiling=add_ceiling,
    )
    
    if not glb_path:
        print("\n[ERROR] Failed to compose GLB scene")
        return 1
    
    # Convert to USD
    usd_path = convert_glb_to_usd(glb_path, args.glb2usd_script)
    
    if not usd_path:
        print("\n[ERROR] Failed to convert GLB to USD")
        return 1
    
    print(f"\n[SUCCESS] Scene ready:")
    print(f"  GLB: {glb_path}")
    print(f"  USD: {usd_path}")
    print(f"\nTo view in Isaac Sim:")
    print(f"  cd /home/user/jingwen/SpatialGym/Navigation/scene_test/internscene_scene")
    print(f"  ./run_test_internscene.sh --scene_path {usd_path}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
