#!/usr/bin/env python3
"""
Compose InternScenes-Gen scene from layout.json and convert to USD.

This script:
1. Reads layout.json from InternScenes_Gen/Layout_info
2. Loads GLB assets from Asset_Library based on model_uid
3. Composes scene by placing objects according to bbox (following official compose_scenes.py logic)
4. Converts composed GLB to USD using Blender glb2usd.py

Usage:
    # In conda environment 'internscenes':
    python compose_genscene.py \
        --scene-name livingroom/5000 \
        --layout-info-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info \
        --asset-library-root /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Asset_Library \
        --glb2usd-script /home/user/jingwen/SpatialGym/Navigation/data_converter/scene_format_convert/glb2usd.py
    
    # Output will be saved to:
    # /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted/livingroom/5000/
"""

import os
import sys
import json
import shutil
import subprocess
import argparse
import numpy as np
from pathlib import Path

try:
    import trimesh
    from trimesh import transformations
    from trimesh.transformations import rotation_matrix
except ImportError:
    print("ERROR: trimesh not installed. Please install: pip install trimesh")
    sys.exit(1)


def find_glb_asset(model_uid, asset_library_root):
    """Find GLB file for given model_uid in Asset_Library.
    
    model_uid formats:
    - Infinigen_asset: "Infinigen_asset/livingroom/5000/KitchenCabinetFactory(9459713)_spawn_asset(8505840)"
    - IM: "IM/LampFactory/2456197925"
    
    Returns: Path to whole.glb file or None
    """
    base_path = Path(asset_library_root)
    
    # Split model_uid into parts
    parts = model_uid.split('/')
    
    if len(parts) < 2:
        return None
    
    prefix = parts[0]  # "Infinigen_asset" or "IM"
    
    if prefix == "IM":
        # IM format: IM/FactoryName/ID
        # Path: IM/FactoryName/ID/whole.glb
        if len(parts) >= 3:
            factory_name = parts[1]
            asset_id = parts[2]
            glb_path = base_path / "IM" / factory_name / asset_id / "whole.glb"
            if glb_path.exists():
                return str(glb_path)
    
    elif prefix == "Infinigen_asset":
        # Infinigen_asset format: Infinigen_asset/room_type/scene_id/FactoryName(...)
        # Try multiple possible paths (check direct path first as it's more common):
        
        # Path 1: Direct path (if extracted directly)
        # Infinigen_asset/livingroom/5000/FactoryName(...)/whole.glb
        direct_path = base_path / model_uid / "whole.glb"
        if direct_path.exists():
            return str(direct_path)
        
        # Path 2: Release data path (if extracted from tar.gz with release_data structure)
        # Infinigen_asset/release_data/Asset_Library/Infinigen_asset/livingroom/5000/FactoryName(...)/whole.glb
        release_path = base_path / "Infinigen_asset" / "release_data" / "Asset_Library" / model_uid / "whole.glb"
        if release_path.exists():
            return str(release_path)
    
    return None


def load_canonical_mesh(glb_path, use_texture=False):
    """
    Load mesh and apply canonical transformation.
    Canonical: object is centered and facing X-axis direction, Z-axis is up.
    For InternScenes-Gen assets, we apply the same initial rotation as gen_assets.
    """
    if use_texture:
        mesh = trimesh.load(glb_path)
    else:
        mesh = trimesh.load(glb_path, force="mesh")
    
    # Center the mesh
    mesh_origin_centroid = mesh.bounding_box.centroid
    mesh.apply_translation(-mesh_origin_centroid)
    
    # Apply initial rotation (same as gen_assets in official code)
    # Rotate 90 degrees around Z, then 90 degrees around X
    transform = rotation_matrix(0.5 * np.pi, [0, 0, 1]) @ rotation_matrix(0.5 * np.pi, [1, 0, 0])
    mesh.apply_transform(transform)
    
    return mesh


def get_scale_transform_from_rules(mesh_size, instance_info, bbox_data_key="bbox"):
    """
    Calculate scale based on mesh_size & instance_info's bbox.
    Returns a 4x4 transform matrix.
    Following official compose_scenes.py logic.
    """
    category = instance_info.get("category", "")
    
    if category not in ["carpet", "clothes"]:
        target_size = np.array(instance_info[bbox_data_key][3:6])
        scale = target_size / mesh_size
        scale_matrix = np.diag([scale[0], scale[1], scale[2], 1])
        return scale_matrix
    
    elif category == "carpet":
        # Special handling for carpet orientation
        target_size = np.array(instance_info[bbox_data_key][3:6])
        scale_factors = target_size / mesh_size
        
        if target_size[2]/target_size[0] > 150 or target_size[2]/target_size[1] > 150:
            # Carpet wrong orientation causing excessive stretching
            if target_size[2]/target_size[0] > target_size[2]/target_size[1]:
                rotation_matrix = transformations.rotation_matrix(0.5 * np.pi, [0, 1, 0])  # Rotate 90 deg around Y
                target_size = np.array([target_size[2], target_size[0], target_size[1]])
                scale_factors = target_size / mesh_size
                scale_matrix = np.diag([scale_factors[0], scale_factors[1], scale_factors[2]/100.0, 1])
            else:
                rotation_matrix = transformations.rotation_matrix(0.5 * np.pi, [1, 0, 0])  # Rotate 90 deg around X
                target_size = np.array([target_size[0], target_size[2], target_size[1]])
                scale_factors = target_size / mesh_size
                scale_matrix = np.diag([scale_factors[0], scale_factors[1], scale_factors[2]/100.0, 1])
            
            return scale_matrix @ rotation_matrix
        else:
            # Carpet normal orientation
            scale_matrix = np.diag([scale_factors[0], scale_factors[1], scale_factors[2]/100.0, 1])
            return scale_matrix
    
    elif category == "clothes":
        target_size = np.array(instance_info[bbox_data_key][3:6])
        scale = target_size / mesh_size
        min_scale = min(scale)
        scale_matrix = np.diag([min_scale, min_scale, min_scale, 1])
        return scale_matrix
    
    # Default: uniform scaling
    target_size = np.array(instance_info[bbox_data_key][3:6])
    scale = target_size / mesh_size
    scale_matrix = np.diag([scale[0], scale[1], scale[2], 1])
    return scale_matrix


def copy_structure_mesh(layout_info_root, scene_name, output_dir):
    """Copy StructureMesh from input data directory to output directory."""
    input_structure_dir = Path(layout_info_root) / scene_name / 'StructureMesh'
    output_structure_dir = Path(output_dir) / 'StructureMesh'
    
    if not input_structure_dir.exists():
        print(f"[StructureMesh] Not found in input: {input_structure_dir}")
        return False
    
    # Copy StructureMesh to output directory (where code expects it)
    if output_structure_dir.exists():
        shutil.rmtree(output_structure_dir)
    shutil.copytree(input_structure_dir, output_structure_dir)
    print(f"[StructureMesh] Copied from {input_structure_dir} to {output_structure_dir}")
    return True


def _room_z_range_from_layout(layout):
    """Compute room z min/max from all layout bboxes (center +/- half size in z)."""
    z_mins, z_maxs = [], []
    for obj in layout:
        bbox = obj.get('bbox')
        if not bbox or len(bbox) < 6:
            continue
        cz, sz = bbox[2], bbox[5]
        z_mins.append(cz - sz / 2)
        z_maxs.append(cz + sz / 2)
    if not z_mins:
        return 0.0, 3.0
    return min(z_mins), max(z_maxs)


def _is_ceiling_light(obj, room_z_max, threshold=0.4):
    """True if object is a light/lamp mounted near the ceiling (to be excluded when ceiling is removed)."""
    category = (obj.get('category') or '').lower()
    model_uid = (obj.get('model_uid') or '')
    bbox = obj.get('bbox')
    if not bbox or len(bbox) < 6:
        return False
    cz, sz = bbox[2], bbox[5]
    z_top = cz + sz / 2
    # Ceiling zone: within threshold (meters) of room top
    in_ceiling_zone = z_top >= room_z_max - threshold
    if not in_ceiling_zone:
        return False
    # Must be a light/lamp type
    if category in ('light', 'lamp'):
        return True
    if 'CeilingLight' in model_uid or 'ceilinglight' in model_uid.lower():
        return True
    return False


def compose_scene_from_layout(layout_path, asset_library_root, output_dir, layout_info_root, scene_name, use_texture=True, add_floor=True, add_wall=True, add_ceiling=True, exclude_ceiling_lights=False):
    """Compose scene from layout.json by loading and placing GLB assets.
    
    Following the official compose_scenes.py logic:
    1. Load canonical mesh (centered and rotated)
    2. Apply scale based on bbox size
    3. Apply rotation from bbox euler angles
    4. Apply translation from bbox center
    5. Apply final rotation to make scene Y-up
    6. Add StructureMesh (floor/wall/ceiling) if available

    When exclude_ceiling_lights is True (e.g. used with --no-ceiling), objects that are
    lights/lamps in the ceiling zone (by bbox) are skipped so they do not float in the scene.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy StructureMesh BEFORE composing (if needed)
    if add_floor or add_wall or add_ceiling:
        copy_structure_mesh(layout_info_root, scene_name, output_dir)
    
    # Load layout
    with open(layout_path, 'r') as f:
        layout = json.load(f)
    
    print(f"[compose] Loaded layout with {len(layout)} objects")
    room_z_min, room_z_max = _room_z_range_from_layout(layout)
    if exclude_ceiling_lights:
        print(f"[compose] Excluding ceiling lights (room z range: {room_z_min:.2f} .. {room_z_max:.2f})")
    
    # Create scene
    scene = trimesh.Scene()
    
    loaded_count = 0
    failed_count = 0
    failed_uids = []
    skipped_ceiling_lights = 0
    
    for idx, obj in enumerate(layout):
        obj_id = obj.get('id', idx)
        model_uid = obj.get('model_uid')
        bbox = obj.get('bbox')
        category = obj.get('category', 'unknown')
        
        if not model_uid or not bbox:
            print(f"[compose] WARNING: Object {obj_id} missing model_uid or bbox, skipping")
            failed_count += 1
            continue
        
        if exclude_ceiling_lights and _is_ceiling_light(obj, room_z_max):
            skipped_ceiling_lights += 1
            if skipped_ceiling_lights <= 5:
                print(f"[compose] Skipping ceiling light: {category} {model_uid[:50]}... z_top={bbox[2]+bbox[5]/2:.2f}")
            continue
        
        # Find GLB file
        glb_path = find_glb_asset(model_uid, asset_library_root)
        if not glb_path:
            print(f"[compose] WARNING: Could not find GLB for {model_uid}, skipping")
            failed_count += 1
            failed_uids.append(model_uid)
            continue
        
        # Load and process mesh
        try:
            # Load canonical mesh (centered and rotated)
            mesh = load_canonical_mesh(glb_path, use_texture=use_texture)
            
            # Get mesh bounding box extents for scaling
            mesh_size = mesh.bounding_box.extents
            
            # Build transform matrix (following official logic)
            transform_final = np.eye(4)
            
            # 1. Scale
            scale_transform_matrix = get_scale_transform_from_rules(mesh_size, obj, bbox_data_key="bbox")
            transform_final = scale_transform_matrix @ transform_final
            
            # 2. Rotation from bbox euler angles
            euler_angles = np.array(bbox[6:9])
            rotation_matrix = transformations.euler_matrix(
                euler_angles[0], euler_angles[1], euler_angles[2], 
                axes='rzxy'  # Important: use 'rzxy' not 'rzyx'
            )
            transform_final = rotation_matrix @ transform_final
            
            # 3. Translation from bbox center
            center = np.array(bbox[0:3])
            transform_final[:3, 3] = center
            
            # 4. Final rotation: rotate -90 degrees around X axis to make scene Y-up
            rotation_matrix = transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
            transform_final = rotation_matrix @ transform_final
            
            # Add to scene
            geometry_name = f"{idx}_{category}@{model_uid}"
            scene.graph.update(frame_to=geometry_name, matrix=transform_final)
            
            if isinstance(mesh, trimesh.Scene):
                # If it's a scene, add all geometries
                for geom_name, mesh_part in mesh.geometry.items():
                    nodes_for_this_geometry = mesh.graph.geometry_nodes.get(geom_name, [])
                    for i, node_name_in_subscene in enumerate(nodes_for_this_geometry):
                        internal_transform, _ = mesh.graph.get(node_name_in_subscene)
                        scene.add_geometry(
                            mesh_part,
                            geom_name=f"{geometry_name}_{geom_name}_{i}",
                            transform=internal_transform,
                            parent_node_name=geometry_name
                        )
            else:
                # Single mesh
                scene.add_geometry(
                    mesh,
                    geom_name=f"{geometry_name}_geom",
                    parent_node_name=geometry_name
                )
            
            loaded_count += 1
            if (idx + 1) % 10 == 0:
                print(f"[compose] Processed {idx + 1}/{len(layout)} objects...")
            
        except Exception as e:
            print(f"[compose] ERROR loading {glb_path}: {e}")
            import traceback
            traceback.print_exc()
            failed_count += 1
            failed_uids.append(model_uid)
            continue
    
    if skipped_ceiling_lights:
        print(f"[compose] Skipped {skipped_ceiling_lights} ceiling light(s)")
    print(f"[compose] Loaded {loaded_count} objects, {failed_count} failed")
    if failed_uids:
        print(f"[compose] Failed model_uids (first 5): {failed_uids[:5]}")
    
    if loaded_count == 0:
        print("[compose] ERROR: No objects loaded!")
        return None
    
    # Add StructureMesh (floor/wall/ceiling) if available
    # Following official compose_scenes.py logic
    structure_mesh_dir = output_dir / 'StructureMesh'
    
    # Try to load individual structure files first (official format)
    floor_loaded = False
    wall_loaded = False
    ceiling_loaded = False
    
    if add_floor:
        try:
            floor_path = structure_mesh_dir / 'floor.glb'
            if floor_path.exists():
                floor = trimesh.load(str(floor_path), force='mesh' if not use_texture else None)
                scene.add_geometry(floor, geom_name="floor")
                print(f"[compose] Added floor from {floor_path}")
                floor_loaded = True
        except Exception as e:
            print(f"[compose] Error adding floor: {e}")
    
    if add_wall:
        try:
            wall_path = structure_mesh_dir / 'wall.glb'
            if wall_path.exists():
                wall = trimesh.load(str(wall_path), force='mesh' if not use_texture else None)
                scene.add_geometry(wall, geom_name="wall")
                print(f"[compose] Added wall from {wall_path}")
                wall_loaded = True
        except Exception as e:
            print(f"[compose] Error adding wall: {e}")
    
    if add_ceiling:
        try:
            ceiling_path = structure_mesh_dir / 'ceiling.glb'
            if ceiling_path.exists():
                ceiling = trimesh.load(str(ceiling_path), force='mesh' if not use_texture else None)
                scene.add_geometry(ceiling, geom_name="ceiling")
                print(f"[compose] Added ceiling from {ceiling_path}")
                ceiling_loaded = True
        except Exception as e:
            print(f"[compose] Error adding ceiling: {e}")
    
    # If individual files not found, try StructureMesh.glb (Gen data format)
    # This handles the case where Gen data has a single StructureMesh.glb file
    struct_path = structure_mesh_dir / 'StructureMesh.glb'
    if struct_path.exists() and (not floor_loaded or not wall_loaded or not ceiling_loaded):
        try:
            # Try loading as Scene first to preserve structure
            struct_mesh = trimesh.load(str(struct_path), force='scene' if not use_texture else None)
            print(f"[compose] Loaded StructureMesh.glb (type: {type(struct_mesh)})")
            
            if isinstance(struct_mesh, trimesh.Scene):
                # If it's a Scene, try to match geometry names to floor/wall/ceiling
                # The StructureMesh.glb might contain floor, wall, ceiling as separate geometries
                print(f"[compose] StructureMesh.glb contains {len(struct_mesh.geometry)} geometries")
                print(f"[compose] Geometry names: {list(struct_mesh.geometry.keys())}")
                
                # First pass: try name matching
                for geom_name, geom in struct_mesh.geometry.items():
                    geom_name_lower = geom_name.lower()
                    if 'floor' in geom_name_lower and add_floor and not floor_loaded:
                        scene.add_geometry(geom, geom_name="floor")
                        print(f"[compose] Added floor from StructureMesh.glb (geometry: {geom_name})")
                        floor_loaded = True
                    elif 'wall' in geom_name_lower and add_wall and not wall_loaded:
                        scene.add_geometry(geom, geom_name="wall")
                        print(f"[compose] Added wall from StructureMesh.glb (geometry: {geom_name})")
                        wall_loaded = True
                    elif 'ceiling' in geom_name_lower and add_ceiling and not ceiling_loaded:
                        scene.add_geometry(geom, geom_name="ceiling")
                        print(f"[compose] Added ceiling from StructureMesh.glb (geometry: {geom_name})")
                        ceiling_loaded = True
                
                # Second pass: analyze bbox positions and dimensions to infer structure type
                if (add_floor and not floor_loaded) or (add_wall and not wall_loaded) or (add_ceiling and not ceiling_loaded):
                    # Collect geometry info with bbox analysis
                    geom_info = []
                    for geom_name, geom in struct_mesh.geometry.items():
                        if geom_name in scene.geometry:
                            continue  # Skip already added geometries
                        
                        bbox = geom.bounding_box
                        center = bbox.centroid
                        extents = bbox.extents  # [width, height, depth] or [x, y, z] extents
                        
                        # Calculate metrics for classification
                        z_min = center[2] - extents[2] / 2  # Bottom z
                        z_max = center[2] + extents[2] / 2  # Top z
                        z_center = center[2]
                        
                        # Aspect ratios to distinguish structure types
                        # Floor/ceiling: large x-y extent, small z extent (horizontal)
                        # Wall: large z extent, smaller x or y extent (vertical)
                        # Note: extents are [x, y, z] in trimesh
                        x, y, z = extents[0], extents[1], extents[2]
                        horizontal_ratio = (x * y) / (z + 1e-6)  # x*y / z
                        vertical_ratio = z / (min(x, y) + 1e-6)  # z / min(x,y)
                        
                        # Check if it's a plane (one dimension is very small)
                        is_horizontal_plane = (y < 0.1) or (z < 0.1)  # y or z is very small -> horizontal plane
                        is_vertical_plane = (x < 0.1)  # x is very small -> vertical plane (wall)
                        
                        geom_info.append({
                            'name': geom_name,
                            'geometry': geom,
                            'z_min': z_min,
                            'z_max': z_max,
                            'z_center': z_center,
                            'horizontal_ratio': horizontal_ratio,
                            'vertical_ratio': vertical_ratio,
                            'extents': extents,
                            'center': center,
                            'is_horizontal_plane': is_horizontal_plane,
                            'is_vertical_plane': is_vertical_plane
                        })
                    
                    # Sort by z position
                    geom_info.sort(key=lambda x: x['z_center'])
                    
                    # Classify based on position and shape
                    # Floor: lowest z, horizontal (large horizontal_ratio)
                    # Ceiling: highest z, horizontal (large horizontal_ratio)
                    # Wall: vertical (large vertical_ratio), middle z
                    
                    print(f"[compose] Analyzing {len(geom_info)} geometries by bbox:")
                    for info in geom_info:
                        print(f"  {info['name']}: z=[{info['z_min']:.2f}, {info['z_max']:.2f}], "
                              f"extents=[{info['extents'][0]:.2f}, {info['extents'][1]:.2f}, {info['extents'][2]:.2f}], "
                              f"h_ratio={info['horizontal_ratio']:.2f}, v_ratio={info['vertical_ratio']:.2f}")
                    
                    # Assign floor (lowest horizontal structure)
                    if add_floor and not floor_loaded and geom_info:
                        # Find structure with lowest z that is horizontal (plane or high horizontal ratio)
                        floor_candidates = [g for g in geom_info if g['is_horizontal_plane'] or g['horizontal_ratio'] > 10]
                        if floor_candidates:
                            floor_candidate = min(floor_candidates, key=lambda x: x['z_min'])
                            scene.add_geometry(floor_candidate['geometry'], geom_name="floor")
                            print(f"[compose] Added floor from StructureMesh.glb (inferred from bbox: {floor_candidate['name']}, z_min={floor_candidate['z_min']:.2f}, is_plane={floor_candidate['is_horizontal_plane']})")
                            floor_loaded = True
                            geom_info.remove(floor_candidate)
                    
                    # Assign ceiling (highest horizontal structure)
                    # Also check for "invisible" in name (often used for ceiling in Gen data)
                    if add_ceiling and not ceiling_loaded and geom_info:
                        # First, try to find by name (invisible often means ceiling)
                        invisible_candidates = [g for g in geom_info if 'invisible' in g['name'].lower() or 'ceiling' in g['name'].lower()]
                        if invisible_candidates:
                            # Choose the highest one
                            ceiling_candidate = max(invisible_candidates, key=lambda x: x['z_max'])
                            scene.add_geometry(ceiling_candidate['geometry'], geom_name="ceiling")
                            print(f"[compose] Added ceiling from StructureMesh.glb (inferred from name: {ceiling_candidate['name']}, z_max={ceiling_candidate['z_max']:.2f})")
                            ceiling_loaded = True
                            geom_info.remove(ceiling_candidate)
                        else:
                            # Fallback: find highest horizontal structure
                            ceiling_candidates = [g for g in geom_info if g['is_horizontal_plane'] or g['horizontal_ratio'] > 10]
                            if ceiling_candidates:
                                ceiling_candidate = max(ceiling_candidates, key=lambda x: x['z_max'])
                                scene.add_geometry(ceiling_candidate['geometry'], geom_name="ceiling")
                                print(f"[compose] Added ceiling from StructureMesh.glb (inferred from bbox: {ceiling_candidate['name']}, z_max={ceiling_candidate['z_max']:.2f}, is_plane={ceiling_candidate['is_horizontal_plane']})")
                                ceiling_loaded = True
                                geom_info.remove(ceiling_candidate)
                    
                    # Assign wall (vertical structures)
                    # Exclude geometries that should be ceiling (even if add_ceiling=False, don't add them as wall)
                    if add_wall and not wall_loaded and geom_info:
                        # Filter out ceiling candidates (by name) from wall candidates
                        ceiling_names = ['invisible', 'ceiling']
                        wall_candidates = [
                            g for g in geom_info 
                            if g['vertical_ratio'] > 2 
                            and not any(name in g['name'].lower() for name in ceiling_names)
                        ]
                        if wall_candidates:
                            # Add all wall candidates
                            for wall_candidate in wall_candidates:
                                scene.add_geometry(wall_candidate['geometry'], geom_name="wall")
                                print(f"[compose] Added wall from StructureMesh.glb (inferred from bbox: {wall_candidate['name']}, v_ratio={wall_candidate['vertical_ratio']:.2f})")
                            wall_loaded = True
                            geom_info = [g for g in geom_info if g not in wall_candidates]
                    
                    # Add remaining geometries as generic structure
                    # But skip ceiling if add_ceiling=False
                    for info in geom_info:
                        # Skip ceiling geometries if add_ceiling=False
                        if not add_ceiling and ('invisible' in info['name'].lower() or 'ceiling' in info['name'].lower()):
                            print(f"[compose] Skipping ceiling geometry (--no-ceiling): {info['name']}")
                            continue
                        if info['name'] not in scene.geometry:
                            scene.add_geometry(info['geometry'], geom_name=f"structure_{info['name']}")
                            print(f"[compose] Added structure geometry: {info['name']}")
            else:
                # Single mesh - this means floor+wall+ceiling are merged into one mesh
                # We cannot separate them, so add the whole mesh
                # This is the limitation of the data format
                if add_floor or add_wall or add_ceiling:
                    scene.add_geometry(struct_mesh, geom_name="structure_mesh")
                    print(f"[compose] Added StructureMesh.glb as combined structure (floor+wall+ceiling merged)")
                    print(f"[compose] NOTE: Cannot separate floor/wall/ceiling from single merged mesh")
        except Exception as e:
            print(f"[compose] Error loading StructureMesh.glb: {e}")
            import traceback
            traceback.print_exc()
    
    # Remove texture if not using texture (AFTER adding structure mesh)
    if not use_texture:
        from trimesh.visual.texture import TextureVisuals
        empty_visual = TextureVisuals()
        for geometry in scene.geometry.values():
            geometry.visual = empty_visual
    
    # Export composed scene as GLB
    glb_path = output_dir / 'composed_scene.glb'
    try:
        trimesh.exchange.export.export_mesh(scene, str(glb_path))
        print(f"[compose] ✓ GLB saved: {glb_path}")
        return str(glb_path)
    except Exception as e:
        print(f"[compose] ERROR exporting GLB: {e}")
        import traceback
        traceback.print_exc()
        return None


def convert_glb_to_usd(glb_path, glb2usd_script):
    """Convert GLB to USD using Blender glb2usd.py."""
    if not os.path.exists(glb_path):
        print(f"[glb2usd] GLB not found: {glb_path}")
        return None
    
    output_dir = os.path.dirname(glb_path)
    usd_path = os.path.join(output_dir, 'composed_scene.usd')
    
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
        if result.stdout:
            print(f"[glb2usd] Output: {result.stdout[-500:]}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Compose InternScenes-Gen scene from layout.json and convert to USD',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--scene-name', required=True,
                        help='Scene name (e.g., "livingroom/5000" or "bedroom/5000")')
    parser.add_argument('--layout-info-root', required=True,
                        help='Path to InternScenes_Gen/Layout_info directory')
    parser.add_argument('--asset-library-root', required=True,
                        help='Path to InternScenes_Gen/Asset_Library directory')
    parser.add_argument('--glb2usd-script', required=True,
                        help='Path to Blender glb2usd.py script')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory root (default: auto-detect from layout-info-root)')
    parser.add_argument('--no-texture', action='store_true',
                        help='Disable texture loading (default: use texture)')
    parser.add_argument('--no-structure', action='store_true',
                        help='Skip all structure (floor/wall/ceiling) - shortcut for --no-floor --no-wall --no-ceiling')
    parser.add_argument('--no-floor', action='store_true',
                        help='Skip floor')
    parser.add_argument('--no-wall', action='store_true',
                        help='Skip wall')
    parser.add_argument('--no-ceiling', action='store_true',
                        help='Skip ceiling')
    
    args = parser.parse_args()
    
    # Find layout.json
    layout_path = Path(args.layout_info_root) / args.scene_name / 'layout.json'
    if not layout_path.exists():
        print(f"[ERROR] Layout file not found: {layout_path}")
        return 1
    
    # Determine output directory
    # Default: /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted
    if args.output_dir:
        output_root = Path(args.output_dir)
    else:
        # Auto-detect: if layout-info-root is InternScenes_Gen/Layout_info,
        # output should be InternScenes_Gen/Converted
        layout_root = Path(args.layout_info_root)
        if 'InternScenes_Gen' in str(layout_root):
            # Replace Layout_info with Converted
            output_root = layout_root.parent / 'Converted'
        else:
            # Fallback to ./output
            output_root = Path('./output')
    
    # Create output directory with same structure as Layout_info
    # e.g., Converted/livingroom/5000/
    scene_output_dir = output_root / args.scene_name
    
    # Determine structure flags
    if args.no_structure:
        add_floor = False
        add_wall = False
        add_ceiling = False
    else:
        add_floor = not args.no_floor
        add_wall = not args.no_wall
        add_ceiling = not args.no_ceiling
    
    print(f"[INFO] Layout file: {layout_path}")
    print(f"[INFO] Asset library: {args.asset_library_root}")
    print(f"[INFO] Output directory: {scene_output_dir}")
    print(f"[INFO] Texture: {not args.no_texture}")
    print(f"[INFO] Structure: floor={add_floor}, wall={add_wall}, ceiling={add_ceiling}")
    
    # When ceiling is removed, also exclude ceiling-mounted lights (pendant/ceiling lights) so they do not float in the scene
    exclude_ceiling_lights = not add_ceiling

    # Compose GLB scene
    glb_path = compose_scene_from_layout(
        layout_path,
        args.asset_library_root,
        scene_output_dir,
        args.layout_info_root,
        args.scene_name,
        use_texture=not args.no_texture,
        add_floor=add_floor,
        add_wall=add_wall,
        add_ceiling=add_ceiling,
        exclude_ceiling_lights=exclude_ceiling_lights,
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
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
