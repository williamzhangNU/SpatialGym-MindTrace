"""
Step 1: Explore USD scene objects and structure.

This script loads an HSSD scene and explores:
1. What objects/prims are in the scene
2. Their hierarchy and structure
3. Their properties (position, rotation, type, etc.)
4. Which objects might be manipulatable (doors, chairs, etc.)
"""

import json
import os
from typing import Dict, List, Optional

from isaacsim import SimulationApp


def get_default_usd_path() -> str:
    """Return default USD path (HSSD scene for backward compatibility)."""
    scene_id = "102343992"
    base_dir = "/home/user/jingwen/Data/scene_assets/hssd-scenes/converted"
    usd_path = os.path.join(base_dir, scene_id, f"{scene_id}.usd")
    return usd_path


def get_prim_type(prim) -> str:
    """Get a human-readable type name for a prim."""
    from pxr import UsdGeom
    
    if prim.IsA(UsdGeom.Mesh):
        return "Mesh"
    elif prim.IsA(UsdGeom.Xform):
        return "Xform"
    elif prim.IsA(UsdGeom.Camera):
        return "Camera"
    elif prim.IsA(UsdGeom.Light):
        return "Light"
    else:
        return prim.GetTypeName()


def get_transform_info(prim) -> Dict:
    """Get transform information for a prim."""
    from pxr import UsdGeom
    
    info = {
        "has_translate": False,
        "has_rotate": False,
        "has_scale": False,
        "translate": None,
        "rotate": None,
        "scale": None,
    }
    
    try:
        xformable = UsdGeom.Xformable(prim)
        if xformable:
            # Check for translate
            try:
                translate_attr = prim.GetAttribute("xformOp:translate")
                if translate_attr and translate_attr.IsValid():
                    val = translate_attr.Get()
                    if val is not None:
                        info["has_translate"] = True
                        info["translate"] = val
            except Exception:
                pass
            
            # Check for rotate
            try:
                rotate_attr = prim.GetAttribute("xformOp:rotateXYZ")
                if not rotate_attr or not rotate_attr.IsValid():
                    rotate_attr = prim.GetAttribute("xformOp:orient")
                if rotate_attr and rotate_attr.IsValid():
                    val = rotate_attr.Get()
                    if val is not None:
                        info["has_rotate"] = True
                        info["rotate"] = val
            except Exception:
                pass
            
            # Check for scale
            try:
                scale_attr = prim.GetAttribute("xformOp:scale")
                if scale_attr and scale_attr.IsValid():
                    val = scale_attr.Get()
                    if val is not None:
                        info["has_scale"] = True
                        info["scale"] = val
            except Exception:
                pass
    except Exception:
        pass
    
    return info


def is_potentially_manipulatable(prim) -> bool:
    """Check if a prim might be manipulatable (door, chair, movable object, etc.)."""
    from pxr import UsdPhysics
    
    prim_name = prim.GetName().lower()
    prim_path = str(prim.GetPath()).lower()
    
    # Keywords that suggest manipulatable objects
    keywords = [
        "door", "chair", "table", "cabinet", "drawer", "window",
        "box", "container", "furniture", "prop", "object",
        "movable", "interactive", "hinge", "handle"
    ]
    
    for keyword in keywords:
        if keyword in prim_name or keyword in prim_path:
            return True
    
    # Check if it has physics (collision or rigid body)
    if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):
        return True
    
    return False


def get_articulation_info(prim) -> Dict:
    """Get articulation/joint information for a prim (for doors, drawers, etc.)."""
    from pxr import UsdPhysics, PhysxSchema
    
    info = {
        "has_articulation": False,
        "has_joint": False,
        "joint_type": None,
        "joint_path": None,
    }
    
    try:
        # Check if prim is part of an articulation
        # Articulations are typically defined at a parent level
        current = prim
        for _ in range(5):  # Check up to 5 levels up
            if current.HasAPI(PhysxSchema.PhysxArticulationAPI):
                info["has_articulation"] = True
                break
            if not current.GetParent().IsValid():
                break
            current = current.GetParent()
        
        # Check if prim has a joint (revolute for doors, prismatic for drawers)
        if prim.IsA(UsdPhysics.Joint):
            info["has_joint"] = True
            joint = UsdPhysics.Joint(prim)
            # Try to determine joint type
            if joint.GetTypeAttr().IsValid():
                joint_type = joint.GetTypeAttr().Get()
                info["joint_type"] = str(joint_type) if joint_type else None
            info["joint_path"] = str(prim.GetPath())
        
        # Check if prim is connected to a joint (child of joint)
        parent = prim.GetParent()
        if parent.IsValid() and parent.IsA(UsdPhysics.Joint):
            info["has_joint"] = True
            joint = UsdPhysics.Joint(parent)
            if joint.GetTypeAttr().IsValid():
                joint_type = joint.GetTypeAttr().Get()
                info["joint_type"] = str(joint_type) if joint_type else None
            info["joint_path"] = str(parent.GetPath())
            
    except Exception:
        # If there's any error, just return default info
        pass
    
    return info


def _get_prim_info(prim) -> Optional[Dict]:
    """Get information for a single prim."""
    try:
        if not prim.IsValid():
            return None
        
        # Calculate depth from path
        path_str = str(prim.GetPath())
        depth = path_str.count("/") - 1  # Subtract 1 for root "/"
        
        prim_info = {
            "path": path_str,
            "name": prim.GetName(),
            "type": get_prim_type(prim),
            "depth": depth,
            "is_manipulatable": is_potentially_manipulatable(prim),
            "transform": get_transform_info(prim),
            "has_physics": False,
            "children_count": 0,
            "semantic_labels": {},
            "articulation": get_articulation_info(prim),
        }
        
        # Check for physics
        from pxr import UsdPhysics
        try:
            prim_info["has_physics"] = prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI)
        except Exception:
            prim_info["has_physics"] = False
        
        # Get children count safely
        try:
            prim_info["children_count"] = len(prim.GetChildren())
        except Exception:
            prim_info["children_count"] = 0
        
        # Get semantic labels (if available)
        try:
            from isaacsim.core.utils.semantics import get_labels
            labels = get_labels(prim)
            if labels:
                prim_info["semantic_labels"] = labels
        except Exception:
            # Semantics API might not be available or prim has no labels
            pass
        
        return prim_info
    
    except Exception as e:
        # Skip this prim if there's an error
        return None


def _convert_to_json_serializable(obj):
    """Convert USD types (Vec3d, Quatd, etc.) to JSON-serializable Python types."""
    from pxr import Gf
    
    if obj is None:
        return None
    elif isinstance(obj, (Gf.Vec3d, Gf.Vec3f)):
        return [float(obj[0]), float(obj[1]), float(obj[2])]
    elif isinstance(obj, (Gf.Vec2d, Gf.Vec2f)):
        return [float(obj[0]), float(obj[1])]
    elif isinstance(obj, Gf.Quatd):
        return [float(obj.GetReal()), float(obj.GetImaginary()[0]), 
                float(obj.GetImaginary()[1]), float(obj.GetImaginary()[2])]
    elif isinstance(obj, (list, tuple)):
        return [_convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: _convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (int, float, str, bool)):
        return obj
    else:
        # Try to convert to string if it's a known type
        try:
            return str(obj)
        except Exception:
            return None


def save_metadata_to_json(
    prims: List[Dict],
    output_path: str,
    scene_id: Optional[str] = None,
    scene_path: Optional[str] = None,
) -> None:
    """
    Save prim metadata to a JSON file for easy inspection and manipulation task planning.
    
    Args:
        prims: List of prim information dictionaries
        output_path: Path to save JSON file
        scene_id: Scene ID (for metadata)
        scene_path: Scene path (for metadata)
    """
    # Create output directory if needed
    output_dir = os.path.dirname(output_path)
    if output_dir:
        try:
            os.makedirs(output_dir, mode=0o755, exist_ok=True)
            # Try to set permissions, but don't fail if we can't
            try:
                os.chmod(output_dir, 0o755)
            except (PermissionError, OSError):
                # If we can't chmod, that's okay - directory exists and we can try to write
                pass
        except PermissionError as e:
            print(f"WARNING: Could not create output directory {output_dir}: {e}")
            print(f"  You may need to fix permissions manually:")
            print(f"  sudo chown -R user:users {output_dir}")
            print(f"  chmod -R 755 {output_dir}")
            raise
    
    # Prepare metadata
    manipulatable = [p for p in prims if p.get("is_manipulatable", False)]
    
    metadata = {
        "scene_info": {
            "scene_id": scene_id,
            "scene_path": scene_path,
        },
        "summary": {
            "total_prims": len(prims),
            "manipulatable_count": len(manipulatable),
            "physics_enabled_count": sum(1 for p in prims if p.get("has_physics", False)),
            "prims_with_semantics": sum(1 for p in prims if p.get("semantic_labels", {})),
            "articulated_count": sum(1 for p in prims if p.get("articulation", {}).get("has_joint", False)),
        },
        "manipulatable_objects": [
            {
                "path": p["path"],
                "name": p["name"],
                "type": p["type"],
                "position": _convert_to_json_serializable(p["transform"].get("translate")),
                "rotation": _convert_to_json_serializable(p["transform"].get("rotate")),
                "has_physics": p.get("has_physics", False),
                "semantic_labels": _convert_to_json_serializable(p.get("semantic_labels", {})),
                "children_count": p.get("children_count", 0),
                "articulation": _convert_to_json_serializable(p.get("articulation", {})),
            }
            for p in manipulatable
        ],
        "articulated_objects": [
            {
                "path": p["path"],
                "name": p["name"],
                "type": p["type"],
                "joint_type": p.get("articulation", {}).get("joint_type"),
                "joint_path": p.get("articulation", {}).get("joint_path"),
                "position": _convert_to_json_serializable(p["transform"].get("translate")),
            }
            for p in prims if p.get("articulation", {}).get("has_joint", False)
        ],
    }
    
    # Convert all metadata to JSON-serializable format
    metadata = _convert_to_json_serializable(metadata)
    
    # Save to JSON
    print(f"DEBUG: Attempting to save metadata to {output_path}")
    try:
        print(f"DEBUG: Opening file for writing...")
        with open(output_path, "w", encoding="utf-8") as f:
            print(f"DEBUG: Writing JSON data (this may take a moment for large files)...")
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"DEBUG: Setting file permissions...")
        # Set permissions
        os.chmod(output_path, 0o644)
        print(f"✓ Metadata saved to: {output_path}")
        print(f"  Total prims: {len(prims)}")
        print(f"  Manipulatable objects: {len(metadata['manipulatable_objects'])}")
        print(f"  Prims with semantics: {metadata['summary']['prims_with_semantics']}")
    except Exception as e:
        print(f"ERROR: Failed to save metadata to {output_path}: {e}")
        import traceback
        traceback.print_exc()
        raise  # Re-raise to see the error


def explore_scene_objects(
    usd_path: Optional[str] = None,
    headless: bool = False,
    max_depth: int = 5,
    save_metadata: bool = True,
    metadata_output_path: Optional[str] = None,
) -> List[Dict]:
    """
    Explore USD scene objects and return information about all prims.
    
    This function is dataset-agnostic and works with any USD/USDA scene file.
    
    Args:
        usd_path: Path to USD/USDA scene file. If None, uses default HSSD scene.
                  Supports both local paths and Isaac Sim internal paths (e.g., /Isaac/...).
        headless: Run in headless mode
        max_depth: Maximum depth to traverse the prim hierarchy (currently unused, traverses all)
        save_metadata: Whether to save metadata to JSON file
        metadata_output_path: Path to save metadata JSON (auto-generated if None)
    
    Returns:
        List of dictionaries containing prim information
    """
    # Determine scene path
    if usd_path is None:
        usd_path = get_default_usd_path()
    
    # Check if it's a remote path (Isaac Sim internal path)
    is_remote = isinstance(usd_path, str) and (
        usd_path.startswith("/Isaac/") or usd_path.startswith("omniverse://")
    )
    
    # Create simulation app
    simulation_app = SimulationApp({"headless": headless})
    
    try:
        # Import Isaac Sim modules AFTER SimulationApp is created
        from omni.isaac.core.utils.stage import open_stage, get_current_stage
        from pxr import Usd
        from isaacsim.storage.native import get_assets_root_path
        
        print("=" * 80)
        print("USD Scene Object Explorer")
        print("=" * 80)
        print(f"Loading scene: {usd_path}")
        
        # Resolve USD path:
        # - For /Isaac/... URLs: prefix with assets root path (Nucleus location)
        # - For local files: use absolute filesystem path
        if is_remote and usd_path.startswith("/Isaac/"):
            assets_root = get_assets_root_path()
            if not assets_root:
                print("ERROR: Could not resolve assets root path for Isaac Sim environments.")
                return []
            stage_path = assets_root + usd_path
        else:
            stage_path = os.path.abspath(usd_path)
        
        # Only check existence for local files (remote paths are validated by open_stage)
        if not is_remote and not os.path.exists(stage_path):
            print(f"ERROR: Scene file does not exist on local filesystem: {stage_path}")
            return []
        
        if not open_stage(stage_path):
            print(f"ERROR: Failed to open stage: {stage_path}")
            return []
        
        # Warmup simulation
        print("✓ Stage opened. Warming up simulation...")
        for i in range(60):
            simulation_app.update()
            if i % 20 == 0:
                print(f"  Frame {i}/60")
        
        # Get current stage
        stage = get_current_stage()
        if stage is None:
            print("ERROR: Failed to get current stage")
            return []
        
        print(f"✓ Scene loaded successfully")
        print()
        
        print("Exploring scene structure...")
        print()
        
        # Collect all prims using Usd.PrimRange (like in tutorials)
        all_prims = []
        try:
            print("Starting prim exploration...")
            from pxr import Usd
            
            # Use stage.Traverse() to traverse all prims recursively
            # Traverse() should visit all prims in the stage, including all descendants
            root_prim = stage.GetPseudoRoot()
            print(f"  Root prim: {root_prim.GetPath()}")
            
            # Method: Use stage.Traverse() which recursively visits all prims
            for prim in stage.Traverse():
                if prim.IsValid():
                    prim_info = _get_prim_info(prim)
                    if prim_info:
                        all_prims.append(prim_info)
                        if len(all_prims) % 100 == 0:
                            print(f"  Explored {len(all_prims)} prims...")
            
            print(f"✓ Collected {len(all_prims)} prims")
            
            # Verify: Check if we got all children of /root/floorplan/furniture
            furniture_prim = stage.GetPrimAtPath("/root/floorplan/furniture")
            if furniture_prim.IsValid():
                furniture_children_count = len(furniture_prim.GetChildren())
                furniture_in_all_prims = sum(1 for p in all_prims if p["path"].startswith("/root/floorplan/furniture/"))
                print(f"  Verification: /root/floorplan/furniture has {furniture_children_count} direct children")
                print(f"  Found {furniture_in_all_prims} prims under /root/floorplan/furniture in total")
        except Exception as e:
            print(f"ERROR: Exception during exploration: {e}")
            import traceback
            traceback.print_exc()
            return []
        
        # Print summary
        print("=" * 80)
        print("SCENE SUMMARY")
        print("=" * 80)
        print(f"Total prims found: {len(all_prims)}")
        print()
        
        # Group by type
        type_counts = {}
        for prim_info in all_prims:
            prim_type = prim_info["type"]
            type_counts[prim_type] = type_counts.get(prim_type, 0) + 1
        
        print("Prim types:")
        for prim_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            print(f"  {prim_type}: {count}")
        print()
        
        # Find potentially manipulatable objects
        manipulatable = [p for p in all_prims if p["is_manipulatable"]]
        print(f"Potentially manipulatable objects: {len(manipulatable)}")
        if manipulatable:
            print("\nTop manipulatable candidates:")
            for prim_info in manipulatable[:20]:  # Show first 20
                print(f"  - {prim_info['path']} ({prim_info['type']})")
                if prim_info["transform"]["has_translate"]:
                    print(f"    Position: {prim_info['transform']['translate']}")
        print()
        
        # Find prims with physics
        physics_prims = [p for p in all_prims if p["has_physics"]]
        print(f"Prims with physics: {len(physics_prims)}")
        if physics_prims:
            print("\nTop physics-enabled prims:")
            for prim_info in physics_prims[:10]:  # Show first 10
                print(f"  - {prim_info['path']} ({prim_info['type']})")
        print()
        
        # Print detailed info for a few interesting prims
        print("=" * 80)
        print("DETAILED PRIM INFORMATION (Sample)")
        print("=" * 80)
        for prim_info in all_prims[:10]:  # Show first 10
            print(f"\nPath: {prim_info['path']}")
            print(f"  Type: {prim_info['type']}")
            print(f"  Depth: {prim_info['depth']}")
            print(f"  Children: {prim_info['children_count']}")
            print(f"  Manipulatable: {prim_info['is_manipulatable']}")
            print(f"  Has Physics: {prim_info['has_physics']}")
            if prim_info["transform"]["has_translate"]:
                print(f"  Position: {prim_info['transform']['translate']}")
            if prim_info["transform"]["has_rotate"]:
                print(f"  Rotation: {prim_info['transform']['rotate']}")
        
        print("\n" + "=" * 80)
        print("Exploration complete!")
        print("=" * 80)
        
        # Save metadata to JSON if requested (BEFORE GUI loop)
        print(f"\nDEBUG: save_metadata = {save_metadata}, all_prims count = {len(all_prims)}")
        if save_metadata:
            print("DEBUG: Entering save_metadata block")
            try:
                if metadata_output_path is None:
                    print("DEBUG: metadata_output_path is None, generating default path")
                    # Default output path
                    base_dir = "/home/user/jingwen/SpatialGym/Navigation/manipulation_test/output/metadata"
                    # Create directory if it doesn't exist (don't try to chmod parent dirs)
                    os.makedirs(base_dir, mode=0o755, exist_ok=True)
                    # Only chmod the output directory itself (not parent dirs)
                    try:
                        os.chmod(base_dir, 0o755)
                    except PermissionError:
                        # If we can't chmod, that's okay - directory exists and we can try to write
                        pass
                    # Generate filename from usd_path
                    if usd_path:
                        # Extract scene name from path
                        scene_name = os.path.splitext(os.path.basename(usd_path))[0]
                        # Sanitize filename (remove special chars)
                        scene_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in scene_name)
                        metadata_output_path = os.path.join(base_dir, f"scene_metadata_{scene_name}.json")
                    else:
                        metadata_output_path = os.path.join(base_dir, "scene_metadata.json")
                    print(f"DEBUG: Generated metadata_output_path = {metadata_output_path}")
                
                print("\n" + "=" * 80)
                print("Saving metadata to JSON...")
                print("=" * 80)
                print(f"DEBUG: About to call save_metadata_to_json with {len(all_prims)} prims")
                # Extract scene_id from path for metadata
                scene_id = os.path.splitext(os.path.basename(usd_path))[0] if usd_path else None
                save_metadata_to_json(all_prims, metadata_output_path, scene_id, usd_path)
                print("DEBUG: save_metadata_to_json completed")
            except Exception as e:
                print(f"ERROR in save_metadata block: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("DEBUG: save_metadata is False, skipping save")
        
        # Keep GUI open if not headless
        if not headless:
            print("\nGUI window is open. Close it when done exploring.")
            print("Press Ctrl+C to exit.")
            try:
                while True:
                    simulation_app.update()
            except KeyboardInterrupt:
                pass
        
        return all_prims
        
    finally:
        simulation_app.close()
