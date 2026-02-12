"""
Basic object manipulation: move objects using relative actions.

This script:
1. Loads an object from the scene
2. Reads its current world position and rotation
3. Applies relative manipulation actions (move right, rotate, etc.)
4. Renders before/after images to visualize the change
"""

import os
from typing import List, Optional

from isaacsim import SimulationApp

from .manipulation_actions import ManipulationActionDict, ManipulationActionExecutor
from .object_controller import ObjectController, ObjectPose
from .camera_planner import select_best_camera_pose, compute_camera_orientation


def apply_manipulation_action(
    prim_path: str,
    action: ManipulationActionDict,
    usd_path: Optional[str] = None,
    headless: bool = False,
    output_dir: Optional[str] = None,
) -> bool:
    """
    Apply a relative manipulation action to an object.
    
    Args:
        prim_path: USD path to the prim to manipulate
        action: Manipulation action dictionary (e.g., {"type": "MOVE_RIGHT", "distance": 0.5})
        usd_path: Path to USD scene file. If None, uses default InteriorAgent scene.
        headless: Run in headless mode
        output_dir: Directory to save before/after images. If None, uses default.
    
    Returns:
        True if manipulation succeeded, False otherwise
    """
    # Default InteriorAgent scene
    if usd_path is None:
        usd_path = "/home/user/jingwen/Data/scene_assets/interioragent-scenes/kujiale_0021/kujiale_0021.usda"
    
    # Default output directory
    if output_dir is None:
        output_dir = "/home/user/jingwen/SpatialGym/Navigation/manipulation_test/output/manipulations/movable"
    
    # Create directory with proper permissions
    os.makedirs(output_dir, mode=0o755, exist_ok=True)
    try:
        os.chmod(output_dir, 0o755)
    except (PermissionError, OSError):
        pass  # Best effort, continue anyway
    
    simulation_app = SimulationApp({"headless": headless})
    
    try:
        # Import Isaac Sim modules AFTER SimulationApp is created
        from omni.isaac.core.utils.stage import open_stage, get_current_stage
        from pxr import UsdGeom, Gf
        import omni.replicator.core as rep
        import omni.usd
        
        print("=" * 80)
        print("Basic Object Manipulation Test")
        print("=" * 80)
        print(f"Scene: {usd_path}")
        print(f"Target object: {prim_path}")
        print(f"Action: {action}")
        print()
        
        # Load scene
        abs_path = os.path.abspath(usd_path)
        if not os.path.exists(abs_path):
            print(f"ERROR: Scene file not found: {abs_path}")
            return False
        
        if not open_stage(abs_path):
            print("ERROR: Failed to open stage")
            return False
        
        # Warmup
        print("✓ Stage opened. Warming up simulation...")
        for i in range(60):
            simulation_app.update()
            if i % 20 == 0:
                print(f"  Frame {i}/60")
        
        stage = get_current_stage()
        if stage is None:
            print("ERROR: Failed to get current stage")
            return False
        
        # Find the prim
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            print(f"ERROR: Prim not found: {prim_path}")
            return False
        
        print(f"✓ Found prim: {prim_path}")
        
        # Check parent prim
        parent_prim = prim.GetParent()
        if parent_prim.IsValid():
            print(f"  Parent prim: {parent_prim.GetPath()}")
            parent_world_matrix = omni.usd.get_world_transform_matrix(parent_prim)
            parent_rot = parent_world_matrix.ExtractRotation()
            if parent_rot.GetAngle() > 0.001:  # If rotation angle > 0.001 rad
                print(f"  Warning: Parent has rotation! This may affect local rotation.")
        
        # Get current transform
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            print(f"ERROR: Prim is not transformable: {prim_path}")
            return False
        
        # Check existing transform ops
        existing_ops = xformable.GetOrderedXformOps()
        print(f"  Existing transform ops: {[op.GetOpType() for op in existing_ops]}")
        
        # Get current world position and rotation
        world_matrix = omni.usd.get_world_transform_matrix(prim)
        current_world_pos = world_matrix.ExtractTranslation()
        
        # Calculate object bounding box size and center to adjust camera distance and position
        object_size = 0.5  # Default size for small objects
        object_center = current_world_pos  # Default to world position if bbox fails
        try:
            from pxr import UsdGeom, Usd, Gf
            bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), includedPurposes=[UsdGeom.Tokens.default_])
            bbox = bbox_cache.ComputeWorldBound(prim)
            bbox_range = bbox.GetRange()
            # Check if range is valid by comparing individual components
            min_vec = bbox_range.GetMin()
            max_vec = bbox_range.GetMax()
            if min_vec[0] < max_vec[0] and min_vec[1] < max_vec[1] and min_vec[2] < max_vec[2]:
                # Get the diagonal size of the bounding box
                size_vec = bbox_range.GetSize()
                object_size = max(size_vec[0], size_vec[1], size_vec[2])  # Use max dimension
                # Get the center of the bounding box (this is the actual center of the object)
                object_center = bbox_range.GetMidpoint()
                if object_size > 0:
                    print(f"  Object bounding box size: {object_size:.2f}m")
                    print(f"  Object center (from bbox): ({object_center[0]:.2f}, {object_center[1]:.2f}, {object_center[2]:.2f})")
                    print(f"  Object base (world pos): ({current_world_pos[0]:.2f}, {current_world_pos[1]:.2f}, {current_world_pos[2]:.2f})")
                else:
                    object_size = 0.5  # Fallback if size is invalid
                    object_center = current_world_pos
        except Exception as e:
            print(f"  Warning: Could not compute bounding box: {e}")
            object_size = 0.5  # Default size for small objects
            object_center = current_world_pos
        
        # Get current rotation from prim attributes (prefer rotateXYZ, fallback to orient)
        from math import degrees
        current_rx, current_ry, current_rz = 0.0, 0.0, 0.0
        
        rotate_attr = prim.GetAttribute("xformOp:rotateXYZ")
        if rotate_attr and rotate_attr.IsValid():
            rot_val = rotate_attr.Get()
            if rot_val:
                # rotateXYZ is in DEGREES in USD (from Tutorials: Gf.Vec3d(0, 0, rand_z_rot) where rand_z_rot is in degrees)
                current_rx = float(rot_val[0])
                current_ry = float(rot_val[1])
                current_rz = float(rot_val[2])
        else:
            # Try orient (quaternion) - convert to Euler angles via Gf.Rotation
            orient_attr = prim.GetAttribute("xformOp:orient")
            if orient_attr and orient_attr.IsValid():
                quat_val = orient_attr.Get()
                if quat_val:
                    # Create Gf.Rotation from quaternion, then extract Euler angles
                    from pxr import Gf
                    # quat_val is already a Gf.Quat (Quatf or Quatd), create Rotation from it
                    rotation = Gf.Rotation(quat_val)
                    # Decompose rotation into Euler angles (XYZ order)
                    # Decompose returns a tuple of (axis1_angle, axis2_angle, axis3_angle) in radians
                    euler_rad = rotation.Decompose(Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
                    current_rx = degrees(euler_rad[0])
                    current_ry = degrees(euler_rad[1])
                    current_rz = degrees(euler_rad[2])
                else:
                    # If no rotation attribute, rotation is (0, 0, 0)
                    current_rx, current_ry, current_rz = 0.0, 0.0, 0.0
            else:
                # If no rotation attribute, rotation is (0, 0, 0)
                current_rx, current_ry, current_rz = 0.0, 0.0, 0.0
        
        print(f"  Current world position: ({current_world_pos[0]:.2f}, {current_world_pos[1]:.2f}, {current_world_pos[2]:.2f})")
        print(f"  Current rotation: ({current_rx:.1f}°, {current_ry:.1f}°, {current_rz:.1f}°)")
        
        # Create ObjectController with current pose
        current_pose = ObjectPose(
            x=current_world_pos[0],
            y=current_world_pos[1],
            z=current_world_pos[2],
            rx=current_rx,
            ry=current_ry,
            rz=current_rz,
        )
        controller = ObjectController(current_pose)
        
        # Create camera for rendering
        camera_path = "/World/ManipulationCamera"
        camera_prim = stage.DefinePrim(camera_path, "Camera")
        camera = UsdGeom.Camera(camera_prim)
        
        # Use intelligent camera planning (considering room boundaries and occlusion)
        # Try to find rooms.json in the same directory as the USD file
        rooms_json_path = None
        if usd_path:
            usd_dir = os.path.dirname(usd_path)
            rooms_json_path = os.path.join(usd_dir, "rooms.json")
            if not os.path.exists(rooms_json_path):
                rooms_json_path = None
        
        # Adjust camera distance based on object size
        # Small objects (bowl): ~0.1-0.3m -> distance 1.5-2.0m
        # Medium objects (chair): ~0.5-1.0m -> distance 2.5-3.5m
        # Large objects: >1.0m -> distance 4.0m+
        if object_size < 0.3:
            prefer_distance = 1.5 + object_size * 1.5  # 0.3m -> 1.95m
        elif object_size < 1.0:
            prefer_distance = 2.0 + object_size * 1.5  # 0.5m -> 2.75m, 1.0m -> 3.5m
        else:
            prefer_distance = 3.5 + object_size * 0.5  # 1.5m -> 4.25m
        
        print(f"\nPlanning camera position for object...")
        print(f"  Object base: ({current_world_pos[0]:.2f}, {current_world_pos[1]:.2f}, {current_world_pos[2]:.2f})")
        print(f"  Object center: ({object_center[0]:.2f}, {object_center[1]:.2f}, {object_center[2]:.2f})")
        print(f"  Object size: {object_size:.2f}m, preferred camera distance: {prefer_distance:.2f}m")
        # Use object center (not base position) for camera positioning
        cam_pos, cam_orient = select_best_camera_pose(
            object_center,  # Use center instead of base position
            rooms_json_path=rooms_json_path,
            stage=stage,
            prefer_distance=prefer_distance,
            object_size=object_size
        )
        print(f"  Selected camera position: ({cam_pos[0]:.2f}, {cam_pos[1]:.2f}, {cam_pos[2]:.2f})")
        
        # Set camera transform
        cam_xform = UsdGeom.Xformable(camera_prim)
        if not camera_prim.GetAttribute("xformOp:translate"):
            cam_xform.AddTranslateOp()
        camera_prim.GetAttribute("xformOp:translate").Set(cam_pos)
        
        if not camera_prim.GetAttribute("xformOp:orient"):
            cam_xform.AddOrientOp()
        camera_prim.GetAttribute("xformOp:orient").Set(cam_orient)
        
        # Extract object name from prim path for filename
        object_name = prim.GetName() or "object"
        # Create output directory for this object
        object_output_dir = os.path.join(output_dir, object_name)
        os.makedirs(object_output_dir, mode=0o755, exist_ok=True)
        
        # Render BEFORE image (at original position)
        print("\nRendering BEFORE image (original position)...")
        print(f"  Object position: ({current_world_pos[0]:.2f}, {current_world_pos[1]:.2f}, {current_world_pos[2]:.2f})")
        print(f"  Camera position: ({cam_pos[0]:.2f}, {cam_pos[1]:.2f}, {cam_pos[2]:.2f})")
        
        # Create render product and writer for BEFORE image
        # IMPORTANT: Use a unique output directory for BEFORE to avoid conflicts
        before_output_dir = os.path.join(object_output_dir, "temp_before")
        os.makedirs(before_output_dir, mode=0o755, exist_ok=True)
        try:
            os.chmod(before_output_dir, 0o755)
            # Also ensure parent directory has write permission
            os.chmod(object_output_dir, 0o755)
        except (PermissionError, OSError):
            pass  # Best effort
        
        render_product = rep.create.render_product(camera_path, (640, 480))
        writer_before = rep.WriterRegistry.get("BasicWriter")
        writer_before.initialize(output_dir=before_output_dir, rgb=True)
        writer_before.attach([render_product])
        
        # Wait for render to complete
        for _ in range(10):
            simulation_app.update()
        
        rep.orchestrator.step()
        rep.orchestrator.wait_until_complete()
        
        # Detach writer to ensure BEFORE image is saved
        writer_before.detach()
        
        # Wait a bit more to ensure file is written
        for _ in range(10):
            simulation_app.update()
        
        # Move BEFORE image to final location
        import glob
        before_files = glob.glob(os.path.join(before_output_dir, "rgb_*.png"))
        if before_files:
            before_file = sorted(before_files)[0]
            final_before = os.path.join(object_output_dir, f"{object_name}_before.png")
            if os.path.exists(before_file):
                import shutil
                shutil.move(before_file, final_before)
                print(f"  Saved BEFORE image: {os.path.basename(final_before)}")
            # Clean up temp directory
            try:
                os.rmdir(before_output_dir)
            except:
                pass
        
        # Apply manipulation action (AFTER taking BEFORE image)
        print(f"\nApplying action: {action['type']}...")
        ManipulationActionExecutor.apply(controller, action)
        
        # Get new pose from controller
        new_pose = controller.pose
        print(f"  New world position: ({new_pose.x:.2f}, {new_pose.y:.2f}, {new_pose.z:.2f})")
        print(f"  New rotation: ({new_pose.rx:.1f}°, {new_pose.ry:.1f}°, {new_pose.rz:.1f}°)")
        
        # Convert new world position to local position (for setting transform)
        parent_prim = prim.GetParent()
        if parent_prim.IsValid():
            parent_world_matrix = omni.usd.get_world_transform_matrix(parent_prim)
            parent_world_matrix_inv = parent_world_matrix.GetInverse()
            
            # Transform world position to local position
            # Transform() accepts Vec3d, not Vec4d
            target_world_pos = Gf.Vec3d(new_pose.x, new_pose.y, new_pose.z)
            local_pos = parent_world_matrix_inv.Transform(target_world_pos)
        else:
            local_pos = Gf.Vec3d(new_pose.x, new_pose.y, new_pose.z)
        
        # Set new position
        if not prim.GetAttribute("xformOp:translate"):
            xformable.AddTranslateOp()
        prim.GetAttribute("xformOp:translate").Set(local_pos)
        
        # Set new rotation - IMPORTANT: USD xformOp:rotateXYZ uses DEGREES, not radians!
        # From Tutorials: pallet_prim.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3d(0, 0, rand_z_rot))
        # where rand_z_rot is in degrees!
        
        # Simply ensure rotateXYZ op exists and set it (don't clear transform ops - that breaks things!)
        if not prim.GetAttribute("xformOp:rotateXYZ"):
            xformable.AddRotateXYZOp()
        
        rotate_attr = prim.GetAttribute("xformOp:rotateXYZ")
        if rotate_attr:
            # USD xformOp:rotateXYZ uses DEGREES, not radians!
            rot_deg = Gf.Vec3d(
                new_pose.rx,
                new_pose.ry,
                new_pose.rz
            )
            rotate_attr.Set(rot_deg)
            
            # Verify it was set correctly (already in degrees, no conversion needed)
            verify_rot = rotate_attr.Get()
            print(f"  ✓ Rotation set: ({new_pose.rx:.1f}°, {new_pose.ry:.1f}°, {new_pose.rz:.1f}°)")
            print(f"    Verified local: ({verify_rot[0]:.1f}°, {verify_rot[1]:.1f}°, {verify_rot[2]:.1f}°)")
        else:
            print(f"  ERROR: Could not set rotation attribute")
        
        print(f"  ✓ Transform updated")
        
        # Wait for transform to be applied (more frames for rotation to take effect)
        for _ in range(30):
            simulation_app.update()
        
        # Verify rotation was applied by checking local rotation attribute (already in degrees)
        if rotate_attr:
            verify_local_rot = rotate_attr.Get()
            print(f"  ✓ Verified local rotation after update: ({verify_local_rot[0]:.1f}°, {verify_local_rot[1]:.1f}°, {verify_local_rot[2]:.1f}°)")
        
        # Recompute world position and bounding box center after transform change
        new_world_matrix = omni.usd.get_world_transform_matrix(prim)
        new_world_pos = new_world_matrix.ExtractTranslation()
        print(f"  ✓ Verified new world position: ({new_world_pos[0]:.2f}, {new_world_pos[1]:.2f}, {new_world_pos[2]:.2f})")
        
        # Recompute object center from bounding box (after manipulation)
        new_object_center = new_world_pos  # Default to world position if bbox fails
        try:
            bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), includedPurposes=[UsdGeom.Tokens.default_])
            bbox = bbox_cache.ComputeWorldBound(prim)
            bbox_range = bbox.GetRange()
            min_vec = bbox_range.GetMin()
            max_vec = bbox_range.GetMax()
            if min_vec[0] < max_vec[0] and min_vec[1] < max_vec[1] and min_vec[2] < max_vec[2]:
                new_object_center = bbox_range.GetMidpoint()
                print(f"  New object center (from bbox): ({new_object_center[0]:.2f}, {new_object_center[1]:.2f}, {new_object_center[2]:.2f})")
        except Exception as e:
            print(f"  Warning: Could not recompute bounding box center: {e}")
            new_object_center = new_world_pos
        
        # Check if this is a rotation-only operation
        action_type = action.get("type", "")
        is_rotation_only = action_type in ["ROTATE_X", "ROTATE_Y", "ROTATE_Z"]
        
        # Check if object moved (for rotation-only operations, position should not change)
        if is_rotation_only:
            pos_diff = (new_world_pos - current_world_pos).GetLength()
            center_diff = (new_object_center - object_center).GetLength()
            if pos_diff > 0.01 or center_diff > 0.01:
                print(f"  WARNING: Object position changed during rotation!")
                print(f"    Base position diff: {pos_diff:.3f}m")
                print(f"    Center position diff: {center_diff:.3f}m")
                print(f"    This suggests rotation center is not at object center!")
        
        if is_rotation_only:
            # For rotation operations: keep camera position the same, only update orientation
            # Use object center (not base position) to ensure object stays centered in frame
            print(f"\nRotation operation detected: keeping camera position, updating orientation to look at object center...")
            new_cam_orient = compute_camera_orientation(cam_pos, new_object_center)  # Look at center, not base
            # Keep camera position unchanged
            new_cam_pos = cam_pos  # Use original camera position
            camera_prim.GetAttribute("xformOp:orient").Set(new_cam_orient)
            print(f"  Camera position unchanged: ({new_cam_pos[0]:.2f}, {new_cam_pos[1]:.2f}, {new_cam_pos[2]:.2f})")
            print(f"  Camera now looking at object center: ({new_object_center[0]:.2f}, {new_object_center[1]:.2f}, {new_object_center[2]:.2f})")
        else:
            # For translation operations: update both position and orientation
            # Use object center (not base position) to ensure object stays centered in frame
            print(f"\nUpdating camera for new object position...")
            print(f"  New object base: ({new_world_pos[0]:.2f}, {new_world_pos[1]:.2f}, {new_world_pos[2]:.2f})")
            print(f"  New object center: ({new_object_center[0]:.2f}, {new_object_center[1]:.2f}, {new_object_center[2]:.2f})")
            new_cam_pos, new_cam_orient = select_best_camera_pose(
                new_object_center,  # Use center instead of base position
                rooms_json_path=rooms_json_path,
                stage=stage,
                prefer_distance=prefer_distance,
                object_size=object_size
            )
            print(f"  Updated camera position: ({new_cam_pos[0]:.2f}, {new_cam_pos[1]:.2f}, {new_cam_pos[2]:.2f})")
            camera_prim.GetAttribute("xformOp:translate").Set(new_cam_pos)
            camera_prim.GetAttribute("xformOp:orient").Set(new_cam_orient)
        
        # Wait a bit more for camera to update
        for _ in range(10):
            simulation_app.update()
        
        # Render AFTER image (at new position)
        print("\nRendering AFTER image (new position)...")
        print(f"  Object base position: ({new_world_pos[0]:.2f}, {new_world_pos[1]:.2f}, {new_world_pos[2]:.2f})")
        print(f"  Object center: ({new_object_center[0]:.2f}, {new_object_center[1]:.2f}, {new_object_center[2]:.2f})")
        print(f"  Camera position: ({new_cam_pos[0]:.2f}, {new_cam_pos[1]:.2f}, {new_cam_pos[2]:.2f})")
        
        # IMPORTANT: Use a unique output directory for AFTER to avoid conflicts
        after_output_dir = os.path.join(object_output_dir, "temp_after")
        os.makedirs(after_output_dir, mode=0o755, exist_ok=True)
        try:
            os.chmod(after_output_dir, 0o755)
            # Also ensure parent directory has write permission
            os.chmod(object_output_dir, 0o755)
        except (PermissionError, OSError):
            pass  # Best effort
        
        # Create new writer for AFTER image
        writer_after = rep.WriterRegistry.get("BasicWriter")
        writer_after.initialize(output_dir=after_output_dir, rgb=True)
        writer_after.attach([render_product])
        
        # Wait for render to complete
        for _ in range(10):
            simulation_app.update()
        
        rep.orchestrator.step()
        rep.orchestrator.wait_until_complete()
        
        # Detach writer
        writer_after.detach()
        
        # Wait a bit more to ensure file is written
        for _ in range(10):
            simulation_app.update()
        
        # Move AFTER image to final location
        import glob
        after_files = glob.glob(os.path.join(after_output_dir, "rgb_*.png"))
        if after_files:
            after_file = sorted(after_files)[0]
            final_after = os.path.join(object_output_dir, f"{object_name}_after.png")
            if os.path.exists(after_file):
                import shutil
                shutil.move(after_file, final_after)
                print(f"  Saved AFTER image: {os.path.basename(final_after)}")
            # Clean up temp directory
            try:
                os.rmdir(after_output_dir)
            except:
                pass
        
        # Clean up any remaining rgb_*.png files in main directory
        import glob
        rgb_files = glob.glob(os.path.join(object_output_dir, "rgb_*.png"))
        for f in rgb_files:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except:
                    pass
        
        print("\n" + "=" * 80)
        print("✓ Manipulation completed!")
        print(f"  Output directory: {object_output_dir}")
        print(f"  Files: {object_name}_before.png, {object_name}_after.png")
        print("=" * 80)
        
        # Keep GUI open if not headless
        if not headless:
            print("\nGUI window is open. Close it when done.")
            print("Press Ctrl+C to exit.")
            try:
                while True:
                    simulation_app.update()
            except KeyboardInterrupt:
                pass
        
        return True
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        simulation_app.close()
