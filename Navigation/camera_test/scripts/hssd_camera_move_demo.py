"""
Step 3b: movable camera demo in an HSSD scene.

This builds on:
- hssd_scene_loader.load_hssd_scene (scene loading pattern)
- camera_controller.CameraController / CameraPose (relative motion primitives)
- camera_actions.ActionExecutor (action system)

ACTION DESIGN EXPLANATION:
==========================

1. **Action Representation**:
   - Actions are dictionaries: {"type": "MOVE_FORWARD", "distance": 1.0}
   - Actions are RELATIVE to the camera's current pose (not absolute)
   - Actions are PRIMITIVE (one action = one simple motion)
   - Actions are PARAMETERIZED (e.g., distance, angle)

2. **Action Execution Flow**:
   Step 1: Action dict -> ActionExecutor.apply() -> CameraController method
   Step 2: CameraController updates internal CameraPose (pure math)
   Step 3: CameraPose -> _forward_vector_from_pose() -> world frame forward vector
   Step 4: (eye, target) -> rep.modify.pose() -> Isaac Sim camera updates

3. **Why This Design?**:
   - Separates "what to do" (action) from "how to do it" (controller)
   - Makes it easy to add new actions without changing controller logic
   - Future: VLM can generate action dicts, we just execute them

4. **Current Demo**:
   - Uses a hardcoded action sequence (just for demonstration)
   - Future: Actions will come from VLM or user input

For now this script:
- Loads the default HSSD scene
- Creates a free camera
- Applies a small sequence of relative motions
- Renders one RGB frame per step to camera_test/output/frames/
- Keeps the Isaac Sim GUI window open (when headless=False) so you can explore.
"""

import os
from typing import List, Optional, Tuple

import numpy as np
from isaacsim import SimulationApp
from PIL import Image

from .camera_actions import (
    ActionDict,
    ActionExecutor,
    look_down,
    look_up,
    move,
    move_down,
    move_up,
    no_op,
    turn_around,
    turn_left,
    turn_pitch,
    turn_right,
    turn_roll,
    turn_yaw,
)
from .camera_controller import CameraController, CameraPose
from .hssd_scene_loader import get_default_usd_path, get_hssd_usd_path


def _create_output_dir(subdir: str) -> str:
    """Create output directory for test images with proper permissions."""
    base_dir = f"/home/user/jingwen/SpatialGym/Navigation/camera_test/output/actions/{subdir}"
    os.makedirs(base_dir, mode=0o755, exist_ok=True)
    # Best-effort: ensure write permissions for user, but don't crash on PermissionError
    try:
        os.chmod(base_dir, 0o755)
    except PermissionError:
        print(f"WARNING: Could not chmod output dir: {base_dir}")
    # Also try to fix parent directory permissions, but ignore failures
    parent_dir = os.path.dirname(base_dir)
    if os.path.exists(parent_dir):
        try:
            os.chmod(parent_dir, 0o755)
        except PermissionError:
            print(f"WARNING: Could not chmod parent dir: {parent_dir}")
    return base_dir


def _forward_vector_from_pose(pose: CameraPose) -> Tuple[float, float, float]:
    """Compute forward direction in world frame from yaw/pitch (roll ignored)."""
    from math import cos, radians, sin

    yaw_rad = radians(pose.yaw)
    pitch_rad = radians(pose.pitch)
    fx = cos(yaw_rad) * cos(pitch_rad)
    fy = sin(yaw_rad) * cos(pitch_rad)
    fz = sin(pitch_rad)
    return fx, fy, fz


def _pose_to_rotation_quaternion(pose: CameraPose) -> Tuple[float, float, float, float]:
    """
    Convert CameraPose (yaw, pitch, roll) to rotation quaternion (w, x, y, z).
    
    Isaac Sim uses USD camera convention: +Y up, -Z forward, +X right.
    We need to convert from our world frame (yaw around Z, pitch around Y, roll around X)
    to camera frame rotation.
    
    Returns quaternion as (w, x, y, z).
    """
    from math import cos, radians, sin

    yaw_rad = radians(pose.yaw)
    pitch_rad = radians(pose.pitch)
    roll_rad = radians(pose.roll)

    # Compute rotation matrices for each axis
    # Yaw (around Z-axis)
    cy, sy = cos(yaw_rad), sin(yaw_rad)
    # Pitch (around Y-axis)
    cp, sp = cos(pitch_rad), sin(pitch_rad)
    # Roll (around X-axis)
    cr, sr = cos(roll_rad), sin(roll_rad)

    # Combined rotation matrix (ZYX order: yaw * pitch * roll)
    # This gives us rotation in world frame
    R = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]
    ])

    # Convert rotation matrix to quaternion
    trace = np.trace(R)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2  # s = 4 * qw
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2  # s = 4 * qx
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2  # s = 4 * qy
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2  # s = 4 * qz
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s

    return (w, x, y, z)


def _render_action_sequence(
    usd_path: Optional[str] = None,
    initial_pose: Optional[CameraPose] = None,
    action_sequence: Optional[List[Tuple[str, ActionDict]]] = None,
    output_dir: Optional[str] = None,
    headless: bool = False,
    filename_prefix: str = "step3",
) -> List[str]:
    """
    Core function to render a sequence of actions (dataset-agnostic).

    This function works with any USD-formatted scene file. It is not limited to HSSD.

    Args:
        usd_path: Path to USD scene file. If None, uses default HSSD scene.
        initial_pose: Starting camera pose
        action_sequence: List of (label, action) tuples
        output_dir: Directory to save rendered images
        headless: Whether to run in headless mode
        filename_prefix: Prefix for output filenames (e.g., "step3")

    Returns:
        List of saved image paths.

    Example usage with different datasets:
        # Use default HSSD scene
        _render_action_sequence(initial_pose=pose, action_sequence=actions)

        # Use custom USD file
        _render_action_sequence(
            usd_path="/path/to/your/scene.usd",
            initial_pose=pose,
            action_sequence=actions
        )

        # Use HSSD scene by ID (convenience)
        _render_action_sequence(
            usd_path=get_hssd_usd_path("102344022"),
            initial_pose=pose,
            action_sequence=actions
        )
    """
    if usd_path is None:
        usd_path = get_default_usd_path()

    # Support both local file paths and Isaac Sim asset URLs (e.g. /Isaac/Environments/...)
    is_remote = isinstance(usd_path, str) and (
        usd_path.startswith("/Isaac/") or usd_path.startswith("omniverse://")
    )
    if not is_remote and not os.path.exists(usd_path):
        print(f"ERROR: USD file does not exist on local filesystem: {usd_path}")
        print("If this is an Isaac Sim environment (e.g. '/Isaac/...'), pass the URL directly;")
        print("open_stage will resolve it via the assets root/Nucleus instead of the local FS.")
        return []

    print("=" * 80)
    print("Action Sequence Renderer (Dataset-Agnostic)")
    print("=" * 80)
    print(f"USD path        : {usd_path}")
    print(f"Initial pose    : {initial_pose.as_tuple()}")
    print(f"Actions         : {len(action_sequence)}")
    print(f"Output dir      : {output_dir}")
    print(f"Headless        : {headless}")
    print("-" * 80)

    simulation_app: Optional[SimulationApp] = None
    saved_paths: List[str] = []

    try:
        simulation_app = SimulationApp({"headless": headless})

        # Import Isaac Sim stage utils and Replicator only AFTER SimulationApp is created
        from omni.isaac.core.utils.stage import get_current_stage, open_stage
        from isaacsim.storage.native import get_assets_root_path
        import omni.replicator.core as rep
        from pxr import Sdf, UsdGeom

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

        if not open_stage(stage_path):
            print(f"ERROR: Could not open stage: {stage_path}")
            return []

        print("✓ Stage opened. Warming up simulation for 60 frames...")
        for i in range(60):
            simulation_app.update()
            if i % 20 == 0:
                print(f"  Warmup frame {i}/60")

        stage = get_current_stage()
        print(f"Stage root layer: {stage.GetRootLayer().identifier}")

        controller = CameraController(initial_pose)

        # Helper to compute rotation from yaw/pitch for distant light
        def _yaw_pitch_to_rotation(yaw: float, pitch: float) -> Tuple[float, float, float]:
            """Convert yaw/pitch to rotation angles for distant light.
            
            Distant light uses rotation (X, Y, Z) in degrees (Euler angles).
            Default distant light shines towards -Z direction.
            We need to rotate it to point in the camera's forward direction.
            
            Camera forward: computed from yaw (around Z) and pitch (around Y)
            Distant light rotation: (pitch, 0, -yaw) to match camera direction
            """
            # Rotation order: X (pitch), Y (yaw around Y), Z (yaw around Z)
            # Distant light default is -Z, so we rotate:
            # - X rotation (pitch): look up/down
            # - Y rotation: 0 (no roll)
            # - Z rotation: -yaw (to match camera yaw, but opposite because default is -Z)
            return (pitch, 0.0, 180.0 - yaw)  # 180 - yaw to account for -Z default direction

        # Helper to create or update camera pose in the stage via Replicator
        def create_camera() -> Tuple[object, object, str]:
            fx, fy, fz = _forward_vector_from_pose(controller.pose)
            eye = (controller.pose.x, controller.pose.y, controller.pose.z)
            target = (controller.pose.x + fx, controller.pose.y + fy, controller.pose.z + fz)

            cam = rep.create.camera(position=eye, look_at=target)
            rp = rep.create.render_product(cam, (640, 480), name="hssd_moving_camera")
            
            # Create camera light using USD API directly (more reliable)
            # Distant light uses rotation, not position/look_at
            light_rotation = _yaw_pitch_to_rotation(controller.pose.yaw, controller.pose.pitch)
            stage = get_current_stage()
            light_path = "/World/CameraLight"
            camera_light_prim = stage.DefinePrim(light_path, "DistantLight")
            camera_light_prim.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(10000.0)
            camera_light_prim.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set((1.0, 1.0, 1.0))
            
            # Add rotation attribute if it doesn't exist
            if not camera_light_prim.HasAttribute("xformOp:rotateXYZ"):
                UsdGeom.Xformable(camera_light_prim).AddRotateXYZOp()
            camera_light_prim.GetAttribute("xformOp:rotateXYZ").Set(light_rotation)
            
            return cam, rp, light_path

        def update_camera(cam_prim: object, light_path: str) -> None:
            fx, fy, fz = _forward_vector_from_pose(controller.pose)
            eye = (controller.pose.x, controller.pose.y, controller.pose.z)
            target = (controller.pose.x + fx, controller.pose.y + fy, controller.pose.z + fz)
            
            # Update camera
            with cam_prim:
                rep.modify.pose(position=eye, look_at=target)
            
            # Update camera light rotation to follow camera direction using USD API
            light_rotation = _yaw_pitch_to_rotation(controller.pose.yaw, controller.pose.pitch)
            stage = get_current_stage()
            light_prim = stage.GetPrimAtPath(light_path)
            if light_prim.IsValid():
                if not light_prim.HasAttribute("xformOp:rotateXYZ"):
                    UsdGeom.Xformable(light_prim).AddRotateXYZOp()
                light_prim.GetAttribute("xformOp:rotateXYZ").Set(light_rotation)

        # Create a dome light for ambient lighting (base illumination)
        # This provides overall scene lighting regardless of camera angle
        # Create it once, outside the camera creation
        dome_light = rep.create.light(
            light_type="Dome",
            intensity=1000.0,
            color=(1.0, 1.0, 1.0),
        )

        rep.orchestrator.set_capture_on_play(False)
        cam, rp, camera_light = create_camera()
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_annot.attach(rp)

        executor = ActionExecutor()

        for step_idx, (label, action) in enumerate(action_sequence):
            print("-" * 80)
            print(f"Step {step_idx}: {label}")
            print(f"  Action: {action}")

            # ====================================================================
            # STEP 1: Apply action to CameraController (pure math)
            # ====================================================================
            # This updates the internal CameraPose (x, y, z, yaw, pitch, roll)
            # but does NOT yet update the Isaac Sim camera.
            # ====================================================================
            executor.apply(controller, action)
            print(f"  Pose after action: {controller.pose.as_tuple()}")

            # ====================================================================
            # STEP 2: Update Isaac Sim camera to match CameraPose
            # ====================================================================
            # Convert CameraPose (x, y, z, yaw, pitch, roll) to Isaac Sim format:
            #   - eye = (x, y, z) from CameraPose
            #   - forward = direction vector computed from yaw/pitch
            #   - target = eye + forward
            # Then use rep.modify.pose() to update the Replicator camera and light.
            # ====================================================================
            update_camera(cam, camera_light)

            # Let simulation update a few frames for stability
            for _ in range(10):
                simulation_app.update()

            print("Rendering frame...")
            rep.orchestrator.step(rt_subframes=8)

            rgb_data = rgb_annot.get_data()
            if rgb_data is None:
                print("ERROR: Failed to get RGB data from annotator.")
                continue

            # Convert to numpy array with proper type handling
            if isinstance(rgb_data, np.ndarray):
                img_array = rgb_data.copy()
            elif hasattr(rgb_data, "cpu"):
                # torch tensor
                img_array = rgb_data.cpu().numpy()
            else:
                # Try to convert to numpy array
                try:
                    img_array = np.asarray(rgb_data, dtype=np.float32)
                except (ValueError, TypeError):
                    print(f"ERROR: Cannot convert rgb_data to numpy array. Type: {type(rgb_data)}")
                    continue

            # Ensure we have a valid numeric array
            if img_array.dtype == np.object_ or img_array.dtype.kind == 'O':
                print(f"ERROR: Invalid array dtype: {img_array.dtype}")
                continue

            # Convert to uint8 if needed
            if img_array.dtype != np.uint8:
                if img_array.max() <= 1.0:
                    img_array = (img_array * 255).astype(np.uint8)
                else:
                    img_array = img_array.astype(np.uint8)

            # Ensure array is contiguous and has correct shape
            if not img_array.flags['C_CONTIGUOUS']:
                img_array = np.ascontiguousarray(img_array)

            img = Image.fromarray(img_array)
            img_name = f"{filename_prefix}_{label}.png"
            img_path = os.path.join(output_dir, img_name)
            img.save(img_path)
            saved_paths.append(img_path)
            print(f"✓ Saved frame to: {img_path}")

        # Cleanup Replicator objects
        try:
            rep.orchestrator.wait_until_complete()
            rgb_annot.detach()
            rp.destroy()
        except Exception as cleanup_exc:  # noqa: BLE001
            print(f"Warning during Replicator cleanup: {cleanup_exc}")

    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Exception in moving camera demo: {exc}")
        saved_paths = []
    finally:
        if simulation_app is not None:
            # If GUI is enabled, keep the window open for manual exploration.
            if not headless:
                print("\nGUI window is open. You can explore the scene now.")
                print("Close the window or press Ctrl+C in this terminal to exit.")
                try:
                    while simulation_app.is_running():
                        simulation_app.update()
                except KeyboardInterrupt:
                    print("Interrupted by user, closing SimulationApp...")

            print("Closing SimulationApp...")
            simulation_app.close()
            print("SimulationApp closed.")

    return saved_paths


def test_rpy_actions(
    usd_path: Optional[str] = None,
    initial_pose: Optional[CameraPose] = None,
    headless: bool = False,
) -> List[str]:
    """
    Test orientation change actions (rotation).

    This tests the fundamental rotation primitives:
    - TURN_LEFT / TURN_RIGHT: Horizontal rotation (yaw)
    - LOOK_UP / LOOK_DOWN: Vertical rotation (pitch)
    - TURN_AROUND: 180° rotation

    Note: Roll (camera tilt) is not supported in current implementation.

    Args:
        usd_path: Path to USD scene file. If None, uses default HSSD scene.
        initial_pose: Starting camera pose. If None, uses default pose.
        headless: Whether to run in headless mode.

    Returns:
        List of saved image paths.

    Output saved to: camera_test/output/actions/rpy/
    """
    if initial_pose is None:
        # Start at a good viewing position
        initial_pose = CameraPose(x=5.0, y=5.0, z=1.6, yaw=-135.0, pitch=0.0, roll=0.0)

    output_dir = _create_output_dir("rpy")

    # Test sequence: Start from baseline, then test each rotation (legacy RPY format)
    action_sequence: List[Tuple[str, ActionDict]] = [
        ("00_baseline", no_op()),  # Initial state
        ("01_yaw_plus_45", turn_yaw(45.0)),  # Turn left 45° (CCW)
        ("02_yaw_minus_90", turn_yaw(-90.0)),  # Turn right 90° (CW) from previous
        ("03_yaw_reset", turn_yaw(45.0)),  # Back to baseline yaw
        ("04_pitch_plus_30", turn_pitch(30.0)),  # Look up 30°
        ("05_pitch_minus_60", turn_pitch(-60.0)),  # Look down 60° from previous
        ("06_pitch_reset", turn_pitch(30.0)),  # Back to horizontal
        ("07_roll_plus_30", turn_roll(30.0)),  # Tilt right 30° (note: roll not supported in look_at)
        ("08_roll_minus_60", turn_roll(-60.0)),  # Tilt left 30° from previous
        ("09_roll_reset", turn_roll(30.0)),  # Back to no tilt
    ]

    return _render_action_sequence(usd_path, initial_pose, action_sequence, output_dir, headless, filename_prefix="step3")


def test_schema_actions(
    usd_path: Optional[str] = None,
    initial_pose: Optional[CameraPose] = None,
    headless: bool = False,
    output_subdir: str = "schema",
) -> List[str]:
    """
    Test all position change actions (MOVE, MOVE_UP, MOVE_DOWN).

    This tests all translation primitives:
    - MOVE: Move forward along current facing direction
    - MOVE_UP / MOVE_DOWN: Move vertically

    Args:
        usd_path: Path to USD scene file. If None, uses default HSSD scene.
        initial_pose: Starting camera pose. If None, uses default pose.
        headless: Whether to run in headless mode.
        output_subdir: Subdirectory name under camera_test/output/actions/
            where images will be saved. Default: \"schema\".

    Returns:
        List of saved image paths.

    Output saved to: camera_test/output/actions/schema/
    """
    if initial_pose is None:
        # Start at a good viewing position
        initial_pose = CameraPose(x=5.0, y=5.0, z=1.6, yaw=-135.0, pitch=0.0, roll=0.0)

    # Allow tests to redirect output to other folders (e.g., 'compatible')
    output_dir = _create_output_dir(output_subdir)

    # Test sequence: Test all schema actions
    action_sequence: List[Tuple[str, ActionDict]] = [
        ("00_baseline", no_op()),  # Initial state
        # Position changes (translation)
        ("01_move_2steps", move(2)),  # Move forward 2 steps (2*0.5m = 1.0m)
        ("02_move_1step", move(1)),  # Move forward 1 step (0.5m)
        ("03_move_up_1step", move_up(1)),  # Move up 1 step (0.3m)
        ("04_move_down_1step", move_down(1)),  # Move down 1 step (0.3m)
        # Orientation changes (rotation)
        ("05_turn_left_1", turn_left(1)),  # Turn left 30°
        ("06_turn_right_2", turn_right(2)),  # Turn right 60° (2*30°)
        ("07_turn_left_1", turn_left(1)),  # Turn left 30° to reset
        ("08_look_up_1", look_up(1)),  # Look up 30°
        ("09_look_down_2", look_down(2)),  # Look down 60° (2*30°)
        ("10_look_up_1", look_up(1)),  # Look up 30° to reset
        ("11_turn_around", turn_around()),  # Turn 180°
        # Test combined: turn + move (to verify relative motion)
        ("12_turn_left_3", turn_left(3)),  # Turn left 90° (3*30°)
        ("13_move_2steps", move(2)),  # Move forward 2 steps
        ("14_turn_right_1", turn_right(1)),  # Turn right 30°
        ("15_move_1step", move(1)),  # Move forward 1 step
    ]

    return _render_action_sequence(usd_path, initial_pose, action_sequence, output_dir, headless, filename_prefix="step3")


def render_moving_camera_demo(
    usd_path: Optional[str] = None,
    initial_pose: Optional[CameraPose] = None,
    headless: bool = False,
) -> List[str]:
    """
    Legacy demo function (backward compatibility).

    This runs a simple demo sequence. For comprehensive testing, use:
    - test_rpy_actions() for rotation tests
    - test_schema_actions() for movement tests
    
    Args:
        usd_path: Path to USD scene file. If None, uses default HSSD scene.
        initial_pose: Starting camera pose. If None, uses default pose.
        headless: Whether to run in headless mode.
    
    Returns:
        List of saved image paths.
    """
    if initial_pose is None:
        initial_pose = CameraPose(x=5.0, y=5.0, z=1.6, yaw=-135.0, pitch=0.0, roll=0.0)

    output_dir = _create_output_dir("schema")  # Use schema for legacy demo

    action_sequence: List[Tuple[str, ActionDict]] = [
        ("init", no_op()),
        ("forward_1m", move_forward(1.0)),
        ("turn_left_45", turn_yaw(45.0)),
        ("forward_1m_again", move_forward(1.0)),
        ("strafe_right_0.5", move_right(0.5)),
    ]

    return _render_action_sequence(usd_path, initial_pose, action_sequence, output_dir, headless, filename_prefix="step3")


if __name__ == "__main__":
    render_moving_camera_demo()


