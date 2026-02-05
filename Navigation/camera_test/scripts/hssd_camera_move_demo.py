"""
Step 3b: movable camera demo in an HSSD scene.

This builds on:
- hssd_scene_loader.load_hssd_scene (scene loading pattern)
- camera_controller.CameraController / CameraPose (relative motion primitives)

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

from .camera_controller import CameraController, CameraPose
from .hssd_scene_loader import get_hssd_usd_path


def _create_output_dir() -> str:
    base_dir = "/home/user/jingwen/SpatialGym/Navigation/camera_test/output/frames"
    os.makedirs(base_dir, mode=0o755, exist_ok=True)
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


def render_moving_camera_demo(
    scene_id: str = "102343992",
    initial_pose: Optional[CameraPose] = None,
    headless: bool = False,
) -> List[str]:
    """
    Simple moving camera demo:
    - Start from an initial CameraPose
    - Apply a small fixed action sequence
    - Render frames at each step

    Returns:
        List of saved image paths.
    """
    usd_path = get_hssd_usd_path(scene_id)
    if not os.path.exists(usd_path):
        print(f"ERROR: USD file does not exist: {usd_path}")
        return []

    if initial_pose is None:
        initial_pose = CameraPose(x=5.0, y=5.0, z=1.6, yaw=-135.0, pitch=0.0, roll=0.0)

    print("=" * 80)
    print("HSSD Moving Camera Demo (Step 3b)")
    print("=" * 80)
    print(f"Scene ID        : {scene_id}")
    print(f"USD path        : {usd_path}")
    print(f"Initial pose    : {initial_pose.as_tuple()}")
    print(f"Headless        : {headless}")
    print("-" * 80)

    simulation_app: Optional[SimulationApp] = None
    saved_paths: List[str] = []

    try:
        simulation_app = SimulationApp({"headless": headless})

        # Import Isaac Sim stage utils and Replicator only AFTER SimulationApp is created
        from omni.isaac.core.utils.stage import get_current_stage, open_stage
        import omni.replicator.core as rep

        abs_path = os.path.abspath(usd_path)
        if not open_stage(abs_path):
            print(f"ERROR: Could not open stage: {abs_path}")
            return []

        print("✓ Stage opened. Warming up simulation for 60 frames...")
        for i in range(60):
            simulation_app.update()
            if i % 20 == 0:
                print(f"  Warmup frame {i}/60")

        stage = get_current_stage()
        print(f"Stage root layer: {stage.GetRootLayer().identifier}")

        controller = CameraController(initial_pose)

        # Helper to create or update camera pose in the stage via Replicator
        def create_camera() -> Tuple[object, object]:
            fx, fy, fz = _forward_vector_from_pose(controller.pose)
            eye = (controller.pose.x, controller.pose.y, controller.pose.z)
            target = (controller.pose.x + fx, controller.pose.y + fy, controller.pose.z + fz)

            cam = rep.create.camera(position=eye, look_at=target)
            rp = rep.create.render_product(cam, (640, 480), name="hssd_moving_camera")
            return cam, rp

        def update_camera(cam_prim: object) -> None:
            fx, fy, fz = _forward_vector_from_pose(controller.pose)
            eye = (controller.pose.x, controller.pose.y, controller.pose.z)
            target = (controller.pose.x + fx, controller.pose.y + fy, controller.pose.z + fz)
            with cam_prim:
                rep.modify.pose(position=eye, look_at=target)

        rep.orchestrator.set_capture_on_play(False)
        cam, rp = create_camera()
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_annot.attach(rp)

        out_dir = _create_output_dir()

        # Define a simple fixed action sequence for now
        actions = [
            ("init", {}),
            ("forward_1m", {"forward": 1.0}),
            ("turn_left_45", {"yaw": 45.0}),
            ("forward_1m_again", {"forward": 1.0}),
            ("strafe_right_0.5", {"right": 0.5}),
        ]

        for step_idx, (label, act) in enumerate(actions):
            print("-" * 80)
            print(f"Step {step_idx}: {label}")

            # Apply relative motion in our controller (math only)
            if "forward" in act:
                controller.move_forward(act["forward"])
            if "right" in act:
                controller.move_right(act["right"])
            if "up" in act:
                controller.move_up(act["up"])
            if "yaw" in act:
                controller.turn_yaw(act["yaw"])
            if "pitch" in act:
                controller.turn_pitch(act["pitch"])

            print(f"Pose after action: {controller.pose.as_tuple()}")

            # Update camera prim
            if step_idx == 0:
                # initial pose already used to create camera
                update_camera(cam)
            else:
                update_camera(cam)

            # Let simulation update a few frames for stability
            for _ in range(10):
                simulation_app.update()

            print("Rendering frame...")
            rep.orchestrator.step(rt_subframes=8)

            rgb_data = rgb_annot.get_data()
            if rgb_data is None:
                print("ERROR: Failed to get RGB data from annotator.")
                continue

            if isinstance(rgb_data, np.ndarray):
                img_array = rgb_data
            else:
                img_array = rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data)

            if img_array.dtype != np.uint8:
                if img_array.max() <= 1.0:
                    img_array = (img_array * 255).astype(np.uint8)
                else:
                    img_array = img_array.astype(np.uint8)

            img = Image.fromarray(img_array)
            img_name = f"step3b_{step_idx:02d}_{label}.png"
            img_path = os.path.join(out_dir, img_name)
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


if __name__ == "__main__":
    render_moving_camera_demo()


