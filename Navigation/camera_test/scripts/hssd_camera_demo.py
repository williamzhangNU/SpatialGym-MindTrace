"""
Step 2: static camera demo in an HSSD scene.

This module:
- Loads the default HSSD scene
- Creates a free camera at a fixed pose
- Renders a single RGB frame
- Saves it under camera_test/output/frames/

Later steps will extend this into a movable camera.
"""

import os
from typing import Optional, Tuple

import numpy as np
from isaacsim import SimulationApp
from PIL import Image

from .hssd_scene_loader import get_hssd_usd_path


def _create_output_dir() -> str:
    """Create output directory for test images with proper permissions."""
    base_dir = "/home/user/jingwen/SpatialGym/Navigation/camera_test/output/frames"
    os.makedirs(base_dir, mode=0o755, exist_ok=True)
    # Ensure write permissions for user
    os.chmod(base_dir, 0o755)
    # Also ensure parent directories have correct permissions
    parent_dir = os.path.dirname(base_dir)
    if os.path.exists(parent_dir):
        os.chmod(parent_dir, 0o755)
    return base_dir


def render_static_view(
    usd_path: Optional[str] = None,
    camera_position: Tuple[float, float, float] = (5.0, 5.0, 1.6),
    look_at: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    resolution: Tuple[int, int] = (640, 480),
    headless: bool = False,
    output_name: str = "step2_static_view.png",
) -> Optional[str]:
    """
    Load a USD scene, place a camera at a fixed pose, render one frame, save PNG.
    
    This function is dataset-agnostic and works with any USD-formatted scene file.
    
    Args:
        usd_path: Path to USD scene file. If None, uses default HSSD scene.
        camera_position: Camera position (x, y, z) in world coordinates.
        look_at: Target point (x, y, z) for camera to look at.
        resolution: Image resolution (width, height).
        headless: Whether to run in headless mode.
        output_name: Output filename.
    
    Returns:
        Absolute path to saved image if successful, else None.
    
    Example usage with different datasets:
        # Use default HSSD scene
        render_static_view()
        
        # Use custom USD file
        render_static_view(usd_path="/path/to/your/scene.usd")
        
        # Use HSSD scene by ID (convenience)
        from camera_test.scripts.hssd_scene_loader import get_hssd_usd_path
        render_static_view(usd_path=get_hssd_usd_path("102344022"))
    """
    if usd_path is None:
        usd_path = get_default_usd_path()
    if not os.path.exists(usd_path):
        print(f"ERROR: USD file does not exist: {usd_path}")
        return None

    print("=" * 80)
    print("Static Camera Demo (Step 2) - Dataset-Agnostic")
    print("=" * 80)
    print(f"USD path        : {usd_path}")
    print(f"Camera position : {camera_position}")
    print(f"Look-at         : {look_at}")
    print(f"Resolution      : {resolution}")
    print(f"Headless        : {headless}")
    print("-" * 80)

    simulation_app: Optional[SimulationApp] = None
    image_path: Optional[str] = None

    try:
        simulation_app = SimulationApp({"headless": headless})

        # Import Isaac Sim stage utils and Replicator only AFTER SimulationApp is created
        from omni.isaac.core.utils.stage import get_current_stage, open_stage
        import omni.replicator.core as rep

        abs_path = os.path.abspath(usd_path)
        if not open_stage(abs_path):
            print(f"ERROR: Could not open stage: {abs_path}")
            return None

        print("✓ Stage opened. Warming up simulation for 60 frames...")
        for i in range(60):
            simulation_app.update()
            if i % 20 == 0:
                print(f"  Warmup frame {i}/60")

        stage = get_current_stage()
        print(f"Stage root layer: {stage.GetRootLayer().identifier}")

        # Create a simple camera for preview
        cam = rep.create.camera(position=camera_position, look_at=look_at)
        rp = rep.create.render_product(cam, resolution, name="hssd_static_camera")

        rep.orchestrator.set_capture_on_play(False)
        rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_annot.attach(rp)

        print("Rendering one frame...")
        rep.orchestrator.step(rt_subframes=8)

        rgb_data = rgb_annot.get_data()
        if rgb_data is None:
            print("ERROR: Failed to get RGB data from annotator.")
            return None

        if isinstance(rgb_data, np.ndarray):
            img_array = rgb_data
        else:
            # torch tensor or other types
            img_array = rgb_data.cpu().numpy() if hasattr(rgb_data, "cpu") else np.array(rgb_data)

        print(f"Captured image shape: {img_array.shape}, dtype: {img_array.dtype}")

        # Convert to uint8 if needed
        if img_array.dtype != np.uint8:
            if img_array.max() <= 1.0:
                img_array = (img_array * 255).astype(np.uint8)
            else:
                img_array = img_array.astype(np.uint8)

        img = Image.fromarray(img_array)
        out_dir = _create_output_dir()
        image_path = os.path.join(out_dir, output_name)
        img.save(image_path)
        print(f"✓ Saved static view to: {image_path}")

        # Cleanup Replicator objects
        try:
            rep.orchestrator.wait_until_complete()
            rgb_annot.detach()
            rp.destroy()
        except Exception as cleanup_exc:  # noqa: BLE001
            print(f"Warning during Replicator cleanup: {cleanup_exc}")

    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Exception in static camera demo: {exc}")
        image_path = None
    finally:
        if simulation_app is not None:
            print("Closing SimulationApp...")
            simulation_app.close()
            print("SimulationApp closed.")

    return image_path


if __name__ == "__main__":
    render_static_view()



