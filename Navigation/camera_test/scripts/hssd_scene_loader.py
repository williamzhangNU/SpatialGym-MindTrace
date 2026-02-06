"""
Scene loader for camera testing (dataset-agnostic).

This module is responsible for:
- Loading USD scenes (works with any USD-formatted dataset)
- Creating a SimulationApp
- Opening the stage
- Letting the simulation run a few frames to stabilize
- Closing cleanly

The module is dataset-agnostic: it accepts USD file paths directly.
Convenience functions for HSSD are provided for backward compatibility.

No camera or robot logic here.
"""

import os
from typing import Optional

from isaacsim import SimulationApp


def get_hssd_usd_path(scene_id: str = "102343992") -> str:
    """
    Return absolute USD path for a converted HSSD scene.
    
    This is a convenience function for HSSD dataset. For other datasets,
    use the USD file path directly.
    
    Args:
        scene_id: HSSD scene ID (e.g., '102343992')
    
    Returns:
        Absolute path to the USD file
    """
    base_dir = "/home/user/jingwen/Data/scene_assets/hssd-scenes/converted"
    usd_path = os.path.join(base_dir, scene_id, f"{scene_id}.usd")
    return usd_path


def get_default_usd_path() -> str:
    """
    Return the default USD path (currently HSSD scene 102343992).
    
    This is used as the default when no usd_path is specified.
    To use a different dataset, pass the usd_path parameter directly.
    
    Returns:
        Absolute path to the default USD file
    """
    return get_hssd_usd_path("102343992")


def load_hssd_scene(
    scene_id: str = "102343992",
    headless: bool = False,
    warmup_frames: int = 60,
) -> None:
    """
    Load a single HSSD USD scene in Isaac Sim, run a few frames, then exit.

    This is intended as a smoke test to make sure:
    - The USD file exists and can be opened
    - SimulationApp can start with the current GUI / DISPLAY setup
    """
    usd_path = get_hssd_usd_path(scene_id)
    print("=" * 80)
    print("HSSD Scene Loader")
    print("=" * 80)
    print(f"Scene ID   : {scene_id}")
    print(f"USD path   : {usd_path}")
    print(f"Headless   : {headless}")
    print(f"Warmup     : {warmup_frames} frames")
    print("-" * 80)

    if not os.path.exists(usd_path):
        print(f"ERROR: USD file does not exist: {usd_path}")
        print("Please check that the HSSD scene has been converted correctly.")
        return

    simulation_app: Optional[SimulationApp] = None
    try:
        # Start Isaac Sim
        simulation_app = SimulationApp({"headless": headless})

        # Import stage utils only AFTER SimulationApp is created
        from omni.isaac.core.utils.stage import open_stage

        # Try to open the stage
        abs_path = os.path.abspath(usd_path)
        print(f"Opening stage: {abs_path}")
        if not open_stage(abs_path):
            print(f"ERROR: Failed to open stage: {abs_path}")
            return

        print("✓ Stage opened successfully. Warming up simulation...")
        for i in range(warmup_frames):
            simulation_app.update()
            if i % 20 == 0:
                print(f"  Frame {i}/{warmup_frames}")

        print("✓ HSSD scene load + warmup finished.")

    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Exception while loading HSSD scene: {exc}")
    finally:
        if simulation_app is not None:
            print("Closing SimulationApp...")
            simulation_app.close()
            print("SimulationApp closed.")


if __name__ == "__main__":
    # Simple manual test entry point:
    # This will open the default HSSD scene with GUI (if DISPLAY is set).
    load_hssd_scene()



