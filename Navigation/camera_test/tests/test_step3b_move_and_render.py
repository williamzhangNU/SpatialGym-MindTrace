"""
Step 3b test: move the camera in HSSD and render a short sequence of frames.

Usage (from Navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh camera_test/tests/test_step3b_move_and_render.py

This will:
- Load the default HSSD scene (102343992)
- Run a small sequence of camera motions
- Save frames under camera_test/output/frames/step3b_*.png
"""

from camera_test.scripts.hssd_camera_move_demo import render_moving_camera_demo
from camera_test.scripts.camera_controller import CameraPose


def main() -> None:
    initial_pose = CameraPose(x=5.0, y=5.0, z=1.6, yaw=-135.0, pitch=0.0, roll=0.0)

    paths = render_moving_camera_demo(
        scene_id="102343992",
        initial_pose=initial_pose,
        headless=False,
    )

    if not paths:
        print("✗ Moving camera test failed (no images saved).")
    else:
        print("✓ Moving camera test succeeded.")
        print("Saved frames:")
        for p in paths:
            print(f"  {p}")


if __name__ == "__main__":
    main()


