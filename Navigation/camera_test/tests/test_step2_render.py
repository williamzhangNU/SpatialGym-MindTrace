"""
Step 2 test: verify that we can render a static camera view in an HSSD scene.

Usage (from navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh camera_test/tests/test_step2_static_render.py

This will:
- Start Isaac Sim (GUI by default so you can see the camera pose)
- Load the default HSSD scene
- Create a free camera at a fixed pose
- Render one RGB frame
- Save it under camera_test/output/frames/step2_static_view.png
"""

from camera_test.scripts.hssd_camera_demo import render_static_view


def main() -> None:
    image_path = render_static_view(
        scene_id="102343992",
        camera_position=(5.0, 5.0, 1.6),
        look_at=(0.0, 0.0, 0.0),
        resolution=(640, 480),
        headless=False,
        output_name="step2_static_view.png",
    )

    if image_path is None:
        print("✗ Static render test failed (no image saved).")
    else:
        print(f"✓ Static render test succeeded. Image at: {image_path}")


if __name__ == "__main__":
    main()


