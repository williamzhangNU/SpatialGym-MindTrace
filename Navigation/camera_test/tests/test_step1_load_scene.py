"""
Step 1 test: verify that we can load the default HSSD scene in Isaac Sim.

Usage (from navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation
    /home/user/isaacsim/python.sh camera_test/tests/test_step1_load_scene.py

This will:
- Start Isaac Sim (GUI by default so you can see the scene in the remote desktop)
- Open the converted HSSD USD
- Run a short warmup
- Print basic status messages
"""

from camera_test.scripts.hssd_scene_loader import load_hssd_scene


def main() -> None:
    # For debugging via remote desktop, keep headless=False.
    load_hssd_scene(scene_id="102343992", headless=False, warmup_frames=60)


if __name__ == "__main__":
    main()


