"""
Step 3 Schema test: position change actions (translation).

Usage (from Navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation

    # Default: HSSD scene, output to schema/
    /home/user/isaacsim/python.sh camera_test/tests/test_step3_schema.py

    # Custom USD scene (e.g., InteriorAgent kujiale_0021), output to compatible/
    /home/user/isaacsim/python.sh camera_test/tests/test_step3_schema.py \
        --usd-path /home/user/jingwen/Data/scene_assets/interioragent-scenes/kujiale_0021/kujiale_0021.usda \
        --output-subdir compatible

This script is dataset-agnostic as long as you provide a valid USD/USDA scene path.
"""

import argparse
import sys

from camera_test.scripts.camera_controller import CameraPose
from camera_test.scripts.hssd_camera_move_demo import test_schema_actions


def main() -> None:
    """Run schema action tests."""
    parser = argparse.ArgumentParser(description="Step 3 camera schema test (dataset-agnostic).")
    parser.add_argument(
        "--usd-path",
        type=str,
        default=None,
        help="Path to USD/USDA scene file. If None, uses default HSSD scene.",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="schema",
        help=(
            "Subdirectory under camera_test/output/actions/ to save images. "
            "Examples: 'schema' (default for HSSD), 'compatible' (for cross-dataset tests)."
        ),
    )
    args = parser.parse_args()

    # Default initial pose (good overview for indoor scenes)
    initial_pose = CameraPose(x=5.0, y=5.0, z=1.6, yaw=-135.0, pitch=0.0, roll=0.0)

    print("=" * 80)
    print("TEST: Position Changes (Schema)")
    print("=" * 80)
    print(f"USD path      : {args.usd_path or '[default HSSD scene]'}")
    print(f"Output subdir : {args.output_subdir}")

    schema_paths = test_schema_actions(
        usd_path=args.usd_path,
        initial_pose=initial_pose,
        headless=False,
        output_subdir=args.output_subdir,
    )

    if not schema_paths:
        print("✗ Schema test failed (no images saved).")
        sys.exit(1)
    else:
        print(f"✓ Schema test succeeded. Saved {len(schema_paths)} frames.")
        print(
            "  Output directory: "
            f"/home/user/jingwen/SpatialGym/Navigation/camera_test/output/actions/{args.output_subdir}/"
        )
        print("\nReview the output images to verify each action works as expected.")


if __name__ == "__main__":
    main()

