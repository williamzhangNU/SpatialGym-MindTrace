"""
Step 2: Basic object manipulation test.

Usage (from Navigation root):
    cd /home/user/jingwen/SpatialGym/Navigation
    
    # Test moving an object right
    /home/user/isaacsim/python.sh manipulation_test/tests/test_step2_basic_manipulation.py \
        --prim-path "/Root/Meshes/kitchen_753/bowl_0000/Meshes/bowl_0000" \
        --action MOVE_RIGHT \
        --distance 0.5
    
    # Test rotating an object
    /home/user/isaacsim/python.sh manipulation_test/tests/test_step2_basic_manipulation.py \
        --prim-path "/Root/Meshes/kitchen_753/bowl_0000/Meshes/bowl_0000" \
        --action ROTATE_Z \
        --angle 45.0

This will:
- Load InteriorAgent scene
- Find the specified object
- Automatically read its current position
- Apply a relative manipulation action (move, rotate, etc.)
- Render before/after images
"""

import argparse
import sys
from manipulation_test.scripts.basic_manipulation import apply_manipulation_action
from manipulation_test.scripts.manipulation_actions import ManipulationActionDict


def main() -> None:
    """Run basic manipulation test."""
    parser = argparse.ArgumentParser(description="Step 2: Basic object manipulation test (relative actions).")
    parser.add_argument(
        "--prim-path",
        type=str,
        required=True,
        help="USD path to the prim to manipulate (e.g., '/Root/Meshes/kitchen_753/bowl_0000/Meshes/bowl_0000')",
    )
    parser.add_argument(
        "--action",
        type=str,
        required=True,
        choices=[
            "MOVE_RIGHT", "MOVE_LEFT", "MOVE_FORWARD", "MOVE_BACKWARD",
            "MOVE_UP", "MOVE_DOWN",
            "ROTATE_X", "ROTATE_Y", "ROTATE_Z",
            "NO_OP",
        ],
        help="Manipulation action type (relative to current pose).",
    )
    parser.add_argument(
        "--distance",
        type=float,
        default=None,
        help="Distance for MOVE_* actions (meters). Default: 0.2m",
    )
    parser.add_argument(
        "--angle",
        type=float,
        default=None,
        help="Angle for ROTATE_* actions (degrees). Default: 15°",
    )
    parser.add_argument(
        "--usd-path",
        type=str,
        default=None,
        help="Path to USD scene file. If None, uses default InteriorAgent scene.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no GUI).",
    )
    args = parser.parse_args()
    
    # Build action dictionary
    action: ManipulationActionDict = {"type": args.action}
    if args.action.startswith("MOVE_"):
        if args.distance is not None:
            action["distance"] = args.distance
    elif args.action.startswith("ROTATE_"):
        if args.angle is not None:
            action["angle"] = args.angle
    
    print("=" * 80)
    print("TEST: Basic Object Manipulation (Relative Actions)")
    print("=" * 80)
    print(f"Prim path: {args.prim_path}")
    print(f"Action: {action}")
    print()
    
    success = apply_manipulation_action(
        prim_path=args.prim_path,
        action=action,
        usd_path=args.usd_path,
        headless=args.headless,
    )
    
    if not success:
        print("✗ Manipulation test failed.")
        sys.exit(1)
    else:
        print("✓ Manipulation test succeeded.")
        print("\nCheck the output images to see before/after comparison.")


if __name__ == "__main__":
    main()

