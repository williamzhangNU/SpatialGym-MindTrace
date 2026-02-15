"""
Build a FULL InternScenes scene (boxes for all objects) directly as USD,
using the official Real2Sim layout.json, without going through GLB/trimesh.

This avoids the previous GLB -> USD issues and should give you a complete,
visible scene in Isaac Sim.

Usage (run with Isaac Sim Python):

  cd /home/user/jingwen/SpatialGym/Navigation/data_converter/datasets/internscenes
  /home/user/isaacsim/python.sh build_internscene_bbox_usd.py \
      --layout-json /home/user/jingwen/Data/scene_assets/intern-scenes/InternScenes/data/Layout_info/scannet/scene0000_00/layout.json \
      --output-usd /home/user/jingwen/Data/scene_assets/intern-scenes/converted/scannet_scene0000_00/scene0000_00_bbox.usd
"""

import argparse
import json
import os
import re
from pathlib import Path

from isaacsim import SimulationApp


def _sanitize_name(category: str, idx: int) -> str:
    """
    Turn arbitrary category strings (may contain spaces, /, etc.)
    into a valid SdfPath token.
    """
    if not category:
        category = "object"
    # Replace invalid chars with underscore
    safe = re.sub(r"[^A-Za-z0-9_]", "_", category)
    # SdfPath tokens cannot start with a digit
    if safe and safe[0].isdigit():
        safe = f"_{safe}"
    return f"obj_{idx}_{safe}"


def build_bbox_scene(layout_json_path: str, output_usd_path: str) -> None:
    # Import pxr AFTER SimulationApp has been created (Isaac Sim requirement)
    from pxr import Usd, UsdGeom, Gf
    # Load instance infos from layout.json
    with open(layout_json_path, "r") as f:
        instances = json.load(f)

    if not instances:
        print(f"WARNING: No instances found in layout file: {layout_json_path}")

    output_dir = Path(output_usd_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create a new USD stage
    stage = Usd.Stage.CreateNew(str(output_usd_path))

    # Create a /World Xform as the root
    world_prim = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(world_prim)

    for idx, inst in enumerate(instances):
        try:
            bbox = inst.get("bbox", None)
            category = inst.get("category", "object")
            if bbox is None or len(bbox) < 6:
                continue

            # Center and size from bbox
            cx, cy, cz = bbox[0:3]
            sx, sy, sz = bbox[3:6]

            # Define a cube prim for this object
            name = _sanitize_name(category, idx)
            path = f"/World/{name}"
            cube = UsdGeom.Cube.Define(stage, path)

            # Use default Cube.size=2 and scale to match bbox extents (half-extents)
            xform = UsdGeom.Xformable(cube)
            xform.AddTranslateOp().Set(Gf.Vec3f(float(cx), float(cy), float(cz)))
            xform.AddScaleOp().Set(Gf.Vec3f(float(sx) / 2.0, float(sy) / 2.0, float(sz) / 2.0))
        except Exception as e:
            # 防止因为单个实例命名等问题直接把整场景写挂
            print(f"WARNING: failed to add instance {idx} ({category}): {e}")
            continue

    # Set Y-up or Z-up as needed (we keep Z-up default here)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    stage.Save()
    print(f"✓ BBox USD scene saved to: {output_usd_path}")
    print(f"  Total instances: {len(instances)}")


def main():
    parser = argparse.ArgumentParser(description="Build InternScenes bbox-only USD scene from layout.json")
    parser.add_argument(
        "--layout-json",
        type=str,
        required=True,
        help="Path to InternScenes Real2Sim layout.json (e.g., .../Layout_info/scannet/scene0000_00/layout.json)",
    )
    parser.add_argument(
        "--output-usd",
        type=str,
        required=True,
        help="Path to output USD file (will be created).",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.layout_json):
        print(f"ERROR: layout_json does not exist: {args.layout_json}")
        raise SystemExit(1)

    # Create a minimal SimulationApp so that pxr / USD APIs are available
    simulation_app = SimulationApp({"headless": True})

    try:
        build_bbox_scene(args.layout_json, args.output_usd)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()


