"""
List all asset files needed for a single InternScenes Real2Sim scene.

Given a layout.json (e.g. scannet/scene0000_00/layout.json), this script:
- Parses all instances
- Collects unique model_uids
- Maps each uid to the expected path under data/asset_library/...

Usage:
  cd /home/user/jingwen/SpatialGym/Navigation/data_converter
  python3 list_internscene_assets_for_scene.py \
      --layout-json /home/user/jingwen/Data/scene_assets/intern-scenes/InternScenes/data/Layout_info/scannet/scene0000_00/layout.json \
      --output-json /home/user/jingwen/Data/scene_assets/intern-scenes/scene0000_00_assets.json

The output JSON will contain, for that scene:
- scene_name
- layout_json path
- unique_uids (list of model_uids)
- assets: list of {uid, expected_path, source}
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple


def uid_to_path(uid: str, root: str) -> Tuple[str, str]:
    """
    Map a model_uid to (source_name, expected_path_under_root).
    This mirrors the logic in InternScenes_Real2Sim.compose_scenes.AssetMeshLoader.get_mesh_path.
    """
    if uid.startswith("objaverse/"):
        return "objaverse", os.path.join(root, uid + ".glb")
    if uid.startswith("objaverse_old/"):
        return "objaverse_old", os.path.join(root, uid + ".glb")
    if uid.startswith("partnet_mobility/"):
        # partnet_mobility/<id>/whole.glb
        return "partnet_mobility", os.path.join(root, uid, "whole.glb")
    if uid.startswith("3D-FUTURE-model"):
        return "3D-FUTURE-model", os.path.join(root, uid + ".glb")
    if uid.startswith("hssd-models"):
        return "hssd-models", os.path.join(root, uid + ".glb")
    if uid.startswith("gen_assets"):
        return "gen_assets", os.path.join(root, uid + ".glb")
    if uid.startswith("gr100"):
        return "gr100", os.path.join(root, uid + ".glb")
    return "unknown", os.path.join(root, uid)


def list_assets_for_layout(layout_json_path: str, asset_root: str) -> Dict:
    layout_json_path = os.path.abspath(layout_json_path)
    with open(layout_json_path, "r") as f:
        instances = json.load(f)

    # Derive a simple scene_name from the relative path inside Layout_info
    # e.g. .../Layout_info/scannet/scene0000_00/layout.json -> scannet/scene0000_00
    rel = layout_json_path
    scene_name = Path(layout_json_path).parent.name
    parent_name = Path(layout_json_path).parents[1].name  # e.g. scannet
    scene_name = f"{parent_name}/{scene_name}"

    uids = sorted(
        {inst["model_uid"] for inst in instances if isinstance(inst.get("model_uid"), str) and inst["model_uid"]}
    )

    assets: List[Dict] = []
    for uid in uids:
        source, path = uid_to_path(uid, asset_root)
        assets.append(
            {
                "uid": uid,
                "source": source,
                "expected_path": path,
            }
        )

    return {
        "scene_name": scene_name,
        "layout_json": layout_json_path,
        "asset_root": os.path.abspath(asset_root),
        "unique_uid_count": len(uids),
        "unique_uids": uids,
        "assets": assets,
    }


def main():
    parser = argparse.ArgumentParser(description="List required asset files for an InternScenes Real2Sim scene.")
    parser.add_argument(
        "--layout-json",
        type=str,
        required=True,
        help="Path to layout.json (e.g. .../Layout_info/scannet/scene0000_00/layout.json)",
    )
    parser.add_argument(
        "--asset-root",
        type=str,
        default="/home/user/jingwen/Data/scene_assets/intern-scenes/InternScenes/data/asset_library",
        help="Root directory where assets_library will live (default matches your InternScenes clone).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="If provided, save the asset list to this JSON file; otherwise print to stdout.",
    )
    args = parser.parse_args()

    result = list_assets_for_layout(args.layout_json, args.asset_root)

    if args.output_json:
        out_path = os.path.abspath(args.output_json)
        out_dir = os.path.dirname(out_path)
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"✓ Asset list saved to: {out_path}")
        print(f"  Scene: {result['scene_name']}")
        print(f"  Unique model_uids: {result['unique_uid_count']}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


