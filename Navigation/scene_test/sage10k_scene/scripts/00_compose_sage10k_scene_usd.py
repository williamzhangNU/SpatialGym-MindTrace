"""
Compose one SAGE-10k scene USD from per-part USD files in a scene folder.

The generated file is a lightweight USD stage that references each part USD.
"""

import argparse
import os
from typing import List

from pxr import Usd, UsdGeom


def _find_part_usd_files(scene_dir: str, output_path: str) -> List[str]:
    files = []
    output_abs = os.path.abspath(output_path)
    for name in sorted(os.listdir(scene_dir)):
        if not name.endswith(".usd"):
            continue
        path = os.path.abspath(os.path.join(scene_dir, name))
        if path == output_abs:
            continue
        files.append(path)
    return files


def compose_scene(scene_dir: str, output_path: str) -> str:
    scene_dir = os.path.abspath(scene_dir)
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    part_files = _find_part_usd_files(scene_dir, output_path)
    if not part_files:
        raise RuntimeError(f"No part USD files found in scene dir: {scene_dir}")

    composed = Usd.Stage.CreateNew(output_path)
    UsdGeom.SetStageUpAxis(composed, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(composed, "/World")
    composed.SetDefaultPrim(world.GetPrim())

    sublayers = [os.path.relpath(path, os.path.dirname(output_path)) for path in part_files]
    root_layer = composed.GetRootLayer()
    root_layer.subLayerPaths = sublayers

    root_layer.Save()
    print(f"Composed sublayers: {len(sublayers)}")
    print(f"Output USD: {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compose one SAGE-10k scene USD from part USD files")
    parser.add_argument(
        "--scene_dir",
        type=str,
        required=True,
        help="Scene folder that contains part USD files.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Output composed USD path. Default: <scene_dir>/scene_composed.usda",
    )
    args = parser.parse_args()

    output_path = args.output_path
    if output_path is None:
        output_path = os.path.join(os.path.abspath(args.scene_dir), "scene_composed.usda")

    compose_scene(args.scene_dir, output_path)


