#!/usr/bin/env python3
"""
Compute camera poses for a single InternScenes-Gen scene and save them to JSON.

This script does **not** render images – it only:
1) Locates the composed USD for a given scene_id (e.g. "bathroom/0")
2) Loads the corresponding StructureMesh.glb for that scene
3) Uses the StructureMesh bounding box to compute:
   - room center and extents
   - approximated floor and ceiling heights
4) Generates three camera views:
   - top:        global top-down view
   - corner_ne:  oblique view from one corner towards the center
   - egocentric: human-eye-level view looking horizontally toward the center
5) Writes a JSON file with these camera poses under the Converted scene folder.

Later, a separate Isaac Sim script can read this JSON and actually render RGB
images using these poses. For now we focus on getting the geometry logic and
output structure right, using trimesh and the Gen StructureMesh data.

Typical usage (single scene test):

    cd /home/user/jingwen/SpatialGym/Navigation/filter_test

    python render_internscenes_gen_single.py \\
        --scene-id bathroom/0

By default this expects:
- USD path:
    /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted/bathroom/0/composed_scene.usd
- It writes:
    /home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted/bathroom/0/renders/camera_poses.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import trimesh


def make_camera_poses_from_bounds(
    bounds_min,
    bounds_max,
    scene_id: str,
) -> Dict[str, Any]:
    """
    Given an axis-aligned bounding box, create three camera poses:

    - top:        top-down view from above center
    - corner_ne:  oblique view from one corner
    - egocentric: human-eye-level view looking horizontally toward the center

    We assume Z-up convention (typical for Isaac Sim).
    """
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    cz = (bounds_min[2] + bounds_max[2]) * 0.5

    ex = bounds_max[0] - bounds_min[0]
    ey = bounds_max[1] - bounds_min[1]
    ez = bounds_max[2] - bounds_min[2]

    max_extent_xy = max(ex, ey)
    z_max = bounds_max[2]

    # Top view: higher above the room to capture the full layout
    # Increase height so that even elongated rooms fit comfortably in view.
    top_cam_z = z_max + 2.0 * max_extent_xy
    top_position = [cx, cy, top_cam_z]
    top_target = [cx, cy, cz]
    top_up = [0.0, 1.0, 0.0]  # Y-up in view plane, Z-up in world

    # Corner views: lower height so room content is centered in frame, not at bottom.
    corner_cam_z = z_max + 0.4 * max_extent_xy
    inset_x = 0.45 * ex
    inset_y = 0.45 * ey
    corner_sw_pos = [cx - inset_x, cy - inset_y, corner_cam_z]

    # Look toward middle-lower part of room so walls/furniture fill the frame.
    target_z = cz + 0.2 * ez
    corner_target = [cx, cy, target_z]
    corner_up = [0.0, 0.0, 1.0]      # Z-up

    # Egocentric: same viewpoint as corner_sw (camera at that corner, looking toward center),
    # 1.7m height, level. Inside room with inset, pushed 40% toward center.
    ego_inset = 0.5
    ego_x = bounds_max[0] - ego_inset
    ego_y = bounds_max[1] - ego_inset
    ego_x = ego_x - 0.3 * (ego_x - cx)
    ego_y = ego_y - 0.3 * (ego_y - cy)
    eye_z = min(max(bounds_min[2] + 1.7, bounds_min[2] + 0.5), z_max - 0.2)
    ego_position = [ego_x, ego_y, eye_z]
    ego_target = [cx, cy, eye_z]
    ego_up = [0.0, 0.0, 1.0]

    poses: Dict[str, Any] = {
        "scene_id": scene_id,
        "bbox": {
            "min": [bounds_min[0], bounds_min[1], bounds_min[2]],
            "max": [bounds_max[0], bounds_max[1], bounds_max[2]],
            "center": [cx, cy, cz],
            "extents": [ex, ey, ez],
        },
        "cameras": [
            {
                "view_id": "top",
                "position": top_position,
                "target": top_target,
                "up": top_up,
            },
            {
                "view_id": "corner_ne",
                "position": corner_sw_pos,  # placed at SW, looking NE
                "target": corner_target,
                "up": corner_up,
            },
            {
                "view_id": "egocentric",
                "position": ego_position,
                "target": ego_target,
                "up": ego_up,
            },
        ],
    }

    return poses


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute camera poses for a single InternScenes-Gen scene and save to JSON."
    )
    parser.add_argument(
        "--scene-id",
        type=str,
        required=True,
        help="Scene id, e.g. 'bathroom/0' or 'livingroom/5000'.",
    )
    parser.add_argument(
        "--converted-root",
        type=str,
        default="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted",
        help="Root directory where composed_scene.usd for InternScenes-Gen are stored.",
    )
    parser.add_argument(
        "--layout-info-root",
        type=str,
        default="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info",
        help="Root directory for InternScenes-Gen/Layout_info (for StructureMesh).",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="camera_poses.json",
        help="Filename for the camera pose JSON inside the scene's renders/ folder.",
    )

    args = parser.parse_args()

    scene_id = args.scene_id
    converted_root = Path(args.converted_root).resolve()
    layout_info_root = Path(args.layout_info_root).resolve()

    # Parse room_type and scene_index from scene_id like "bathroom/0"
    try:
        room_type, scene_index = scene_id.split("/", 1)
    except ValueError:
        raise ValueError(f"scene-id must be of form '<room_type>/<scene_index>', got: {scene_id}")

    scene_dir = converted_root / room_type / scene_index
    usd_path = scene_dir / "composed_scene.usd"
    if not usd_path.exists():
        raise FileNotFoundError(f"USD file not found for scene {scene_id}: {usd_path}")

    # StructureMesh path from Layout_info
    struct_mesh_path = (
        layout_info_root / room_type / scene_index / "StructureMesh" / "StructureMesh.glb"
    )
    if not struct_mesh_path.exists():
        raise FileNotFoundError(f"StructureMesh.glb not found for scene {scene_id}: {struct_mesh_path}")

    print(f"[render-poses] Scene id: {scene_id}")
    print(f"[render-poses] USD path: {usd_path}")
    print(f"[render-poses] StructureMesh: {struct_mesh_path}")

    # Load StructureMesh with trimesh and compute bounding box
    mesh = trimesh.load(str(struct_mesh_path))
    # For both Trimesh and Scene, bounding_box gives an axis-aligned box
    bbox = mesh.bounding_box
    bounds = bbox.bounds  # shape (2, 3)
    bounds_min = bounds[0].tolist()
    bounds_max = bounds[1].tolist()

    poses = make_camera_poses_from_bounds(bounds_min, bounds_max, scene_id)

    # Output directory: Converted/<room_type>/<scene_index>/renders/
    renders_dir = scene_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    output_path = renders_dir / args.output_name

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(poses, f, indent=2)

    print(f"[render-poses] Wrote camera poses to {output_path}")


if __name__ == "__main__":
    main()

