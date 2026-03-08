#!/home/user/.cache/cursor-usd-tools/bin/python
"""
Count object-like prims directly from USD stages.

This script intentionally does NOT use layout/label JSON files. It only inspects
the prim hierarchy that exists in the USD stage itself.
"""

from __future__ import annotations

import statistics
from pathlib import Path

from pxr import Usd


SAGE3D_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-3D").resolve()
INTERNSCENES_ROOT = Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted").resolve()
INTERIORAGENT_ROOT = Path("/home/user/jingwen/Data/scene_assets/InteriorAgent").resolve()
SCENESMITH_SCENE = Path("/home/user/jingwen/Data/scene_assets/scenesmith/Room/scene_000/mujoco/usd/scene_scene_000.usda").resolve()


INTERNSCENES_FIXED = {"wall", "floor", "ceiling", "door", "window", "light", "handle"}
INTERIORAGENT_FIXED = {
    "wall",
    "ceiling",
    "floor",
    "window",
    "door",
    "door_handle",
    "doorsill",
    "ceiling_light",
    "chandelier",
    "curtain",
    "wall_decoration",
    "painting",
    "range_hood",
    "mirror",
    "basin",
    "closestool",
}
SCENESMITH_FIXED = {
    "room_geometry",
    "wall_sconce",
    "semi_flush_light",
    "recessed_light",
    "smoke_detector",
    "canvas",
    "print",
    "art_print",
    "mirror",
}
SAGE3D_FIXED_MESH_PREFIX = {"Door", "Window", "SM"}


def summarize(scene_counts: list[tuple[str, int]]) -> dict[str, object]:
    values = [count for _, count in scene_counts]
    min_value = min(values)
    max_value = max(values)
    return {
        "scene_count": len(scene_counts),
        "mean": round(sum(values) / len(values), 4),
        "median": statistics.median(values),
        "min": min_value,
        "max": max_value,
        "min_scenes": [name for name, count in scene_counts if count == min_value][:10],
        "max_scenes": [name for name, count in scene_counts if count == max_value][:10],
    }


def print_summary(title: str, rule: str, summary: dict[str, object]) -> None:
    print(f"[{title}]")
    print(f"rule={rule}")
    for key, value in summary.items():
        print(f"{key}={value}")
    print()


def count_sage3d() -> None:
    stage_paths = sorted(SAGE3D_ROOT.glob("*/839920.usda"))
    # Fall back to all usda scene roots if naming differs.
    if not stage_paths:
        stage_paths = sorted(SAGE3D_ROOT.glob("*/*.usda"))

    mesh_counts: list[tuple[str, int]] = []
    xform_counts: list[tuple[str, int]] = []
    for path in stage_paths:
        stage = Usd.Stage.Open(str(path))
        if not stage:
            continue

        world = stage.GetPrimAtPath("/World")
        xforms = sum(1 for prim in stage.Traverse() if prim.GetTypeName() == "Xform")
        xform_counts.append((path.parent.name, xforms))

        collision = stage.GetPrimAtPath("/World/scene_collision")
        movable_mesh_count = 0
        if collision and collision.IsValid():
            for child in collision.GetChildren():
                prefix = child.GetName().split("_")[0]
                if prefix in SAGE3D_FIXED_MESH_PREFIX:
                    continue
                movable_mesh_count += 1
        mesh_counts.append((path.parent.name, movable_mesh_count))

    print_summary(
        "SAGE-3D USD",
        "No object-level Xform decomposition is present; use candidate movable Mesh prims under /World/scene_collision, excluding prefixes Door/Window/SM. Also report total Xform count separately.",
        summarize(mesh_counts),
    )
    print_summary(
        "SAGE-3D USD Xforms",
        "Total Xform prim count over the loaded stage.",
        summarize(xform_counts),
    )


def intern_category(name: str) -> str:
    if name in {"wall", "floor", "ceiling"}:
        return name
    parts = name.split("_")
    if len(parts) >= 3 and parts[0] == "":
        return parts[2].lower()
    return name.lower()


def count_internscenes() -> None:
    scene_counts_all: list[tuple[str, int]] = []
    scene_counts_movable: list[tuple[str, int]] = []

    for usd_path in sorted(INTERNSCENES_ROOT.glob("*/*/composed_scene.usd")):
        stage = Usd.Stage.Open(str(usd_path))
        if not stage:
            continue
        world = stage.GetPrimAtPath("/root/world")
        if not world or not world.IsValid():
            continue

        children = [child for child in world.GetChildren() if child.GetTypeName() == "Xform"]
        all_count = len(children)
        movable_count = sum(1 for child in children if intern_category(child.GetName()) not in INTERNSCENES_FIXED)
        scene_name = f"{usd_path.parent.parent.name}/{usd_path.parent.name}"
        scene_counts_all.append((scene_name, all_count))
        scene_counts_movable.append((scene_name, movable_count))

    print_summary(
        "InternScenes USD All Xforms",
        "Use direct child Xform prims under /root/world.",
        summarize(scene_counts_all),
    )
    print_summary(
        "InternScenes USD Candidate Movable",
        "Use direct child Xform prims under /root/world; exclude categories wall/floor/ceiling/door/window/light/handle based on prim names.",
        summarize(scene_counts_movable),
    )


def interior_prefix(name: str) -> str:
    if "_" not in name:
        return name.lower()
    return name.rsplit("_", 1)[0].lower()


def count_interioragent() -> None:
    scene_counts_all: list[tuple[str, int]] = []
    scene_counts_movable: list[tuple[str, int]] = []

    for usda_path in sorted(INTERIORAGENT_ROOT.glob("kujiale_*/*.usda")):
        stage = Usd.Stage.Open(str(usda_path))
        if not stage:
            continue
        meshes_scope = stage.GetPrimAtPath("/Root/Meshes")
        if not meshes_scope or not meshes_scope.IsValid():
            continue

        all_xforms = []
        movable_xforms = []
        for room_scope in meshes_scope.GetChildren():
            room_name = room_scope.GetName().lower()
            if room_name in {"wall", "floor", "ceiling", "other"}:
                continue
            for child in room_scope.GetChildren():
                if child.GetTypeName() != "Xform":
                    continue
                prefix = interior_prefix(child.GetName())
                all_xforms.append(child)
                if prefix not in INTERIORAGENT_FIXED:
                    movable_xforms.append(child)

        scene_counts_all.append((usda_path.parent.name, len(all_xforms)))
        scene_counts_movable.append((usda_path.parent.name, len(movable_xforms)))

    print_summary(
        "InteriorAgent USD All Xforms",
        "Use direct child Xform prims under /Root/Meshes/<room_scope>, excluding structural scopes wall/floor/ceiling/other.",
        summarize(scene_counts_all),
    )
    print_summary(
        "InteriorAgent USD Candidate Movable",
        "Use direct child Xform prims under /Root/Meshes/<room_scope>; exclude fixed prefixes such as wall/window/door/ceiling_light/etc.",
        summarize(scene_counts_movable),
    )


def scenesmith_type(name: str) -> str:
    parts = name.split("_")
    if len(parts) < 3:
        return name.lower()
    return "_".join(parts[1:-1]).lower()


def count_scenesmith() -> None:
    stage = Usd.Stage.Open(str(SCENESMITH_SCENE))
    geom = stage.GetPrimAtPath("/scene_scene_000/Geometry")
    children = [child for child in geom.GetChildren() if child.GetTypeName() == "Xform"]
    all_objects = [child for child in children if scenesmith_type(child.GetName()) != "room_geometry"]
    movable_objects = [child for child in all_objects if scenesmith_type(child.GetName()) not in SCENESMITH_FIXED]

    print_summary(
        "scenesmith USD All Xforms",
        "Use direct child Xform prims under /scene_scene_000/Geometry, excluding room_geometry.",
        summarize([("scene_000", len(all_objects))]),
    )
    print_summary(
        "scenesmith USD Candidate Movable",
        "Use direct child Xform prims under /scene_scene_000/Geometry; exclude fixed lighting/wall-decor object types.",
        summarize([("scene_000", len(movable_objects))]),
    )


def main() -> int:
    count_sage3d()
    count_internscenes()
    count_interioragent()
    count_scenesmith()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
