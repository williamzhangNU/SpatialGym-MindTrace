#!/usr/bin/env python3
"""
Best-effort object-count statistics for several scene datasets.

The datasets do not expose the same notion of "movable object", so this script
uses dataset-specific heuristics and prints the rule used for each dataset.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path


SAGE3D_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-3D").resolve()
INTERNSCENES_ROOT = Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Layout_info").resolve()
INTERIORAGENT_ROOT = Path("/home/user/jingwen/Data/scene_assets/InteriorAgent").resolve()
SCENESMITH_GEOMETRY = Path(
    "/home/user/jingwen/Data/scene_assets/scenesmith/Room/scene_000/mujoco/usd/Payload/Geometry.usda"
).resolve()

SAGE3D_EXCLUDE = {
    "wall",
    "ceiling",
    "floor",
    "window",
    "door",
    "downlights",
    "spotlight",
    "chandelier",
    "curtain",
    "decorative painting",
    "wall design",
}

INTERNSCENES_EXCLUDE = {
    "door",
    "window",
    "light",
    "handle",
    "sink",
    "toilet",
    "bathtub",
    "oven",
    "faucet",
    "dishwasher",
    "refrigerator",
    "microwave",
    "mirror",
    "picture",
}

INTERIORAGENT_EXCLUDE_PREFIXES = {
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

SCENESMITH_EXCLUDE_TYPES = {
    "wall_sconce",
    "semi_flush_light",
    "recessed_light",
    "smoke_detector",
    "canvas",
    "print",
    "art_print",
    "mirror",
}


def summarize(values: list[int]) -> dict[str, float | int]:
    return {
        "scene_count": len(values),
        "mean": round(sum(values) / len(values), 4),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def count_sage3d() -> tuple[dict[str, float | int], str]:
    counts: list[int] = []
    for labels_path in sorted(SAGE3D_ROOT.glob("*/labels.json")):
        items = json.loads(labels_path.read_text(encoding="utf-8"))
        count = sum(1 for item in items if item.get("label") not in SAGE3D_EXCLUDE)
        counts.append(count)
    rule = (
        "Use labels.json instance labels; exclude architectural/fixed classes "
        f"{sorted(SAGE3D_EXCLUDE)}."
    )
    return summarize(counts), rule


def count_internscenes() -> tuple[dict[str, float | int], str]:
    counts: list[int] = []
    for layout_path in sorted(INTERNSCENES_ROOT.glob("*/*/layout.json")):
        items = json.loads(layout_path.read_text(encoding="utf-8"))
        count = sum(1 for item in items if item.get("category", "").lower() not in INTERNSCENES_EXCLUDE)
        counts.append(count)
    rule = (
        "Use Layout_info/*/*/layout.json entries; exclude fixed openings/fixtures "
        f"{sorted(INTERNSCENES_EXCLUDE)}."
    )
    return summarize(counts), rule


def count_interioragent() -> tuple[dict[str, float | int], str]:
    counts: list[int] = []
    for usda_path in sorted(INTERIORAGENT_ROOT.glob("kujiale_*/*.usda")):
        text = usda_path.read_text(encoding="utf-8", errors="replace")
        prefixes = re.findall(r'def Xform "([^"]+?)_\d+"', text)
        count = sum(1 for prefix in prefixes if prefix not in INTERIORAGENT_EXCLUDE_PREFIXES)
        counts.append(count)
    rule = (
        "Use object Xform prefixes from *.usda; exclude structural/fixed prefixes "
        f"{sorted(INTERIORAGENT_EXCLUDE_PREFIXES)}."
    )
    return summarize(counts), rule


def scenesmith_object_type(name: str) -> str:
    parts = name.split("_")
    if len(parts) < 3:
        return name
    return "_".join(parts[1:-1])


def count_scenesmith_scene000() -> tuple[dict[str, int], str]:
    text = SCENESMITH_GEOMETRY.read_text(encoding="utf-8", errors="replace")
    top_level_names = re.findall(r'^ {8}def Xform "([^"]+)"$', text, flags=re.MULTILINE)
    object_names = [name for name in top_level_names if name != "scene_scene_000"]
    object_types = [scenesmith_object_type(name) for name in object_names]
    movable_count = sum(1 for obj_type in object_types if obj_type not in SCENESMITH_EXCLUDE_TYPES)
    rule = (
        "Use top-level object Xforms in scene_000 Geometry.usda; exclude fixed lighting/wall decor "
        f"{sorted(SCENESMITH_EXCLUDE_TYPES)}."
    )
    return {
        "scene_count": 1,
        "top_level_object_count": len(object_names),
        "candidate_movable_count": movable_count,
    }, rule


def main() -> int:
    sage3d_stats, sage3d_rule = count_sage3d()
    intern_stats, intern_rule = count_internscenes()
    interior_stats, interior_rule = count_interioragent()
    scenesmith_stats, scenesmith_rule = count_scenesmith_scene000()

    print("[SAGE-3D]")
    print("rule=" + sage3d_rule)
    for key, value in sage3d_stats.items():
        print(f"{key}={value}")
    print()

    print("[InternScenes_Gen]")
    print("rule=" + intern_rule)
    for key, value in intern_stats.items():
        print(f"{key}={value}")
    print()

    print("[InteriorAgent]")
    print("rule=" + interior_rule)
    for key, value in interior_stats.items():
        print(f"{key}={value}")
    print()

    print("[scenesmith scene_000]")
    print("rule=" + scenesmith_rule)
    for key, value in scenesmith_stats.items():
        print(f"{key}={value}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
