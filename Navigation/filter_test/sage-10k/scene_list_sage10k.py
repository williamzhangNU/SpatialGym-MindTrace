#!/usr/bin/env python3
"""
List candidate SAGE-10k scenes for filtering / rendering / VLM scoring.

This mirrors the InternScenes scene-list workflow:
- inspect scene folders only
- write one JSON list with per-scene metadata
- record enough flags so later stages can skip incomplete scenes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


DEFAULT_SCENES_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-10k/scenes").resolve()
DEFAULT_OUTPUT = Path(
    "/home/user/jingwen/SpatialGym/Navigation/filter_test/scene_lists/sage-10k/sage10k_scenes_first50.json"
).resolve()


def find_layout_json(scene_dir: Path) -> Path | None:
    candidates = sorted(scene_dir.glob("layout_*.json"))
    if not candidates:
        return None
    return candidates[0]


def read_room_type(layout_path: Path | None) -> str:
    if layout_path is None or not layout_path.exists():
        return "unknown"
    try:
        data = json.loads(layout_path.read_text(encoding="utf-8"))
        rooms = data.get("rooms") or []
        if rooms and isinstance(rooms[0], dict):
            return str(rooms[0].get("room_type") or "unknown")
    except Exception:
        return "unknown"
    return "unknown"


def find_scenes(
    scenes_root: Path,
    max_scenes: int,
    require_usda: bool,
    require_render: bool,
) -> List[Dict]:
    scenes: List[Dict] = []

    scene_dirs = sorted([p for p in scenes_root.iterdir() if p.is_dir()])
    if not scene_dirs:
        raise RuntimeError(f"No scene directories found under {scenes_root}")

    for scene_dir in scene_dirs:
        scene_id = scene_dir.name
        layout_path = find_layout_json(scene_dir)
        composed_usda_path = scene_dir / "scene_composed.usda"
        render_dir = scene_dir / "render"
        render_top = render_dir / "top.png"
        render_ne = render_dir / "corner_ne.png"
        render_sw = render_dir / "corner_sw.png"

        has_layout = layout_path is not None and layout_path.exists()
        has_composed_usda = composed_usda_path.exists()
        has_render_dir = render_dir.exists()
        has_render_triplet = render_top.exists() and render_ne.exists() and render_sw.exists()

        if require_usda and not has_composed_usda:
            continue
        if require_render and not has_render_triplet:
            continue

        room_type = read_room_type(layout_path)
        scenes.append(
            {
                "scene_id": scene_id,
                "dataset": "sage-10k",
                "room_type": room_type,
                "room_topology": "single-room",
                "layout_path": str(layout_path) if layout_path else "",
                "composed_usda_path": str(composed_usda_path),
                "render_dir": str(render_dir),
                "flags": {
                    "has_layout": has_layout,
                    "has_composed_usda": has_composed_usda,
                    "has_render_dir": has_render_dir,
                    "has_render_triplet": has_render_triplet,
                },
            }
        )
        if max_scenes > 0 and len(scenes) >= max_scenes:
            break

    return scenes


def main() -> None:
    parser = argparse.ArgumentParser(description="List SAGE-10k scenes for filtering.")
    parser.add_argument(
        "--scenes-root",
        type=str,
        default=str(DEFAULT_SCENES_ROOT),
        help="Path to SAGE-10k scenes root.",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=50,
        help="Maximum number of scenes to include (default: 50, <=0 means all).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--allow-missing-usda",
        action="store_true",
        help="Include scenes even if scene_composed.usda is missing.",
    )
    parser.add_argument(
        "--allow-missing-render",
        action="store_true",
        help="Include scenes even if render/{top,corner_ne,corner_sw}.png is missing.",
    )
    args = parser.parse_args()

    scenes_root = Path(args.scenes_root).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not scenes_root.is_dir():
        raise RuntimeError(f"Scenes root not found: {scenes_root}")

    scenes = find_scenes(
        scenes_root=scenes_root,
        max_scenes=int(args.max_scenes),
        require_usda=not args.allow_missing_usda,
        require_render=not args.allow_missing_render,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scenes, indent=2), encoding="utf-8")

    print(f"Wrote {len(scenes)} scenes to {output_path}")


if __name__ == "__main__":
    main()
