#!/usr/bin/env python3
"""
Scan InternScenes-Gen layout.json files and report all object categories.

By default, only scenes listed in final_120_index.json are included (full Layout_info).

Pure Python (no Isaac Sim). Use this to build an allow-list for object sampling.

Examples:
    python list_categories.py
    python list_categories.py --root /path/to/Layout_info --scene-index /path/to/index.json
    python list_categories.py --scan-all-layouts
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_scene_ids_from_index(index_path: Path) -> list[str]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    ids = data.get("scene_ids")
    if not isinstance(ids, list):
        raise ValueError(f"{index_path}: expected 'scene_ids' list, got {type(ids)}")
    out: list[str] = []
    for x in ids:
        s = str(x).strip()
        if s:
            out.append(s)
    return out


def collect_categories_for_scenes(
    layout_root: Path,
    scene_ids: list[str],
) -> tuple[Counter[str], dict[str, Counter[str]], list[str], list[str]]:
    """
    Return (global_counts, per_scene, scenes_read, scenes_missing_layout).

    scene_id format: "<room_type>/<scene_index>" e.g. bedroom/10028.
    """
    global_counts: Counter[str] = Counter()
    per_scene: dict[str, Counter[str]] = {}
    scenes_read: list[str] = []
    scenes_missing: list[str] = []

    for scene_id in scene_ids:
        parts = scene_id.split("/", 1)
        if len(parts) != 2:
            scenes_missing.append(scene_id)
            continue
        room_type, scene_index = parts
        layout_path = layout_root / room_type / scene_index / "layout.json"
        if not layout_path.is_file():
            scenes_missing.append(scene_id)
            continue

        data = json.loads(layout_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected list in {layout_path}, got {type(data)}")

        scene_counter: Counter[str] = Counter()
        for obj in data:
            if not isinstance(obj, dict):
                continue
            raw = obj.get("category", "")
            name = str(raw).strip().lower()
            if not name:
                name = "(empty)"
            scene_counter[name] += 1

        per_scene[scene_id] = scene_counter
        global_counts.update(scene_counter)
        scenes_read.append(scene_id)

    return global_counts, per_scene, scenes_read, scenes_missing


def collect_categories_all_layouts(
    layout_root: Path,
) -> tuple[Counter[str], dict[str, Counter[str]]]:
    """Scan every */*/layout.json under layout_root (legacy behavior)."""
    global_counts: Counter[str] = Counter()
    per_scene: dict[str, Counter[str]] = {}

    layout_files = sorted(layout_root.glob("*/*/layout.json"))
    if not layout_files:
        raise FileNotFoundError(f"No layout.json under {layout_root} (expected */*/layout.json)")

    for layout_path in layout_files:
        rel = str(layout_path.parent.relative_to(layout_root))
        data = json.loads(layout_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected list in {layout_path}, got {type(data)}")

        scene_counter: Counter[str] = Counter()
        for obj in data:
            if not isinstance(obj, dict):
                continue
            raw = obj.get("category", "")
            name = str(raw).strip().lower()
            if not name:
                name = "(empty)"
            scene_counter[name] += 1

        per_scene[rel] = scene_counter
        global_counts.update(scene_counter)

    return global_counts, per_scene


_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_LAYOUT_ROOT = "/home/user/jingwen/Data/InternScenes_Gen/Layout_info"
_DEFAULT_SCENE_INDEX = str(
    _THIS_DIR.parent.parent
    / "filter_test"
    / "visualization"
    / "internscenes"
    / "final_120"
    / "final_120_index.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="List categories from InternScenes-Gen layout.json files.")
    parser.add_argument(
        "--root",
        type=str,
        default=_DEFAULT_LAYOUT_ROOT,
        help="Layout_info root containing <room_type>/<scene_id>/layout.json",
    )
    parser.add_argument(
        "--scene-index",
        type=str,
        default=_DEFAULT_SCENE_INDEX,
        help="JSON with 'scene_ids' list (ignored if --scan-all-layouts).",
    )
    parser.add_argument(
        "--scan-all-layouts",
        action="store_true",
        help="Scan every */*/layout.json under --root instead of using --scene-index.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="JSON path (default: outputs/category_inventory.json)",
    )
    parser.add_argument(
        "--list-file",
        type=str,
        default="",
        help="Text path, one category per line (default: outputs/category_inventory.txt)",
    )
    args = parser.parse_args()

    layout_root = Path(args.root).expanduser().resolve()
    this_dir = Path(__file__).resolve().parent
    out_dir = this_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_json = Path(args.output).expanduser().resolve() if args.output else (out_dir / "category_inventory.json")
    if args.list_file:
        out_list = Path(args.list_file).expanduser().resolve()
    elif args.output:
        out_list = out_json.with_suffix(".txt")
    else:
        out_list = out_dir / "category_inventory.txt"

    if args.scan_all_layouts:
        global_counts, per_scene = collect_categories_all_layouts(layout_root)
        scenes_read = sorted(per_scene.keys())
        scenes_missing: list[str] = []
        index_path_str = ""
        requested_count = len(scenes_read)
    else:
        index_path = Path(args.scene_index).expanduser().resolve()
        if not index_path.is_file():
            raise FileNotFoundError(f"Scene index not found: {index_path}")
        scene_ids = load_scene_ids_from_index(index_path)
        global_counts, per_scene, scenes_read, scenes_missing = collect_categories_for_scenes(
            layout_root, scene_ids
        )
        index_path_str = str(index_path)
        requested_count = len(scene_ids)

    categories_sorted = sorted(global_counts.items(), key=lambda x: (-x[1], x[0]))
    payload: dict = {
        "layout_root": str(layout_root),
        "unique_category_count": len(global_counts),
        "categories": [{"name": name, "count": count} for name, count in categories_sorted],
        "per_scene": {k: dict(v.most_common()) for k, v in sorted(per_scene.items())},
    }
    if args.scan_all_layouts:
        payload["mode"] = "scan_all_layouts"
        payload["layout_file_count"] = len(scenes_read)
    else:
        payload["mode"] = "scene_index"
        payload["scene_index"] = index_path_str
        payload["requested_scene_count"] = requested_count
        payload["scenes_with_layout"] = len(scenes_read)
        payload["scenes_missing_layout"] = scenes_missing

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [name for name, _ in sorted(global_counts.items(), key=lambda x: x[0])]
    out_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"layout_root={layout_root}")
    if args.scan_all_layouts:
        print(f"mode=scan_all_layouts, layout files={len(scenes_read)}")
    else:
        print(f"mode=scene_index, index={index_path_str}")
        print(f"requested_scenes={requested_count}, read={len(scenes_read)}, missing_layout={len(scenes_missing)}")
        if scenes_missing:
            print("missing (first 20):", ", ".join(scenes_missing[:20]))
            if len(scenes_missing) > 20:
                print(f"... and {len(scenes_missing) - 20} more")
    print(f"Wrote {out_json}")
    print(f"Wrote {out_list}")
    print(f"Unique categories: {len(global_counts)}")
    for name, count in categories_sorted:
        print(f"  {count:4d}  {name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
