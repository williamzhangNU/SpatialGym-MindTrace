#!/usr/bin/env python3
"""
Generate VLM scene list: all InternScenes in Converted (bedroom, diningroom, livingroom)
that have complete renders (top + corner_ne + egocentric), EXCLUDING scenes in
rerender_egocentric_list.json (bad egocentric QC). No per-type limit by default.

Also clears vlm_scores/gemini/{bedroom,diningroom,livingroom} so VLM run starts fresh.

Usage:
  cd /home/user/jingwen/SpatialGym/Navigation/filter_test
  python temp/gen_vlm_scene_list.py
  python temp/gen_vlm_scene_list.py --max-per-type 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FILTER_TEST = Path("/home/user/jingwen/SpatialGym/Navigation/filter_test")
CONVERTED_ROOT = Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted")
EXCLUDE_LIST = FILTER_TEST / "visualization/egocentric_contact_sheets/rerender_egocentric_list.json"
GEMINI_ROOT = FILTER_TEST / "vlm_scores/gemini"
ROOM_TYPES = ["bedroom", "diningroom", "livingroom"]

parser = argparse.ArgumentParser(description="Generate VLM scene list excluding bad egocentric.")
parser.add_argument("--max-per-type", type=int, default=0, help="Max scenes per room type (0=no limit)")
parser.add_argument("--output", type=str, default=None, help="Output JSON path (default: scene_lists/internscenes/vlm_scenes_filtered.json)")
parser.add_argument("--no-clear-gemini", action="store_true", help="Do NOT clear old bedroom/diningroom/livingroom in gemini")
args = parser.parse_args()


def main() -> None:
    exclude = set()
    if EXCLUDE_LIST.exists():
        data = json.loads(EXCLUDE_LIST.read_text(encoding="utf-8"))
        exclude = set(data.get("scenes_to_rerender", []))
        print(f"[exclude] Loaded {len(exclude)} scenes from {EXCLUDE_LIST.name}")
    else:
        print(f"[warn] Exclude list not found: {EXCLUDE_LIST}")

    scenes: list[dict] = []
    for room_type in ROOM_TYPES:
        room_dir = CONVERTED_ROOT / room_type
        if not room_dir.is_dir():
            continue
        room_count = 0
        for scene_dir in sorted(room_dir.iterdir(), key=lambda p: p.name):
            if not scene_dir.is_dir():
                continue
            if args.max_per_type > 0 and room_count >= args.max_per_type:
                break
            scene_id = scene_dir.name
            key = f"{room_type}/{scene_id}"
            if key in exclude:
                continue
            renders = scene_dir / "renders"
            if not (renders / "top.png").exists():
                continue
            if not (renders / "corner_ne.png").exists():
                continue
            if not (renders / "egocentric.png").exists():
                continue
            scenes.append({
                "scene_id": key,
                "dataset": "internscenes-gen",
                "room_type": room_type,
                "room_topology": "single-room",
            })
            room_count += 1
        exc_n = len([k for k in exclude if k.startswith(room_type + "/")])
        print(f"  {room_type}: {room_count} scenes (excluded {exc_n})")

    out_path = Path(args.output) if args.output else FILTER_TEST / "scene_lists/internscenes/vlm_scenes_filtered.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scenes, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[output] Wrote {len(scenes)} scenes to {out_path}")

    if not args.no_clear_gemini and GEMINI_ROOT.exists():
        for rt in ROOM_TYPES:
            d = GEMINI_ROOT / rt
            if d.is_dir():
                for f in d.iterdir():
                    if f.suffix == ".json":
                        f.unlink()
                print(f"[clear] Removed JSONs from {d}")
        print("[clear] vlm_scores/gemini bedroom/diningroom/livingroom cleared for fresh VLM run")

    print("\nRun VLM:")
    print(f"  cd {FILTER_TEST}")
    print(f"  python internscenes/vlm_score_internscenes_gen.py \\")
    print(f"    --scene-list {out_path} \\")
    print(f"    --output-dir vlm_scores/gemini \\")
    print(f"    --provider gemini \\")
    print(f"    --stage full")


if __name__ == "__main__":
    main()
