#!/usr/bin/env python3
"""
Build VLM scene list for the *current* Converted contents after second-round egocentric filtering.

Inputs:
  - Converted root: all composed+rendered InternScenes-Gen scenes.
  - egocentric_bad_scenes_round2.json: scenes you marked as "不要" based on egocentric sheets.

Output:
  - vlm_scene_list_round2.json: JSON array, same schema as vlm_scenes_filtered.json:
        { "scene_id", "dataset", "room_type", "room_topology" }
    It contains every scene currently under Converted EXCEPT those in the egocentric-bad list.

Typical usage (from filter_test root):
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test
    python3 scene_lists/internscenes/build_vlm_scene_list_round2.py

Then run VLM scoring with:
    python3 internscenes/vlm_score_internscenes_gen.py \\
        --scene-list scene_lists/internscenes/vlm_scene_list_round2.json \\
        --output-dir vlm_scores/gemini \\
        --provider gemini \\
        --stage full \\
        --missing-only
"""

from __future__ import annotations

import json
from pathlib import Path


FILTER_TEST = Path(__file__).resolve().parent.parent.parent
CONVERTED_ROOT = Path(
    "/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
)
EGO_BAD_JSON = (
    FILTER_TEST
    / "visualization"
    / "egocentric_contact_sheets"
    / "egocentric_bad_scenes_round2.json"
)
OUT_JSON = FILTER_TEST / "scene_lists" / "internscenes" / "vlm_scene_list_round2.json"


def load_egocentric_bad_ids() -> set[str]:
    """Return set of scene_ids (room_type/scene_index) marked as bad in round2."""
    if not EGO_BAD_JSON.exists():
        return set()
    raw = json.loads(EGO_BAD_JSON.read_text(encoding="utf-8"))
    bad: set[str] = set()
    for entry in raw:
        room_type = entry.get("room_type")
        scene_index = entry.get("scene_id")
        if not room_type or scene_index is None:
            continue
        bad.add(f"{room_type}/{scene_index}")
    return bad


def main() -> None:
    if not CONVERTED_ROOT.exists():
        raise FileNotFoundError(f"Converted root not found: {CONVERTED_ROOT}")

    ego_bad = load_egocentric_bad_ids()
    print(f"[build-vlm-list] egocentric-bad (round2): {len(ego_bad)} scenes")

    entries: list[dict] = []
    total = 0
    skipped_bad = 0

    for room_dir in sorted(CONVERTED_ROOT.iterdir()):
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        for scene_dir in sorted(room_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            scene_index = scene_dir.name
            scene_id = f"{room_type}/{scene_index}"
            total += 1
            if scene_id in ego_bad:
                skipped_bad += 1
                continue
            entries.append(
                {
                    "scene_id": scene_id,
                    "dataset": "internscenes-gen",
                    "room_type": room_type,
                    "room_topology": "single-room",
                }
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[build-vlm-list] total_in_converted={total} "
        f"excluded_egocentric_bad={skipped_bad} "
        f"to_score={len(entries)}"
    )
    print(f"[build-vlm-list] Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()

