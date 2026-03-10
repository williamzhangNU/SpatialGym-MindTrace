#!/usr/bin/env python3
"""
Build round-2 InternScenes metadata after:
  - New batch added to Converted
  - Second-round egocentric filtering (egocentric_bad_scenes_round2.json)
  - VLM scoring with vlm_score_internscenes_gen.py (provider=gemini).

This script scans the *current* Converted directory and, for each scene:
  - Marks whether it was excluded by your second egocentric pass.
  - Reads VLM scores from vlm_scores/gemini/<room_type>/<scene_index>.json (if present).
  - Computes a 'kept' flag for ROUND-2 using the NEW rule you requested:
        kept = (not egocentric_round2_bad) and plausibility_pass and color_pass and avg_score_higher > 8.0

Output:
  scene_lists/internscenes/internscenes_round2_metadata.json

The output keeps everything in Converted (no deletions); it's just a metadata snapshot
similar to internscenes_ever_downloaded.json but specific to this round.

Typical usage (AFTER VLM scoring has finished):
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test
    python3 scene_lists/internscenes/build_internscenes_round2_metadata.py
"""

from __future__ import annotations

import json
from pathlib import Path


FILTER_TEST = Path(__file__).resolve().parent.parent.parent
CONVERTED_ROOT = Path(
    "/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted"
)
# Second-round VLM scores live under internscenes/vlm_scores/gemini
VLM_ROOT = (
    FILTER_TEST
    / "internscenes"
    / "vlm_scores"
    / "gemini"
)
EGO_BAD_JSON = (
    FILTER_TEST
    / "visualization"
    / "egocentric_contact_sheets"
    / "egocentric_bad_scenes_round2.json"
)
OUT_JSON = (
    FILTER_TEST
    / "scene_lists"
    / "internscenes"
    / "internscenes_round2_metadata.json"
)
# For round-2 we treat \"kept\" as: avg_score_higher > KEEP_AVG_THRESHOLD (strictly greater than 8.0).
KEEP_AVG_THRESHOLD = 8.0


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
        raise FileNotFoundError(f"Converted not found: {CONVERTED_ROOT}")

    ego_bad = load_egocentric_bad_ids()
    print(f"[round2-meta] egocentric-bad (round2): {len(ego_bad)} scenes")

    entries: list[dict] = []
    total = 0
    egocentric_bad_count = 0
    with_vlm_count = 0
    kept_count = 0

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
            is_ego_bad = scene_id in ego_bad
            if is_ego_bad:
                egocentric_bad_count += 1

            vlm_path = VLM_ROOT / room_type / f"{scene_index}.json"
            if not vlm_path.exists():
                entries.append(
                    {
                        "scene_id": scene_id,
                        "room_type": room_type,
                        "scene_index": scene_index,
                        "egocentric_round2_bad": is_ego_bad,
                        "plausibility_pass": None,
                        "color_pass": None,
                        "avg_score_higher": None,
                        "kept": False,
                        "reason": "no_vlm_score",
                    }
                )
                continue

            try:
                data = json.loads(vlm_path.read_text(encoding="utf-8"))
            except Exception:
                entries.append(
                    {
                        "scene_id": scene_id,
                        "room_type": room_type,
                        "scene_index": scene_index,
                        "egocentric_round2_bad": is_ego_bad,
                        "plausibility_pass": None,
                        "color_pass": None,
                        "avg_score_higher": None,
                        "kept": False,
                        "reason": "vlm_json_invalid",
                    }
                )
                continue

            with_vlm_count += 1
            plaus = data.get("plausibility_pass") is True
            color = data.get("color_pass") is True
            avg = data.get("avg_score_higher")
            if avg is not None:
                avg = float(avg)
            kept = bool(
                (not is_ego_bad)
                and plaus
                and color
                and avg is not None
                and avg > KEEP_AVG_THRESHOLD
            )
            if kept:
                kept_count += 1
            reason = (
                "kept"
                if kept
                else "egocentric_round2_bad"
                if is_ego_bad
                else "vlm_fail_or_low"
            )
            entries.append(
                {
                    "scene_id": scene_id,
                    "room_type": room_type,
                    "scene_index": scene_index,
                    "egocentric_round2_bad": is_ego_bad,
                    "plausibility_pass": plaus,
                    "color_pass": color,
                    "avg_score_higher": avg,
                    "kept": kept,
                    "reason": reason,
                }
            )

    payload = {
        "description": (
            "Round-2 InternScenes metadata after second egocentric filtering and VLM scoring "
            "(provider=gemini). Built from current Converted + vlm_scores/gemini."
        ),
        "keep_avg_threshold": KEEP_AVG_THRESHOLD,
        "total_in_converted": total,
        "egocentric_round2_bad_count": egocentric_bad_count,
        "with_vlm_count": with_vlm_count,
        "kept_count": kept_count,
        "scene_ids_in_converted": [e["scene_id"] for e in entries],
        "entries": entries,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[round2-meta] Wrote {OUT_JSON}")
    print(
        f"[round2-meta] total={total} ego_bad={egocentric_bad_count} "
        f"with_vlm={with_vlm_count} kept={kept_count}"
    )


if __name__ == "__main__":
    main()

