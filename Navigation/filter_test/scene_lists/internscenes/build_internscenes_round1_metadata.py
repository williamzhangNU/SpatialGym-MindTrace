#!/usr/bin/env python3
"""
Build the full tracking list of all scenes ever in Converted (run BEFORE cleaning Converted).

Scans Converted for every scene_id, then for each:
- If vlm_scores/gemini/<room_type>/<scene_index>.json exists: read plausibility_pass, color_pass, avg_score_higher.
  kept = (plausibility_pass and color_pass and avg_score_higher >= 8.5).
- If no VLM file: egocentric_out = true (excluded before VLM), kept = false.

Writes scene_lists/internscenes/internscenes_ever_downloaded.json so that:
1) We can later clean Converted (delete non-kept) and still know what was ever downloaded.
2) batch_render --add-scenes-per-type excludes these scene_ids and never re-downloads them.

Usage:
  cd /home/user/jingwen/SpatialGym/Navigation/filter_test
  python3 scene_lists/internscenes/build_internscenes_ever_downloaded.py
"""

from __future__ import annotations

import json
from pathlib import Path

FILTER_TEST = Path(__file__).resolve().parent.parent.parent
CONVERTED_ROOT = Path("/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted")
VLM_ROOT = FILTER_TEST / "vlm_scores" / "gemini"
OUT_JSON = FILTER_TEST / "scene_lists" / "internscenes" / "internscenes_ever_downloaded.json"
KEEP_AVG_THRESHOLD = 8.5


def main() -> None:
    if not CONVERTED_ROOT.exists():
        raise FileNotFoundError(f"Converted not found: {CONVERTED_ROOT}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    entries = []
    for room_dir in sorted(CONVERTED_ROOT.iterdir()):
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        for scene_dir in sorted(room_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            scene_index = scene_dir.name
            scene_id = f"{room_type}/{scene_index}"
            vlm_path = VLM_ROOT / room_type / f"{scene_index}.json"
            if not vlm_path.exists():
                entries.append({
                    "scene_id": scene_id,
                    "room_type": room_type,
                    "scene_index": scene_index,
                    "egocentric_out": True,
                    "plausibility_pass": None,
                    "color_pass": None,
                    "avg_score_higher": None,
                    "kept": False,
                    "reason": "no_vlm_score",
                })
                continue
            try:
                data = json.loads(vlm_path.read_text(encoding="utf-8"))
            except Exception:
                entries.append({
                    "scene_id": scene_id,
                    "room_type": room_type,
                    "scene_index": scene_index,
                    "egocentric_out": False,
                    "plausibility_pass": None,
                    "color_pass": None,
                    "avg_score_higher": None,
                    "kept": False,
                    "reason": "vlm_json_invalid",
                })
                continue
            plaus = data.get("plausibility_pass") is True
            color = data.get("color_pass") is True
            avg = data.get("avg_score_higher")
            if avg is not None:
                avg = float(avg)
            kept = bool(plaus and color and avg is not None and avg >= KEEP_AVG_THRESHOLD)
            reason = "kept" if kept else "vlm_fail_or_low"
            entries.append({
                "scene_id": scene_id,
                "room_type": room_type,
                "scene_index": scene_index,
                "egocentric_out": False,
                "plausibility_pass": plaus,
                "color_pass": color,
                "avg_score_higher": avg,
                "kept": kept,
                "reason": reason,
            })

    kept_count = sum(1 for e in entries if e["kept"])
    egocentric_out_count = sum(1 for e in entries if e["egocentric_out"])
    vlm_count = len(entries) - egocentric_out_count

    payload = {
        "description": "All scene_ids ever in Converted. Use to avoid re-downloading. Run build_internscenes_ever_downloaded.py before cleaning Converted.",
        "keep_avg_threshold": KEEP_AVG_THRESHOLD,
        "total": len(entries),
        "kept_count": kept_count,
        "egocentric_out_count": egocentric_out_count,
        "with_vlm_count": vlm_count,
        "scene_ids_ever_downloaded": [e["scene_id"] for e in entries],
        "entries": entries,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build] Wrote {OUT_JSON}")
    print(f"[build] total={len(entries)} kept={kept_count} egocentric_out={egocentric_out_count} with_vlm={vlm_count}")


if __name__ == "__main__":
    main()
