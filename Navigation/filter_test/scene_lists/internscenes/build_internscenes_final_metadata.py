#!/usr/bin/env python3
"""
Build FINAL InternScenes metadata by combining:

- Round-1 snapshot:
    internscenes_ever_downloaded.before_round2_merge.json
  (all scenes ever in Converted before the second round, with round-1 VLM + egocentric info)

- Round-2 snapshot:
    internscenes_round2_metadata.json
  (current Converted + second-round egocentric filtering + VLM scores, kept rule: pass + avg_score_higher > 8.0)

- Manual second-round rejections from combined top/corner/egocentric sheets:
    visualization/internscenes_corner_pass8_combined/final_manual_rejects_round2.json

The output is a NEW file and does NOT modify the original ever_downloaded snapshots:

    scene_lists/internscenes/internscenes_final_metadata.json

For each scene_id in the union of round-1 and round-2:
  - Preserve round-1 fields (prefixed with r1_*) when available.
  - Preserve round-2 fields (prefixed with r2_*) when available.
  - Add final_* flags:
        final_keep   : whether this scene is in the final dataset after both rounds + manual review
        final_round  : 1 (kept from round-1), 2 (kept from round-2), 0 (not kept)
        final_reason : why this scene is (or is not) kept

Final decision rules:
  - If scene_id in final_manual_rejects_round2.json:
        final_keep   = False
        final_round  = 2
        final_reason = "round2_manual_reject_corner_review"
  - Else if r2_kept is True (round-2 rule: avg_score_higher > 8.0 and binary pass and not egocentric-bad):
        final_keep   = True
        final_round  = 2
        final_reason = "round2_keep_avg>8.0"
  - Else if r1_kept is True (round-1 rule: avg_score_higher >= 8.5 and binary pass):
        final_keep   = True
        final_round  = 1
        final_reason = "round1_keep_avg>=8.5"
  - Else:
        final_keep   = False
        final_round  = 0
        final_reason = r2_reason or r1_reason or "not_kept"

Top-level summary fields capture both rounds:
  - total
  - r1_kept_count
  - r1_egocentric_out_count
  - r1_with_vlm_count
  - r2_total_in_converted
  - r2_with_vlm_count
  - r2_kept_count
  - r2_egocentric_bad_count
  - r2_manual_reject_count
  - final_keep_count

Usage:
    cd /home/user/jingwen/SpatialGym/Navigation/filter_test
    python3 scene_lists/internscenes/build_internscenes_final_metadata.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any


FILTER_TEST = Path(__file__).resolve().parent.parent.parent

ROUND1_PATH = (
    FILTER_TEST
    / "scene_lists"
    / "internscenes"
    / "internscenes_round1_metadata.json"
)
ROUND2_PATH = (
    FILTER_TEST
    / "scene_lists"
    / "internscenes"
    / "internscenes_round2_metadata.json"
)
MANUAL_REJECTS_PATH = (
    FILTER_TEST
    / "visualization"
    / "internscenes_corner_pass8_combined"
    / "final_manual_rejects_round2.json"
)
OUT_PATH = (
    FILTER_TEST
    / "scene_lists"
    / "internscenes"
    / "internscenes_final_metadata.json"
)


def main() -> None:
    if not ROUND1_PATH.exists():
        raise FileNotFoundError(f"Round-1 snapshot not found: {ROUND1_PATH}")
    if not ROUND2_PATH.exists():
        raise FileNotFoundError(f"Round-2 snapshot not found: {ROUND2_PATH}")
    if not MANUAL_REJECTS_PATH.exists():
        raise FileNotFoundError(f"Manual rejects file not found: {MANUAL_REJECTS_PATH}")

    round1 = json.loads(ROUND1_PATH.read_text(encoding="utf-8"))
    round2 = json.loads(ROUND2_PATH.read_text(encoding="utf-8"))
    manual_raw = json.loads(MANUAL_REJECTS_PATH.read_text(encoding="utf-8"))

    r1_entries = round1.get("entries", [])
    r1_by_id: Dict[str, Dict[str, Any]] = {e["scene_id"]: e for e in r1_entries}

    r2_entries = round2.get("entries", [])
    r2_by_id: Dict[str, Dict[str, Any]] = {e["scene_id"]: e for e in r2_entries}

    # Build set of scene_ids that were manually rejected in round2.
    manual_reject_ids: set[str] = set()
    for e in manual_raw:
        sid = str(e.get("scene_id"))
        rt = e.get("room_type")
        if not sid:
            continue
        if "/" in sid:
            scene_id = sid
        elif rt:
            scene_id = f"{rt}/{sid}"
        else:
            continue
        manual_reject_ids.add(scene_id)

    all_ids = sorted(set(r1_by_id.keys()) | set(r2_by_id.keys()))

    final_entries: list[dict] = []

    r1_kept_count = 0
    r1_ego_out_count = 0
    r1_with_vlm_count = 0

    r2_total_in_converted = int(round2.get("total_in_converted", 0))
    r2_ego_bad_count = int(round2.get("egocentric_round2_bad_count", 0))
    r2_with_vlm_count = int(round2.get("with_vlm_count", 0))
    r2_kept_count = int(round2.get("kept_count", 0))
    r2_manual_reject_count = len(manual_reject_ids)

    final_keep_count = 0

    for scene_id in all_ids:
        r1 = r1_by_id.get(scene_id)
        r2 = r2_by_id.get(scene_id)

        # Basic identifiers
        room_type = None
        scene_index = None

        if r2 is not None:
            room_type = r2.get("room_type")
            scene_index = r2.get("scene_index")
        if room_type is None and r1 is not None:
            room_type = r1.get("room_type")
        if scene_index is None and r1 is not None:
            scene_index = r1.get("scene_index")
        if scene_index is None and "/" in scene_id:
            _, scene_index = scene_id.split("/", 1)

        entry: Dict[str, Any] = {
            "scene_id": scene_id,
            "room_type": room_type,
            "scene_index": scene_index,
        }

        # Round-1 fields (if any)
        if r1 is not None:
            r1_ego_out = bool(r1.get("egocentric_out"))
            r1_plaus = r1.get("plausibility_pass")
            r1_color = r1.get("color_pass")
            r1_avg = r1.get("avg_score_higher")
            r1_kept = bool(r1.get("kept"))
            r1_reason = r1.get("reason")

            if r1_kept:
                r1_kept_count += 1
            if r1_ego_out:
                r1_ego_out_count += 1
            if r1_avg is not None:
                r1_with_vlm_count += 1

            entry.update(
                {
                    "r1_egocentric_out": r1_ego_out,
                    "r1_plausibility_pass": r1_plaus,
                    "r1_color_pass": r1_color,
                    "r1_avg_score_higher": r1_avg,
                    "r1_kept": r1_kept,
                    "r1_reason": r1_reason,
                }
            )
        else:
            entry.update(
                {
                    "r1_egocentric_out": None,
                    "r1_plausibility_pass": None,
                    "r1_color_pass": None,
                    "r1_avg_score_higher": None,
                    "r1_kept": False,
                    "r1_reason": None,
                }
            )

        # Round-2 fields (if any)
        if r2 is not None:
            entry.update(
                {
                    "r2_present_in_converted": True,
                    "r2_egocentric_bad": bool(r2.get("egocentric_round2_bad")),
                    "r2_plausibility_pass": r2.get("plausibility_pass"),
                    "r2_color_pass": r2.get("color_pass"),
                    "r2_avg_score_higher": r2.get("avg_score_higher"),
                    "r2_kept": bool(r2.get("kept")),
                    "r2_reason": r2.get("reason"),
                }
            )
        else:
            entry.update(
                {
                    "r2_present_in_converted": False,
                    "r2_egocentric_bad": None,
                    "r2_plausibility_pass": None,
                    "r2_color_pass": None,
                    "r2_avg_score_higher": None,
                    "r2_kept": False,
                    "r2_reason": None,
                }
            )

        # Final decision
        in_manual_rejects = scene_id in manual_reject_ids
        r2_kept = entry["r2_kept"]
        r1_kept = entry["r1_kept"]

        if in_manual_rejects:
            entry["final_keep"] = False
            entry["final_round"] = 2
            entry["final_reason"] = "round2_manual_reject_corner_review"
        elif r2_kept:
            entry["final_keep"] = True
            entry["final_round"] = 2
            entry["final_reason"] = "round2_keep_avg>8.0"
            final_keep_count += 1
        elif r1_kept:
            entry["final_keep"] = True
            entry["final_round"] = 1
            entry["final_reason"] = "round1_keep_avg>=8.5"
            final_keep_count += 1
        else:
            entry["final_keep"] = False
            entry["final_round"] = 0
            # Prefer round-2 reason, else round-1 reason, else generic
            final_reason = entry.get("r2_reason") or entry.get("r1_reason") or "not_kept"
            entry["final_reason"] = final_reason

        final_entries.append(entry)

    payload = {
        "description": (
            "Final InternScenes metadata after two rounds of filtering + VLM scoring "
            "and manual second-round review. Built from "
            "internscenes_ever_downloaded.before_round2_merge.json + "
            "internscenes_round2_metadata.json + final_manual_rejects_round2.json."
        ),
        # Keep both thresholds explicit.
        "round1_keep_avg_threshold": 8.5,
        "round2_keep_avg_threshold": 8.0,
        "total": len(final_entries),
        "r1_kept_count": r1_kept_count,
        "r1_egocentric_out_count": r1_ego_out_count,
        "r1_with_vlm_count": r1_with_vlm_count,
        "r2_total_in_converted": r2_total_in_converted,
        "r2_with_vlm_count": r2_with_vlm_count,
        "r2_kept_count": r2_kept_count,
        "r2_egocentric_bad_count": r2_ego_bad_count,
        "r2_manual_reject_count": r2_manual_reject_count,
        "final_keep_count": final_keep_count,
        "scene_ids_final_keep": [e["scene_id"] for e in final_entries if e.get("final_keep")],
        "entries": final_entries,
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[final-meta] Wrote {OUT_PATH}")
    print(
        f"[final-meta] total={payload['total']} "
        f"r1_kept={r1_kept_count} "
        f"r2_kept={r2_kept_count} "
        f"manual_reject={r2_manual_reject_count} "
        f"final_keep={final_keep_count}"
    )


if __name__ == "__main__":
    main()

