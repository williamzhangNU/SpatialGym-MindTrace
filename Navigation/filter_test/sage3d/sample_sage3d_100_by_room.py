#!/usr/bin/env python3
"""
Sample 100 SAGE-3D scenes with stratified distribution by number of rooms:
room count 1--10, 10 scenes each (same count per room). Random sample within each stratum.

Script lives in: filter_test/sage-3d/
Scene list and metadata go to: filter_test/scene_lists/sage-3d/
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SAGE3D_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-3D")
SCRIPT_DIR = Path(__file__).resolve().parent
FILTER_TEST = SCRIPT_DIR.parent
SCENE_LISTS_SAGE3D = FILTER_TEST / "scene_lists" / "sage-3d"

ROOM_COUNTS = list(range(1, 11))  # 1 to 10
PER_ROOM = 10
SEED = 42


def main() -> None:
    random.seed(SEED)
    SCENE_LISTS_SAGE3D.mkdir(parents=True, exist_ok=True)

    by_room: dict[int, list[str]] = {n: [] for n in ROOM_COUNTS}
    for d in sorted(SAGE3D_ROOT.iterdir()):
        if not d.is_dir() or not d.name[0].isdigit():
            continue
        st = d / "structure.json"
        if not st.exists():
            continue
        try:
            data = json.loads(st.read_text())
            n = len(data.get("rooms", []))
        except Exception:
            continue
        if n in by_room:
            by_room[n].append(d.name)

    sampled: list[dict] = []
    per_room_actual: dict[int, int] = {}

    for n in ROOM_COUNTS:
        pool = by_room[n]
        k = min(PER_ROOM, len(pool))
        if k == 0:
            chosen = []
        else:
            chosen = random.sample(pool, k)
        per_room_actual[n] = len(chosen)
        for scene_id in chosen:
            sampled.append({
                "scene_id": scene_id,
                "room_count": n,
                "scene_dir": str(SAGE3D_ROOT / scene_id),
            })

    random.shuffle(sampled)

    out_list = SCENE_LISTS_SAGE3D / "sampled_100_scenes.json"
    out_list.write_text(json.dumps(sampled, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "description": "SAGE-3D stratified sample: room count 1--10, 10 scenes each",
        "total_scenes": len(sampled),
        "room_counts": ROOM_COUNTS,
        "per_room_target": PER_ROOM,
        "per_room_actual": per_room_actual,
        "seed": SEED,
        "scene_list_path": str(out_list),
        "sage3d_root": str(SAGE3D_ROOT),
    }
    out_summary = SCENE_LISTS_SAGE3D / "sample_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_ids = SCENE_LISTS_SAGE3D / "sampled_100_scene_ids.txt"
    out_ids.write_text("\n".join(s["scene_id"] for s in sampled) + "\n", encoding="utf-8")

    print(f"[sample] Scene list dir: {SCENE_LISTS_SAGE3D}")
    print(f"[sample] Total: {len(sampled)} scenes")
    print(f"[sample] Per room (target {PER_ROOM}): {per_room_actual}")
    print(f"[sample] Wrote: {out_list.name}, {out_summary.name}, {out_ids.name}")


if __name__ == "__main__":
    main()
