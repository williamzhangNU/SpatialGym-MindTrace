#!/usr/bin/env python3
"""
Count how many scenes (binary both pass only) have avg_score_higher >= each threshold.
Also count: binary pass + avg >= 7.5 + all four higher-is-better dims >= 6.
Run from filter_test: python3 temp/count_by_avg_score.py
"""
import json
import sys
from pathlib import Path

HIGHER_IS_BETTER_DIMS = [
    "structural_plausibility",
    "visual_clarity",
    "object_plausibility",
    "traversable_space",
]

def main():
    root = Path(__file__).resolve().parent.parent / "vlm_scores" / "gemini"
    if not root.exists():
        print("vlm_scores/gemini not found", file=sys.stderr)
        sys.exit(1)
    records = []
    full_records = []
    for room_dir in sorted(root.iterdir()):
        if not room_dir.is_dir():
            continue
        for f in room_dir.glob("*.json"):
            if f.name.endswith("_binary.json"):
                continue
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if d.get("plausibility_pass") and d.get("color_pass"):
                avg = d.get("avg_score_higher")
                if avg is not None:
                    records.append(float(avg))
                    full_records.append(d)
    if not records:
        print("No records with both pass and avg_score_higher.")
        return
    thresholds = [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0]
    n_total = len(records)
    print(f"Scenes with both binary pass: {n_total}")
    print()
    print("avg_score_higher >=  |  count")
    print("----------------------|-------")
    for t in thresholds:
        count = sum(1 for v in records if v >= t)
        print(f"              {t:4.1f}  |  {count:4d}")
    print()
    avg_mean = sum(records) / len(records)
    print(f"Mean avg_score_higher (among pass): {avg_mean:.2f}")
    print()
    # Strict: binary pass + avg >= 7.5 + all four higher-is-better dims >= 6
    strict_count = 0
    for d in full_records:
        avg = d.get("avg_score_higher")
        if avg is None or avg < 7.5:
            continue
        scores = d.get("scores") or {}
        if all(
            (scores.get(dim) or {}).get("score", 0) >= 6
            for dim in HIGHER_IS_BETTER_DIMS
        ):
            strict_count += 1
    print("---")
    print("Strict (binary pass + avg >= 7.5 + all 4 dims >= 6):", strict_count)

if __name__ == "__main__":
    main()
