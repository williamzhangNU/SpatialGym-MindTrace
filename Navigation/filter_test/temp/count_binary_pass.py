#!/usr/bin/env python3
"""Count how many scenes in vlm_scores/gemini have both binary checks pass. Run from filter_test."""
import json
import sys
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent.parent / "vlm_scores" / "gemini"
    if not root.exists():
        print("vlm_scores/gemini not found", file=sys.stderr)
        sys.exit(1)
    total = 0
    passed = 0
    by_room = {}
    for room_dir in sorted(root.iterdir()):
        if not room_dir.is_dir():
            continue
        room_total = 0
        room_passed = 0
        for f in room_dir.glob("*.json"):
            if f.name.endswith("_binary.json"):
                continue
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                total += 1
                room_total += 1
                if d.get("plausibility_pass") and d.get("color_pass"):
                    passed += 1
                    room_passed += 1
            except Exception:
                pass
        if room_total:
            by_room[room_dir.name] = (room_passed, room_total)
    print(f"Binary both pass: {passed} / {total}")
    for room, (p, t) in by_room.items():
        print(f"  {room}: {p} / {t}")

if __name__ == "__main__":
    main()
