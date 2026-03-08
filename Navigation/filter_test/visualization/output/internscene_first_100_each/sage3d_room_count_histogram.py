#!/usr/bin/env python3
"""
SAGE-3D room count histogram: one bin per room count.
Reads structure.json from each scene in SAGE-3D, counts rooms, plots distribution.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
SAGE3D_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-3D")
OUTPUT_DIR = SCRIPT_DIR


def main() -> None:
    counts: list[int] = []
    for d in sorted(SAGE3D_ROOT.iterdir()):
        if not d.is_dir() or not d.name[0].isdigit():
            continue
        st = d / "structure.json"
        if not st.exists():
            continue
        try:
            data = json.loads(st.read_text())
            n = len(data.get("rooms", []))
            counts.append(n)
        except Exception:
            pass

    if not counts:
        print("No scenes found.")
        return

    bins = np.arange(0.5, max(counts) + 1.5, 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(counts, bins=bins, align="mid", edgecolor="#37474F", facecolor="#78909C", alpha=0.85)
    ax.set_xlabel("Number of rooms per scene")
    ax.set_ylabel("Number of scenes")
    ax.set_title("SAGE-3D room count distribution")
    ax.set_xticks(range(1, max(counts) + 1))
    ax.grid(axis="y", alpha=0.3)

    out_path = OUTPUT_DIR / "sage3d_room_count_histogram.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

    stats_path = OUTPUT_DIR / "sage3d_room_count_stats.json"
    from collections import Counter

    dist = dict(sorted(Counter(counts).items()))
    stats = {
        "total_scenes": len(counts),
        "min_rooms": min(counts),
        "max_rooms": max(counts),
        "mean_rooms": round(sum(counts) / len(counts), 2),
        "distribution": dist,
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved: {stats_path}")


if __name__ == "__main__":
    main()
