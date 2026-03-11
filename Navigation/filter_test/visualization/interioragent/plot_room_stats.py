#!/usr/bin/env python3
"""
Plot InteriorAgent room statistics from rooms.json.

- Histogram 1: Room count per scene (number of scenes with 6, 7, 8, ... rooms)
- Histogram 2: Count of each room type across 25 scenes (living room, bedroom, etc.)

Style reference: filter_test/visualization/internscenes/final_120/plot_vlm_binary_and_scores.py
"""

from __future__ import annotations

import json
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/InteriorAgent")
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR

EDGE_COLOR = "#311B92"
FILL_ALPHA = 0.85


def _apply_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass


def load_all_rooms() -> list[tuple[str, list[dict]]]:
    """Load rooms.json for each scene. Returns [(scene_id, rooms_list), ...]"""
    result = []
    for d in sorted(DATA_ROOT.iterdir()):
        if not d.is_dir() or not d.name.startswith("kujiale_"):
            continue
        rooms_path = d / "rooms.json"
        if not rooms_path.exists():
            continue
        try:
            data = json.loads(rooms_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, list):
            result.append((d.name, data))
    return result


def plot_room_count_histogram(scenes_data: list[tuple[str, list[dict]]], out_dir: Path) -> None:
    """Histogram: x=room count per scene, y=number of scenes. Light purple, with count labels."""
    _apply_style()
    counts = [len(rooms) for _, rooms in scenes_data]
    if not counts:
        print("[plot] No room counts; skip.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.arange(min(counts) - 0.5, max(counts) + 1.5, 1)
    n, _, bars = ax.hist(
        counts, bins=bins,
        color="#CE93D8",
        alpha=0.65,
        edgecolor=EDGE_COLOR,
        linewidth=0.8,
    )
    # Add count labels on top of each bar
    for i, (bar, v) in enumerate(zip(bars, n)):
        if v > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.2,
                str(int(v)),
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_xlabel("Number of rooms per scene", fontsize=10)
    ax.set_ylabel("Number of scenes", fontsize=10)
    ax.set_title(f"Room count distribution (n = {len(scenes_data)} scenes)", fontsize=11)
    ax.set_xticks(range(min(counts), max(counts) + 1))
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_room_count_per_scene.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved histogram_room_count_per_scene.png to {out_dir}")


def plot_room_type_counts(scenes_data: list[tuple[str, list[dict]]], out_dir: Path) -> None:
    """Bar chart: each room type (living room, bedroom, ...) vs total count across 25 scenes."""
    _apply_style()
    type_counts: dict[str, int] = defaultdict(int)
    for _, rooms in scenes_data:
        for r in rooms:
            if isinstance(r, dict):
                rt = r.get("room_type", "unknown")
                rt = rt.strip() or "unknown"
                type_counts[rt] += 1

    if not type_counts:
        print("[plot] No room types; skip.")
        return

    # Sort by count descending
    sorted_items = sorted(type_counts.items(), key=lambda x: -x[1])
    labels = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]

    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, values, color="#9BB8E8", alpha=FILL_ALPHA, edgecolor=EDGE_COLOR, linewidth=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Count (across 25 scenes)", fontsize=10)
    ax.set_title("Room type distribution", fontsize=11)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, str(v),
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_room_type_counts.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved histogram_room_type_counts.png to {out_dir}")


def main() -> None:
    scenes_data = load_all_rooms()
    print(f"[plot] Loaded {len(scenes_data)} scenes from {DATA_ROOT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_room_count_histogram(scenes_data, OUTPUT_DIR)
    plot_room_type_counts(scenes_data, OUTPUT_DIR)
    print(f"[plot] All figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
