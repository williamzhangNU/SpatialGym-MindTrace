#!/usr/bin/env python3
"""
Plot Scenesmith room statistics from room_* folder structure.

- Histogram 1 (House only): Room count per scene (number of scenes with 3, 4, 5, ... rooms)
- Histogram 2 (House): Room type counts across House scenes
- Histogram 3 (Room): Room type counts across Room scenes (single-room scenes)

Style reference: filter_test/visualization/interioragent/plot_room_stats.py
"""

from __future__ import annotations

from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

DATA_ROOT = Path("/home/user/jingwen/Data/scene_assets/SpatialGym_Nav/scenesmith")
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR

EDGE_COLOR = "#311B92"
FILL_COLOR = "#CE93D8"
FILL_ALPHA = 0.65
ROOM_TYPE_COLOR = "#9BB8E8"
ROOM_TYPE_ALPHA = 0.85


def _apply_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass


def _room_type_from_folder(name: str) -> str:
    """room_bedroom -> bedroom, room_dining_room -> dining_room. Exclude room_geometry."""
    if name == "room_geometry":
        return ""
    if name.startswith("room_"):
        return name[5:].replace(" ", "_")
    return name


def load_house_rooms() -> list[tuple[str, list[str]]]:
    """Load room types for each House scene. Returns [(scene_id, [room_types]), ...]"""
    result = []
    house_dir = DATA_ROOT / "House"
    if not house_dir.is_dir():
        return result

    for d in sorted(house_dir.iterdir()):
        if not d.is_dir() or not d.name.startswith("scene_"):
            continue
        rooms = []
        for sub in d.iterdir():
            if sub.is_dir() and sub.name.startswith("room_"):
                rt = _room_type_from_folder(sub.name)
                if rt:
                    rooms.append(rt)
        result.append((d.name, rooms))
    return result


def load_room_rooms() -> list[tuple[str, str]]:
    """Load room type for each Room scene (single room). Returns [(scene_id, room_type), ...]"""
    result = []
    room_dir = DATA_ROOT / "Room"
    if not room_dir.is_dir():
        return result

    for d in sorted(room_dir.iterdir()):
        if not d.is_dir() or not d.name.startswith("scene_"):
            continue
        room_type = ""
        for sub in d.iterdir():
            if sub.is_dir() and sub.name.startswith("room_") and sub.name != "room_geometry":
                room_type = _room_type_from_folder(sub.name)
                break
        if room_type:
            result.append((d.name, room_type))
    return result


def plot_house_room_count_histogram(house_data: list[tuple[str, list[str]]], out_dir: Path) -> None:
    """Histogram: x=room count per scene, y=number of scenes. Light purple, with count labels."""
    _apply_style()
    counts = [len(rooms) for _, rooms in house_data]
    if not counts:
        print("[plot] No House room counts; skip.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.arange(min(counts) - 0.5, max(counts) + 1.5, 1)
    n, _, bars = ax.hist(
        counts,
        bins=bins,
        color=FILL_COLOR,
        alpha=FILL_ALPHA,
        edgecolor=EDGE_COLOR,
        linewidth=0.8,
    )
    for bar, v in zip(bars, n):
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
    ax.set_title(f"House: room count distribution (n = {len(house_data)} scenes)", fontsize=11)
    ax.set_xticks(range(min(counts), max(counts) + 1))
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_house_room_count_per_scene.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved histogram_house_room_count_per_scene.png to {out_dir}")


def plot_house_room_type_counts(house_data: list[tuple[str, list[str]]], out_dir: Path) -> None:
    """Bar chart: each room type vs total count across House scenes."""
    _apply_style()
    type_counts: dict[str, int] = defaultdict(int)
    for _, rooms in house_data:
        for rt in rooms:
            type_counts[rt] += 1

    if not type_counts:
        print("[plot] No House room types; skip.")
        return

    sorted_items = sorted(type_counts.items(), key=lambda x: -x[1])
    labels = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]

    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(labels))
    bars = ax.bar(
        x_pos,
        values,
        color=ROOM_TYPE_COLOR,
        alpha=ROOM_TYPE_ALPHA,
        edgecolor=EDGE_COLOR,
        linewidth=0.8,
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(f"Count (across {len(house_data)} House scenes)", fontsize=10)
    ax.set_title("House: room type distribution", fontsize=11)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            str(v),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_house_room_type_counts.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved histogram_house_room_type_counts.png to {out_dir}")


def plot_room_room_type_counts(room_data: list[tuple[str, str]], out_dir: Path) -> None:
    """Bar chart: each room type vs count across Room (single-room) scenes."""
    _apply_style()
    type_counts: dict[str, int] = defaultdict(int)
    for _, rt in room_data:
        type_counts[rt] += 1

    if not type_counts:
        print("[plot] No Room room types; skip.")
        return

    sorted_items = sorted(type_counts.items(), key=lambda x: -x[1])
    labels = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]

    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(labels))
    bars = ax.bar(
        x_pos,
        values,
        color=ROOM_TYPE_COLOR,
        alpha=ROOM_TYPE_ALPHA,
        edgecolor=EDGE_COLOR,
        linewidth=0.8,
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(f"Count (across {len(room_data)} Room scenes)", fontsize=10)
    ax.set_title("Room: room type distribution (single-room scenes)", fontsize=11)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            str(v),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_room_room_type_counts.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved histogram_room_room_type_counts.png to {out_dir}")


def main() -> None:
    house_data = load_house_rooms()
    room_data = load_room_rooms()
    print(f"[plot] House: {len(house_data)} scenes, Room: {len(room_data)} scenes")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plot_house_room_count_histogram(house_data, OUTPUT_DIR)
    plot_house_room_type_counts(house_data, OUTPUT_DIR)
    plot_room_room_type_counts(room_data, OUTPUT_DIR)

    print(f"[plot] All figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
