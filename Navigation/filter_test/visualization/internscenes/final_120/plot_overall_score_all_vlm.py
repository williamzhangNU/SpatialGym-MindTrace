#!/usr/bin/env python3
"""
Plot overall score distribution and dimension violin for ALL InternScenes with VLM scores (1500+).

Same format as plot_vlm_binary_and_scores.py, but:
- Uses all bedroom/diningroom/livingroom scenes that have VLM scores (no final-120 filter)
- Histogram: light pink (Total) + light green (rooms)
- Violin: blue (main dims) + yellow (objective dims) instead of purple + green

Output: histogram_overall_score_all_vlm.png, violin_dimension_scores_all_vlm.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
FILTER_TEST = SCRIPT_DIR.parent.parent.parent
VLM_SCORES_ROOT = FILTER_TEST / "vlm_scores"
OUTPUT_DIR = SCRIPT_DIR
INTERNSCENES_ROOMS = {"bedroom", "diningroom", "livingroom"}

# Light pink (Total only) & light green (rooms) palette
BAR_COLOR_PINK = "#F48FB1"
BAR_COLOR_GREEN = "#81C784"

# Violin: blue (main) + yellow (objective) - replaces purple + green
DIMENSIONS = [
    "structural_complexity",
    "structural_plausibility",
    "visual_clarity",
    "object_density",
    "object_plausibility",
    "traversable_space",
]
DIM_LABELS = [
    "Structural complexity",
    "Structural plausibility",
    "Visual clarity",
    "Object density",
    "Object plausibility",
    "Traversable space",
]
MODERATE_DIMS = ["structural_complexity", "object_density"]
VIOLIN_MAIN = "#5C6BC0"        # blue (was purple #9575CD)
VIOLIN_OBJECTIVE = "#FFCA28"   # yellow (was green #00897B)
EDGE_COLOR = "#66BB6A"
AVG_LINE_PINK = "#AD1457"   # darker pink for Total avg line/text
AVG_LINE_ROOM = "#2E7D32"   # green for room avg line/text


def load_all_scored_records(provider: str = "gemini") -> List[Dict[str, Any]]:
    """Load all VLM score JSONs for bedroom/diningroom/livingroom."""
    root = VLM_SCORES_ROOT / provider
    if not root.exists():
        return []
    records: List[Dict[str, Any]] = []
    for room_dir in sorted(root.iterdir()):
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        if room_type not in INTERNSCENES_ROOMS:
            continue
        for f in sorted(room_dir.glob("*.json")):
            if f.stem.endswith("_binary"):
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "avg_score_higher" not in data or data.get("avg_score_higher") is None:
                continue
            data["_scene_id"] = data.get("scene_id") or f"{room_type}/{f.stem}"
            data["_room_type"] = room_type
            records.append(data)
    return records


def _apply_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass


def plot_overall_score_all_vlm(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Overall score histogram: all VLM-scored scenes, light pink + light green."""
    _apply_style()
    by_room: Dict[str, List[float]] = {"_total": []}
    for r in records:
        v = r.get("avg_score_higher")
        if v is not None:
            by_room["_total"].append(float(v))
            rt = r.get("_room_type") or "other"
            by_room.setdefault(rt, []).append(float(v))
    if not by_room["_total"]:
        print("[plot] No avg_score_higher for histogram; skip.")
        return
    room_order = ["_total", "livingroom", "diningroom", "bedroom"]
    room_order = [r for r in room_order if r in by_room and by_room[r]]
    titles = {"_total": "Total", "livingroom": "Living room", "diningroom": "Dining room", "bedroom": "Bedroom"}
    hist_fill_alpha = 0.5
    bar_colors = {
        "_total": BAR_COLOR_PINK,
        "livingroom": BAR_COLOR_GREEN,
        "diningroom": BAR_COLOR_GREEN,
        "bedroom": BAR_COLOR_GREEN,
    }
    avg_line_colors = {
        "_total": AVG_LINE_PINK,  # pink for Total avg text/line
        "livingroom": AVG_LINE_ROOM,
        "diningroom": AVG_LINE_ROOM,
        "bedroom": AVG_LINE_ROOM,
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    axes = axes.flatten()
    all_vals = by_room["_total"]
    bins = np.linspace(0, 10, 21) if all_vals else 10
    for idx, key in enumerate(room_order[:4]):
        ax = axes[idx]
        vals = by_room[key]
        color = bar_colors.get(key, BAR_COLOR_PINK)
        ax.hist(vals, bins=bins, color=color, alpha=hist_fill_alpha, edgecolor=EDGE_COLOR, linewidth=0.8)
        avg = float(np.mean(vals))
        line_color = avg_line_colors.get(key, AVG_LINE_ROOM)
        ax.axvline(avg, color=line_color, linestyle="--", linewidth=1.2, alpha=0.95)
        ax.text(
            avg, ax.get_ylim()[1] * 0.92, f"avg = {avg:.2f}",
            fontsize=9, ha="left" if avg < 5 else "right", va="top", color=line_color
        )
        ax.set_xlabel("Overall score (avg of 4 higher-is-better dims)", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.set_title(f"{titles.get(key, key)} (n = {len(vals)})", fontsize=10)
        ax.set_xlim(0, 10)
    fig.suptitle(
        "Overall score distribution (all InternScenes with VLM scores)",
        fontsize=12, y=1.01
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_path = out_dir / "histogram_overall_score_all_vlm.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def plot_dimension_violins_all_vlm(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Dimension violin: all VLM-scored scenes, blue (main) + yellow (objective)."""
    _apply_style()
    data_by_dim: Dict[str, List[int]] = {d: [] for d in DIMENSIONS}
    for r in records:
        sc = r.get("scores") or {}
        for d in DIMENSIONS:
            s = sc.get(d, {}).get("score")
            if s is not None:
                data_by_dim[d].append(int(s))
    if not any(data_by_dim[d] for d in DIMENSIONS):
        print("[plot] No dimension scores for violin; skip.")
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    positions, plot_data, labels_short, colors = [], [], [], []
    for i, d in enumerate(DIMENSIONS):
        if data_by_dim[d]:
            positions.append(i)
            plot_data.append(data_by_dim[d])
            labels_short.append(DIM_LABELS[i].replace(" ", "\n"))
            colors.append(VIOLIN_OBJECTIVE if d in MODERATE_DIMS else VIOLIN_MAIN)
    parts = ax.violinplot(plot_data, positions=positions, showmeans=True, showmedians=True)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[i] if i < len(colors) else VIOLIN_MAIN)
        pc.set_alpha(0.55)
        pc.set_edgecolor(colors[i] if i < len(colors) else VIOLIN_MAIN)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels_short, fontsize=9)
    ax.set_ylabel("Score (1–10)", fontsize=10)
    ax.set_ylim(0.5, 10.5)
    ax.set_title(
        "Dimension score distribution (all InternScenes with VLM scores; yellow = objective dims)",
        fontsize=11,
    )
    fig.tight_layout()
    out_path = out_dir / "violin_dimension_scores_all_vlm.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved {out_path}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Plot score distribution for all VLM-scored InternScenes.")
    parser.add_argument("--provider", type=str, default="gemini")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_all_scored_records(args.provider)
    print(f"[plot] All VLM-scored InternScenes: {len(records)}")

    if not records:
        print("[plot] No records; nothing to plot.")
        return

    plot_overall_score_all_vlm(records, out_dir)
    plot_dimension_violins_all_vlm(records, out_dir)
    print(f"[plot] Done. Outputs: {out_dir / 'histogram_overall_score_all_vlm.png'}, {out_dir / 'violin_dimension_scores_all_vlm.png'}")


if __name__ == "__main__":
    main()
