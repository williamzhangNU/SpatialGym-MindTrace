#!/usr/bin/env python3
"""
Visualize VLM scoring results: binary pass/fail by room type, objective dimensions scatter,
overall score histogram (total + per room), and per-dimension violin (objective dims different color).
Reads full-stage JSONs from vlm_scores/<provider>/<room_type>/*.json.
Output: visualization/output/
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np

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
HIGHER_DIMS = [
    "structural_plausibility",
    "visual_clarity",
    "object_plausibility",
    "traversable_space",
]

SCRIPT_DIR = Path(__file__).resolve().parent
# filter_test root: .../filter_test/visualization/output/03060312 -> go up 3 levels
FILTER_TEST_DIR = SCRIPT_DIR.parent.parent.parent
VLM_SCORES_ROOT = FILTER_TEST_DIR / "vlm_scores"
# Write figures directly to this run folder (03060312)
OUTPUT_DIR = SCRIPT_DIR

POINT_COLOR = "#8E24AA"
EDGE_COLOR = "#311B92"
PASS_COLOR = "#1E8449"
FAIL_COLOR = "#C62828"
# Total panel: different hue (blue / grey) so it stands out from room panels
TOTAL_PASS_COLOR = "#1976D2"
TOTAL_FAIL_COLOR = "#78909C"
# Overall row: darker; Color/Plausibility: lighter — larger distinction
ROOM_OVERALL_PASS = "#064E23"
ROOM_OVERALL_FAIL = "#8B0000"
ROOM_SUB_PASS = "#4CAF50"
ROOM_SUB_FAIL = "#EF5350"
TOTAL_OVERALL_PASS = "#0D47A1"
TOTAL_OVERALL_FAIL = "#455A64"
TOTAL_SUB_PASS = "#42A5F5"
TOTAL_SUB_FAIL = "#90A4AE"
OBJECTIVE_DIM_COLOR = "#546E7A"  # blue-grey for structural_complexity, object_density


def load_full_scores(provider: str = "gemini") -> List[Dict[str, Any]]:
    """Load all full-stage score JSONs; add _room_type to each record."""
    root = VLM_SCORES_ROOT / provider
    if not root.exists():
        return []
    records: List[Dict[str, Any]] = []
    for room_dir in sorted(root.iterdir()):
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        for f in sorted(room_dir.glob("*.json")):
            if f.stem.endswith("_binary"):
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "scores" not in data or "plausibility_pass" not in data:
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


def plot_binary_bars_by_room(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Binary pass/fail: 2x2 layout — Total (all) + Living room, Dining room, Bedroom. Total uses different colors."""
    _apply_style()
    by_room: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        rt = r.get("_room_type") or "unknown"
        by_room.setdefault(rt, []).append(r)
    room_order = ["livingroom", "diningroom", "bedroom"]
    room_order = [r for r in room_order if r in by_room]
    if not records:
        print("[plot] No records for binary bars; skip.")
        return
    # 2x2: [Total, Living], [Dining, Bedroom]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    axes = axes.flatten()
    labels = ["Overall (both pass)", "Color", "Plausibility"]
    ys = [2, 1, 0]

    def draw_one(ax, sub: List[Dict[str, Any]], title: str, use_total_colors: bool) -> None:
        n = len(sub)
        overall_pass = sum(1 for r in sub if r.get("plausibility_pass") and r.get("color_pass"))
        overall_fail = n - overall_pass
        color_pass = sum(1 for r in sub if r.get("color_pass"))
        color_fail = n - color_pass
        plaus_pass = sum(1 for r in sub if r.get("plausibility_pass"))
        plaus_fail = n - plaus_pass
        pass_vals = [overall_pass, color_pass, plaus_pass]
        fail_vals = [overall_fail, color_fail, plaus_fail]
        xmax = max(n, 1) + 2
        for i, (p, f) in enumerate(zip(pass_vals, fail_vals)):
            y = ys[i]
            # Overall row (i==0): darker; Color/Plausibility: lighter for stronger contrast
            if i == 0:
                p_color = TOTAL_OVERALL_PASS if use_total_colors else ROOM_OVERALL_PASS
                f_color = TOTAL_OVERALL_FAIL if use_total_colors else ROOM_OVERALL_FAIL
            else:
                p_color = TOTAL_SUB_PASS if use_total_colors else ROOM_SUB_PASS
                f_color = TOTAL_SUB_FAIL if use_total_colors else ROOM_SUB_FAIL
            ax.barh(y, p, height=0.35, left=0, color=p_color, alpha=0.85, edgecolor=EDGE_COLOR, linewidth=0.8)
            ax.barh(y, f, height=0.35, left=p, color=f_color, alpha=0.85, edgecolor=EDGE_COLOR, linewidth=0.8)
            ax.text(p / 2, y, str(p), va="center", ha="center", fontsize=9, color="white", fontweight="bold")
            ax.text(p + f / 2, y, str(f), va="center", ha="center", fontsize=9, color="white", fontweight="bold")
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_ylim(-0.5, 2.5)
        ax.set_xlim(0, xmax)
        ax.set_title(f"{title} (n = {n})", fontsize=11)
        ax.set_xlabel("Count", fontsize=9)

    # Panel 0: Total (all records)
    draw_one(axes[0], records, "Total", use_total_colors=True)
    # Panels 1,2,3: Living, Dining, Bedroom
    for idx, room_type in enumerate(room_order):
        draw_one(axes[idx + 1], by_room[room_type], room_type.replace("_", " ").capitalize(), use_total_colors=False)

    from matplotlib.patches import Patch
    fig.legend(
        [
            Patch(facecolor=ROOM_OVERALL_PASS, alpha=0.85),
            Patch(facecolor=ROOM_OVERALL_FAIL, alpha=0.85),
            Patch(facecolor=TOTAL_OVERALL_PASS, alpha=0.85),
            Patch(facecolor=TOTAL_OVERALL_FAIL, alpha=0.85),
        ],
        ["Pass (rooms)", "Fail (rooms)", "Pass (total)", "Fail (total)"],
        loc="upper center",
        ncol=2,
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "binary_pass_fail_bars.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved binary bar chart (2x2: total + by room) to {out_dir}")


def plot_objective_scatter(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Two histograms side by side: structural_complexity and object_density. Light pink-blue fill."""
    if not MODERATE_DIMS or len(MODERATE_DIMS) != 2:
        return
    _apply_style()
    xs = []
    ys = []
    for r in records:
        sc = r.get("scores") or {}
        x = sc.get(MODERATE_DIMS[0], {}).get("score")
        y = sc.get(MODERATE_DIMS[1], {}).get("score")
        if x is not None:
            xs.append(int(x))
        if y is not None:
            ys.append(int(y))
    if not xs and not ys:
        print("[plot] No data for objective histograms; skip.")
        return
    n = len(xs) or len(ys)
    # Left (Structural complexity): blue; right (Object density): pink
    COLOR_PINK = "#E8B4BC"
    COLOR_BLUE = "#9BB8E8"
    EDGE_PINK = "#C98A94"
    EDGE_BLUE = "#6B95D4"
    bins = np.arange(0.5, 11, 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    if xs:
        axes[0].hist(xs, bins=bins, color=COLOR_BLUE, alpha=0.85, edgecolor=EDGE_BLUE, linewidth=0.8)
        axes[0].set_xlabel(DIM_LABELS[DIMENSIONS.index(MODERATE_DIMS[0])], fontsize=10)
        axes[0].set_ylabel("Count", fontsize=10)
        axes[0].set_title(f"{DIM_LABELS[DIMENSIONS.index(MODERATE_DIMS[0])]} (n = {len(xs)})", fontsize=11)
        axes[0].set_xlim(0.5, 10.5)
        axes[0].set_xticks(range(1, 11))
    if ys:
        axes[1].hist(ys, bins=bins, color=COLOR_PINK, alpha=0.85, edgecolor=EDGE_PINK, linewidth=0.8)
        axes[1].set_xlabel(DIM_LABELS[DIMENSIONS.index(MODERATE_DIMS[1])], fontsize=10)
        axes[1].set_ylabel("Count", fontsize=10)
        axes[1].set_title(f"{DIM_LABELS[DIMENSIONS.index(MODERATE_DIMS[1])]} (n = {len(ys)})", fontsize=11)
        axes[1].set_xlim(0.5, 10.5)
        axes[1].set_xticks(range(1, 11))
    fig.suptitle("Objective dimensions (after binary pass, score 1–10)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_objective_dimensions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved objective dimensions histograms to {out_dir}")


def plot_overall_score_histogram(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Histogram: total + one per room type (2x2, flatter). Total uses different color; each subplot shows avg."""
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
    # Bar fill: lower alpha; avg line: dark shade of bar color per panel
    hist_fill_alpha = 0.35
    bar_colors = {"_total": "#1976D2", "livingroom": POINT_COLOR, "diningroom": POINT_COLOR, "bedroom": POINT_COLOR}
    avg_line_colors = {"_total": "#0D47A1", "livingroom": EDGE_COLOR, "diningroom": EDGE_COLOR, "bedroom": EDGE_COLOR}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    axes = axes.flatten()
    all_vals = by_room["_total"]
    bins = np.linspace(0, 10, 21) if all_vals else 10
    for idx, key in enumerate(room_order[:4]):
        ax = axes[idx]
        vals = by_room[key]
        color = bar_colors.get(key, POINT_COLOR)
        ax.hist(vals, bins=bins, color=color, alpha=hist_fill_alpha, edgecolor=EDGE_COLOR, linewidth=0.8)
        avg = float(np.mean(vals))
        line_color = avg_line_colors.get(key, EDGE_COLOR)
        ax.axvline(avg, color=line_color, linestyle="--", linewidth=1.2, alpha=0.95)
        ax.text(avg, ax.get_ylim()[1] * 0.92, f"avg = {avg:.2f}", fontsize=9, ha="left" if avg < 5 else "right", va="top", color=line_color)
        ax.set_xlabel("Overall score (avg of 4 higher-is-better dims)", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.set_title(f"{titles.get(key, key)} (n = {len(vals)})", fontsize=10)
        ax.set_xlim(0, 10)
    fig.suptitle("Overall score distribution (after binary pass)", fontsize=12, y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_dir / "histogram_overall_score.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved overall score histogram (total + by room) to {out_dir}")


def plot_dimension_violins(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Violin: 6 dimensions; objective dims (structural_complexity, object_density) = teal; others = soft purple. Lower alpha."""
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
    # Purple vs teal, slightly more saturated so they read well; alpha modest so fill is visible
    VIOLIN_MAIN = "#9575CD"
    VIOLIN_OBJECTIVE = "#00897B"
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = []
    plot_data = []
    labels_short = []
    colors = []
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
    ax.set_title("Dimension score distribution (after binary pass; teal = objective dims)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "violin_dimension_scores.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved dimension violin to {out_dir}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Plot VLM binary + score distributions.")
    parser.add_argument("--provider", type=str, default="gemini", help="vlm_scores/<provider>/")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (default: same as script, e.g. visualization/output/03060312/).")
    args = parser.parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_full_scores(args.provider)
    print(f"[plot] Loaded {len(records)} full-stage score JSONs from vlm_scores/{args.provider}")
    if not records:
        print("[plot] No records; nothing to plot.")
        return
    plot_binary_bars_by_room(records, out_dir)
    records_after_binary = [r for r in records if r.get("plausibility_pass") and r.get("color_pass")]
    print(f"[plot] After binary pass: {len(records_after_binary)} scenes for score histograms and violins")
    plot_objective_scatter(records_after_binary, out_dir)
    plot_overall_score_histogram(records_after_binary, out_dir)
    plot_dimension_violins(records_after_binary, out_dir)
    print(f"[plot] All figures in {out_dir}")


if __name__ == "__main__":
    main()
