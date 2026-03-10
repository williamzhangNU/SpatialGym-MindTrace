#!/usr/bin/env python3
"""
Plot VLM results for InternScenes final 120.

- Binary chart (1): Uses ALL 过vlm scenes (from vlm_scores, bedroom/diningroom/livingroom only).
  Total = scenes that went through VLM (excludes manually screened-out, not-run-VLM scenes).
- Other 3 charts: Use ONLY the final 120 selected scenes.

VLM scores from: filter_test/vlm_scores (merged batch1 + batch2).
Metadata: filter_test/scene_lists/internscenes/internscenes_final_metadata.json

Output: 4 figures in this folder (final_120/).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Set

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

SCRIPT_DIR = Path(__file__).resolve().parent
FILTER_TEST = SCRIPT_DIR.parent.parent.parent
VLM_SCORES_ROOT = FILTER_TEST / "vlm_scores"
META_PATH = FILTER_TEST / "scene_lists" / "internscenes" / "internscenes_final_metadata.json"
OUTPUT_DIR = SCRIPT_DIR

# Only InternScenes room types (过vlm = these rooms only, exclude sage-10k etc.)
INTERNSCENES_ROOMS = {"bedroom", "diningroom", "livingroom"}

POINT_COLOR = "#8E24AA"
EDGE_COLOR = "#311B92"
ROOM_OVERALL_PASS = "#064E23"
ROOM_OVERALL_FAIL = "#8B0000"
ROOM_SUB_PASS = "#4CAF50"
ROOM_SUB_FAIL = "#EF5350"
TOTAL_OVERALL_PASS = "#0D47A1"
TOTAL_OVERALL_FAIL = "#455A64"
TOTAL_SUB_PASS = "#42A5F5"
TOTAL_SUB_FAIL = "#90A4AE"


def load_full_scores(provider: str = "gemini", rooms_only: bool = True) -> List[Dict[str, Any]]:
    """Load VLM score JSONs. If rooms_only, only bedroom/diningroom/livingroom (过vlm set)."""
    root = VLM_SCORES_ROOT / provider
    if not root.exists():
        return []
    records: List[Dict[str, Any]] = []
    for room_dir in sorted(root.iterdir()):
        if not room_dir.is_dir():
            continue
        room_type = room_dir.name
        if rooms_only and room_type not in INTERNSCENES_ROOMS:
            continue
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


def load_final_120_ids() -> Set[str]:
    """scene_ids that made it to the final 120."""
    if not META_PATH.exists():
        return set()
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return set(meta.get("scene_ids_final_keep", []))


def load_with_vlm_ids() -> Set[str]:
    """scene_ids that 过vlm (have VLM scores, exclude 手动筛掉不做vlm)."""
    if not META_PATH.exists():
        return set()
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    ids: Set[str] = set()
    for e in meta.get("entries", []):
        r1_avg = e.get("r1_avg_score_higher")
        r2_plaus = e.get("r2_plausibility_pass")
        r2_color = e.get("r2_color_pass")
        r2_avg = e.get("r2_avg_score_higher")
        if r1_avg is not None or r2_plaus is not None or r2_color is not None or r2_avg is not None:
            ids.add(e["scene_id"])
    return ids


def _apply_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass


def plot_binary_bars_by_room(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Binary pass/fail: 过vlm total + by room."""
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

    draw_one(axes[0], records, "Total (过vlm)", use_total_colors=True)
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
    print(f"[plot] Saved binary bar chart to {out_dir}")


def plot_objective_scatter(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Objective dimensions histograms (final 120 only)."""
    if not MODERATE_DIMS or len(MODERATE_DIMS) != 2:
        return
    _apply_style()
    xs, ys = [], []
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
    fig.suptitle("Objective dimensions (final 120, after binary pass)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_objective_dimensions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved objective dimensions histograms to {out_dir}")


def plot_overall_score_histogram(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Overall score histogram (final 120 only, total + by room)."""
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
    fig.suptitle("Overall score distribution (final 120, after binary pass)", fontsize=12, y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_dir / "histogram_overall_score.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved overall score histogram to {out_dir}")


def plot_dimension_violins(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Dimension violin (final 120 only)."""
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
    VIOLIN_MAIN = "#9575CD"
    VIOLIN_OBJECTIVE = "#00897B"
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
    ax.set_title("Dimension score distribution (final 120; teal = objective dims)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "violin_dimension_scores.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved dimension violin to {out_dir}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Plot VLM binary (过vlm) + scores (final 120).")
    parser.add_argument("--provider", type=str, default="gemini")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load from vlm_scores (bedroom/diningroom/livingroom only)
    records_raw = load_full_scores(args.provider, rooms_only=True)
    with_vlm_ids = load_with_vlm_ids()
    # Binary: filter to metadata's 过vlm set (exclude 手动筛掉不做vlm)
    records_all = [r for r in records_raw if r.get("_scene_id") in with_vlm_ids]
    print(f"[plot] 过vlm (metadata): {len(with_vlm_ids)} | vlm_scores records: {len(records_raw)} | filtered: {len(records_all)}")

    final_120_ids = load_final_120_ids()
    print(f"[plot] Final 120 scene_ids: {len(final_120_ids)}")

    if not records_all:
        print("[plot] No records; nothing to plot.")
        return

    # 1. Binary: use all 过vlm records
    plot_binary_bars_by_room(records_all, out_dir)

    # 2–4. Score charts: only final 120 that passed binary
    records_final = [r for r in records_all if r.get("_scene_id") in final_120_ids]
    records_final_binary_pass = [r for r in records_final if r.get("plausibility_pass") and r.get("color_pass")]

    print(f"[plot] Final 120 with VLM: {len(records_final)}, after binary pass: {len(records_final_binary_pass)}")

    if not records_final_binary_pass:
        print("[plot] No final-120 records after binary pass; skipping score charts.")
        return

    plot_objective_scatter(records_final_binary_pass, out_dir)
    plot_overall_score_histogram(records_final_binary_pass, out_dir)
    plot_dimension_violins(records_final_binary_pass, out_dir)
    print(f"[plot] All figures in {out_dir}")


if __name__ == "__main__":
    main()
