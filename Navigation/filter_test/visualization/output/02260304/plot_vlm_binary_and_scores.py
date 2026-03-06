#!/usr/bin/env python3
"""
Visualize VLM scoring results: binary pass/fail, two objective dimensions scatter,
overall score histogram, and per-dimension violin. Reads full-stage JSONs from
vlm_scores/<provider>/<room_type>/*.json. Style matches plot_vlm_agreement (purple, seaborn-whitegrid).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np

# Match plot_vlm_agreement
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
MODERATE_DIMS = ["structural_complexity", "object_density"]  # two objective (difficulty) dimensions
HIGHER_DIMS = [
    "structural_plausibility",
    "visual_clarity",
    "object_plausibility",
    "traversable_space",
]

SCRIPT_DIR = Path(__file__).resolve().parent
VLM_SCORES_ROOT = SCRIPT_DIR.parent / "vlm_scores"
OUTPUT_DIR = SCRIPT_DIR / "output"

# Colors: match plot_vlm_agreement (purple scheme)
POINT_COLOR = "#8E24AA"
EDGE_COLOR = "#311B92"
FILL_ALPHA = 0.42
DIAG_COLOR = "#9E9E9E"
PASS_COLOR = "#1E8449"
FAIL_COLOR = "#C62828"


def load_full_scores(provider: str = "gemini") -> List[Dict[str, Any]]:
    """Load all full-stage score JSONs (with binary + scores). Returns list of record dicts."""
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
            records.append(data)
    return records


def plot_binary_bars(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Horizontal bar chart: 3 rows — Overall pass/fail, Color pass/fail, Plausibility pass/fail."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass
    n = len(records)
    overall_pass = sum(1 for r in records if r.get("plausibility_pass") and r.get("color_pass"))
    overall_fail = n - overall_pass
    color_pass = sum(1 for r in records if r.get("color_pass"))
    color_fail = n - color_pass
    plaus_pass = sum(1 for r in records if r.get("plausibility_pass"))
    plaus_fail = n - plaus_pass

    fig, axes = plt.subplots(3, 1, figsize=(6, 5))
    labels = ["Overall (both pass)", "Color", "Plausibility"]
    pass_vals = [overall_pass, color_pass, plaus_pass]
    fail_vals = [overall_fail, color_fail, plaus_fail]
    for ax, label, p, f in zip(axes, labels, pass_vals, fail_vals):
        ax.barh(0, p, height=0.5, color=PASS_COLOR, alpha=0.85, label="Pass", edgecolor=EDGE_COLOR, linewidth=0.8)
        ax.barh(1, f, height=0.5, color=FAIL_COLOR, alpha=0.85, label="Fail", edgecolor=EDGE_COLOR, linewidth=0.8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Pass", "Fail"], fontsize=10)
        ax.set_xlim(0, max(n, 1))
        ax.set_ylabel(label, fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
        for i, v in enumerate([p, f]):
            ax.text(v + 0.3, i, str(v), va="center", fontsize=10)
    axes[0].set_title(f"Binary checks (n = {n} scenes)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "binary_pass_fail_bars.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved binary bar chart to {out_dir}")


def plot_objective_scatter(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Scatter: structural_complexity vs object_density. Style matches plot_vlm_agreement (purple, star markers, band, diagonal)."""
    if not MODERATE_DIMS or len(MODERATE_DIMS) != 2:
        return
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass
    point_color = "#8E24AA"
    edge_color = "#311B92"
    diag_color = "#9E9E9E"
    pairs = []
    for r in records:
        sc = r.get("scores") or {}
        x = sc.get(MODERATE_DIMS[0], {}).get("score")
        y = sc.get(MODERATE_DIMS[1], {}).get("score")
        if x is not None and y is not None:
            pairs.append((int(x), int(y)))
    if not pairs:
        print("[plot] No data for objective scatter; skip.")
        return
    n = len(pairs)
    counts = Counter(pairs)
    xy = list(counts.keys())
    cnt = list(counts.values())
    xs = [x for x, y in xy]
    ys = [y for x, y in xy]
    s_base = 55
    sizes = [s_base * c * c for c in cnt]
    # Same as plot_vlm_agreement: band |x−y| ≤ 1, diagonal y=x, dotted y=x±1
    lims = (0.5, 10.5)
    fig, ax = plt.subplots(figsize=(6, 6))
    x_fill = np.linspace(lims[0], lims[1], 200)
    y_low = np.maximum(lims[0], x_fill - 1)
    y_high = np.minimum(lims[1], x_fill + 1)
    ax.fill_between(x_fill, y_low, y_high, color="#B39DDB", alpha=0.18, zorder=0)
    ax.plot([1.5, 10.5], [0.5, 9.5], color=diag_color, ls=":", lw=0.9, zorder=1)
    ax.plot([0.5, 9.5], [1.5, 10.5], color=diag_color, ls=":", lw=0.9, zorder=1)
    ax.plot(lims, lims, color=diag_color, ls="--", lw=1.0, label="y = x", zorder=1)
    ax.scatter(
        xs, ys, s=sizes, alpha=0.42, c=point_color, marker="*",
        edgecolors=edge_color, linewidths=0.9, zorder=2,
    )
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(DIM_LABELS[DIMENSIONS.index(MODERATE_DIMS[0])], fontsize=10)
    ax.set_ylabel(DIM_LABELS[DIMENSIONS.index(MODERATE_DIMS[1])], fontsize=10)
    ax.set_xticks(range(1, 11))
    ax.set_yticks(range(1, 11))
    ax.set_title(f"Objective dimensions (n = {n} scenes)", fontsize=11)
    ax.text(0.02, 0.98, f"n = {n}", transform=ax.transAxes, fontsize=7, va="top", ha="left", color=".5")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "scatter_objective_dimensions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved objective scatter to {out_dir}")


def plot_overall_score_histogram(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Histogram of avg_score_higher (average of 4 higher-is-better dimensions)."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass
    vals = []
    for r in records:
        v = r.get("avg_score_higher")
        if v is not None:
            vals.append(float(v))
    if not vals:
        print("[plot] No avg_score_higher for histogram; skip.")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(vals, bins=min(15, max(5, len(set(vals)))), color=POINT_COLOR, alpha=0.6, edgecolor=EDGE_COLOR, linewidth=0.8)
    ax.set_xlabel("Overall score (avg of 4 higher-is-better dims)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title(f"Overall score distribution (n = {len(vals)})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "histogram_overall_score.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved overall score histogram to {out_dir}")


def plot_dimension_violins(records: List[Dict[str, Any]], out_dir: Path) -> None:
    """Violin plot: score distribution per dimension (6 dimensions)."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass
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
    positions = []
    plot_data = []
    labels_short = []
    for i, d in enumerate(DIMENSIONS):
        if data_by_dim[d]:
            positions.append(i)
            plot_data.append(data_by_dim[d])
            labels_short.append(DIM_LABELS[i].replace(" ", "\n"))
    parts = ax.violinplot(plot_data, positions=positions, showmeans=True, showmedians=True)
    for pc in parts["bodies"]:
        pc.set_facecolor(POINT_COLOR)
        pc.set_alpha(0.5)
        pc.set_edgecolor(EDGE_COLOR)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels_short, fontsize=9)
    ax.set_ylabel("Score (1–10)", fontsize=10)
    ax.set_ylim(0.5, 10.5)
    ax.set_title("Dimension score distribution", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "violin_dimension_scores.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved dimension violin to {out_dir}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Plot VLM binary + score distributions.")
    parser.add_argument("--provider", type=str, default="gemini", help="vlm_scores/<provider>/")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (default: visualization/output).")
    args = parser.parse_args()
    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_full_scores(args.provider)
    print(f"[plot] Loaded {len(records)} full-stage score JSONs from vlm_scores/{args.provider}")
    if not records:
        print("[plot] No records; nothing to plot.")
        return
    plot_binary_bars(records, out_dir)
    plot_objective_scatter(records, out_dir)
    plot_overall_score_histogram(records, out_dir)
    plot_dimension_violins(records, out_dir)
    print(f"[plot] All figures in {out_dir}")


if __name__ == "__main__":
    main()
