#!/usr/bin/env python3
"""
Apply category_sampling_rules.json to category_inventory.json (final 120).

- Refreshes category_buckets in category_sampling_rules.json for every category seen in inventory.
- Writes per-scene sampleable stats to outputs/sampleable_per_scene_final120.json.
- Plots histograms (style aligned with filter_test/.../final_120/plot_vlm_binary_and_scores.py):
  distinct categories, total instances, movable_small instances, movable_large instances.

Pure Python + matplotlib; no Isaac.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Literal

import matplotlib

# Batch PNG output: default to Agg so a broken DISPLAY (e.g. X11 "Authorization required...")
# does not produce blank or missing figures after the first saves. Override with MPLBACKEND=TkAgg etc.
matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np

Bucket = Literal["static", "movable_small", "movable_large"]

THIS_DIR = Path(__file__).resolve().parent
RULES_PATH = THIS_DIR / "category_sampling_rules.json"
INVENTORY_PATH = THIS_DIR / "outputs" / "category_inventory.json"
OUT_STATS = THIS_DIR / "outputs" / "sampleable_per_scene_final120.json"
OUT_VIZ_DIR = THIS_DIR / "outputs" / "visualization"

# Match plot_vlm_binary_and_scores.py histogram colors
COLOR_BLUE = "#9BB8E8"
EDGE_BLUE = "#6B95D4"
COLOR_PINK = "#E8B4BC"
EDGE_PINK = "#C98A94"
COLOR_GREEN = "#A5D6A7"
EDGE_GREEN = "#66BB6A"
MEAN_LINE_COLOR = "#424242"


def _apply_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            pass


def _annotate_histogram_bars(
    ax,
    counts: np.ndarray,
    patches: list,
    *,
    fontsize: int = 8,
) -> None:
    """Draw scene count on top of each bar (skip empty bins to avoid clutter)."""
    ymax = float(np.max(counts)) if len(counts) else 0.0
    for rect, h in zip(patches, counts):
        h = float(h)
        if h <= 0:
            continue
        x = rect.get_x() + rect.get_width() / 2.0
        ax.text(
            x,
            h,
            str(int(h)),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color="#212121",
        )
    if ymax > 0:
        ax.set_ylim(0, ymax * 1.2)


def _savefig_and_verify(path: Path, fig) -> None:
    """Write PNG and warn if the file looks empty (common with misconfigured GUI backends)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    try:
        n = path.stat().st_size
    except OSError:
        n = 0
    if n < 800:
        print(f"[warn] {path} is only {n} bytes; check MPLBACKEND / DISPLAY.")


def load_taxonomy(path: Path) -> tuple[set[str], set[str], set[str], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    tax = data.get("taxonomy") or {}
    static = {str(x).strip().lower() for x in tax.get("static_explicit", []) if str(x).strip()}
    small = {str(x).strip().lower() for x in tax.get("movable_small", []) if str(x).strip()}
    large = {str(x).strip().lower() for x in tax.get("movable_large", []) if str(x).strip()}
    rules = tax.get("rules") or {}
    return static, small, large, rules


def classify_category(
    raw_name: str,
    static_explicit: set[str],
    movable_small: set[str],
    movable_large: set[str],
    rules: dict[str, Any],
) -> Bucket:
    name = str(raw_name).strip().lower()
    if not name:
        return "static"
    if rules.get("category_contains_factory_substring_is_static", True) and "factory" in name:
        return "static"
    if name in static_explicit:
        return "static"
    if name in movable_small:
        return "movable_small"
    if name in movable_large:
        return "movable_large"
    default = str(rules.get("default_unlisted", "static")).strip().lower()
    if default in ("movable_small", "movable_large"):
        return default  # type: ignore[return-value]
    return "static"


def all_inventory_categories(inv: dict[str, Any]) -> Iterable[str]:
    for e in inv.get("categories", []) or []:
        if isinstance(e, dict) and e.get("name"):
            yield str(e["name"])
    per = inv.get("per_scene") or {}
    if isinstance(per, dict):
        for _sid, cats in per.items():
            if isinstance(cats, dict):
                for k in cats:
                    yield str(k)


def refresh_rules_file(
    rules_path: Path,
    bucket_map: dict[str, str],
) -> None:
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    data["category_buckets"] = dict(sorted(bucket_map.items(), key=lambda kv: kv[0].lower()))
    rules_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(f"Missing inventory: {INVENTORY_PATH}")
    if not RULES_PATH.is_file():
        raise FileNotFoundError(f"Missing rules: {RULES_PATH}")

    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    static_e, mov_s, mov_l, rules = load_taxonomy(RULES_PATH)

    names = sorted({str(c).strip() for c in all_inventory_categories(inv) if str(c).strip()})
    bucket_map: dict[str, str] = {}
    for raw in names:
        key = str(raw).strip()
        b = classify_category(key, static_e, mov_s, mov_l, rules)
        bucket_map[key] = b

    refresh_rules_file(RULES_PATH, bucket_map)

    per_scene_in = inv.get("per_scene") or {}
    if not isinstance(per_scene_in, dict):
        raise ValueError("inventory per_scene must be a dict")

    per_scene_out: dict[str, Any] = {}
    n_distinct_list: list[int] = []
    n_total_list: list[int] = []
    n_small_list: list[int] = []
    n_large_list: list[int] = []

    for scene_id in sorted(per_scene_in.keys()):
        cats = per_scene_in[scene_id]
        if not isinstance(cats, dict):
            continue
        sampleable_counts: dict[str, int] = {}
        small_instances = 0
        large_instances = 0
        for cat_raw, count in cats.items():
            cat = str(cat_raw).strip()
            if not cat:
                continue
            b = classify_category(cat, static_e, mov_s, mov_l, rules)
            if b == "static":
                continue
            n = int(count)
            if b == "movable_small":
                small_instances += n
            elif b == "movable_large":
                large_instances += n
            sampleable_counts[cat] = sampleable_counts.get(cat, 0) + n

        distinct = sorted(sampleable_counts.keys())
        total = sum(sampleable_counts.values())
        n_distinct_list.append(len(distinct))
        n_total_list.append(total)
        n_small_list.append(small_instances)
        n_large_list.append(large_instances)

        per_scene_out[scene_id] = {
            "sampleable_categories": distinct,
            "n_distinct_sampleable_categories": len(distinct),
            "sampleable_instance_total": total,
            "sampleable_movable_small_instances": small_instances,
            "sampleable_movable_large_instances": large_instances,
            "sampleable_counts_by_category": dict(sorted(sampleable_counts.items(), key=lambda kv: kv[0].lower())),
        }

    payload = {
        "rules_path": str(RULES_PATH),
        "inventory_path": str(INVENTORY_PATH),
        "n_scenes": len(per_scene_out),
        "per_scene": per_scene_out,
        "summary": {
            "distinct_sampleable_categories_per_scene": {
                "min": min(n_distinct_list) if n_distinct_list else 0,
                "max": max(n_distinct_list) if n_distinct_list else 0,
                "mean": float(np.mean(n_distinct_list)) if n_distinct_list else 0.0,
                "median": float(np.median(n_distinct_list)) if n_distinct_list else 0.0,
            },
            "sampleable_instances_per_scene": {
                "min": min(n_total_list) if n_total_list else 0,
                "max": max(n_total_list) if n_total_list else 0,
                "mean": float(np.mean(n_total_list)) if n_total_list else 0.0,
                "median": float(np.median(n_total_list)) if n_total_list else 0.0,
            },
            "movable_small_instances_per_scene": {
                "min": min(n_small_list) if n_small_list else 0,
                "max": max(n_small_list) if n_small_list else 0,
                "mean": float(np.mean(n_small_list)) if n_small_list else 0.0,
                "median": float(np.median(n_small_list)) if n_small_list else 0.0,
            },
            "movable_large_instances_per_scene": {
                "min": min(n_large_list) if n_large_list else 0,
                "max": max(n_large_list) if n_large_list else 0,
                "mean": float(np.mean(n_large_list)) if n_large_list else 0.0,
                "median": float(np.median(n_large_list)) if n_large_list else 0.0,
            },
        },
    }
    OUT_STATS.parent.mkdir(parents=True, exist_ok=True)
    OUT_STATS.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    OUT_VIZ_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()

    # Histogram 1: distinct category counts (integer bins)
    d_min, d_max = (min(n_distinct_list), max(n_distinct_list)) if n_distinct_list else (0, 0)
    bins_distinct = np.arange(d_min - 0.5, d_max + 1.5, 1.0) if d_max >= d_min else np.arange(-0.5, 1.5, 1.0)

    fig1, ax1 = plt.subplots(figsize=(10, 4.5))
    n1, _b1, patches1 = ax1.hist(
        n_distinct_list,
        bins=bins_distinct,
        color=COLOR_BLUE,
        alpha=0.85,
        edgecolor=EDGE_BLUE,
        linewidth=0.8,
    )
    mean1 = float(np.mean(n_distinct_list)) if n_distinct_list else 0.0
    ax1.axvline(
        mean1,
        color=MEAN_LINE_COLOR,
        linestyle="--",
        linewidth=1.4,
        zorder=5,
        label=f"Mean = {mean1:.2f}",
    )
    _annotate_histogram_bars(ax1, n1, patches1, fontsize=9)
    xt1 = np.arange(d_min, d_max + 1, dtype=int)
    ax1.set_xticks(xt1)
    ax1.set_xticklabels([str(v) for v in xt1], fontsize=9)
    ax1.tick_params(axis="y", labelsize=9)
    ax1.set_xlabel("Distinct sampleable categories per scene", fontsize=10)
    ax1.set_ylabel("Number of scenes", fontsize=10)
    ax1.set_title(
        f"Distribution of sampleable category diversity (final 120, n = {len(n_distinct_list)})",
        fontsize=11,
    )
    ax1.legend(loc="upper right", fontsize=9, framealpha=0.92)
    fig1.tight_layout()
    p1 = OUT_VIZ_DIR / "histogram_distinct_sampleable_categories.png"
    _savefig_and_verify(p1, fig1)

    # Histogram 2: total instances (auto bins, ~15 bins)
    fig2, ax2 = plt.subplots(figsize=(11, 4.5))
    if n_total_list:
        t_min = int(min(n_total_list))
        t_max = int(max(n_total_list))
        # Integer counts -> one bin per count when range is modest (here max ~41)
        bins_total = np.arange(t_min - 0.5, t_max + 1.5, 1.0)
        n2, _b2, patches2 = ax2.hist(
            n_total_list,
            bins=bins_total,
            color=COLOR_PINK,
            alpha=0.85,
            edgecolor=EDGE_PINK,
            linewidth=0.8,
        )
        mean2 = float(np.mean(n_total_list))
        ax2.axvline(
            mean2,
            color=MEAN_LINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            zorder=5,
            label=f"Mean = {mean2:.2f}",
        )
        _annotate_histogram_bars(ax2, n2, patches2, fontsize=8)
        xt2 = np.arange(t_min, t_max + 1, dtype=int)
        ax2.set_xticks(xt2)
        ax2.set_xticklabels([str(v) for v in xt2], fontsize=8, rotation=45, ha="right")
        ax2.tick_params(axis="y", labelsize=9)
        ax2.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax2.set_xlabel("Total sampleable object instances per scene", fontsize=10)
    ax2.set_ylabel("Number of scenes", fontsize=10)
    ax2.set_title(
        f"Distribution of sampleable instance counts (final 120, n = {len(n_total_list)})",
        fontsize=11,
    )
    fig2.tight_layout()
    p2 = OUT_VIZ_DIR / "histogram_sampleable_instance_totals.png"
    _savefig_and_verify(p2, fig2)

    # Histogram 3: movable_small instance counts per scene
    fig3, ax3 = plt.subplots(figsize=(11, 4.5))
    if n_small_list:
        s_min = int(min(n_small_list))
        s_max = int(max(n_small_list))
        bins_small = np.arange(s_min - 0.5, s_max + 1.5, 1.0)
        n3, _b3, patches3 = ax3.hist(
            n_small_list,
            bins=bins_small,
            color=COLOR_BLUE,
            alpha=0.85,
            edgecolor=EDGE_BLUE,
            linewidth=0.8,
        )
        mean3 = float(np.mean(n_small_list))
        ax3.axvline(
            mean3,
            color=MEAN_LINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            zorder=5,
            label=f"Mean = {mean3:.2f}",
        )
        _annotate_histogram_bars(ax3, n3, patches3, fontsize=8)
        xs = np.arange(s_min, s_max + 1, dtype=int)
        ax3.set_xticks(xs)
        ax3.set_xticklabels([str(v) for v in xs], fontsize=8, rotation=45, ha="right")
        ax3.tick_params(axis="y", labelsize=9)
        ax3.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax3.set_xlabel("Movable-small instance count per scene", fontsize=10)
    ax3.set_ylabel("Number of scenes", fontsize=10)
    ax3.set_title(
        f"Movable-small sampleable instances (final 120, n = {len(n_small_list)})",
        fontsize=11,
    )
    fig3.tight_layout()
    p3 = OUT_VIZ_DIR / "histogram_sampleable_movable_small_instances.png"
    _savefig_and_verify(p3, fig3)

    # Histogram 4: movable_large instance counts per scene
    fig4, ax4 = plt.subplots(figsize=(10, 4.5))
    if n_large_list:
        l_min = int(min(n_large_list))
        l_max = int(max(n_large_list))
        bins_large = np.arange(l_min - 0.5, l_max + 1.5, 1.0)
        n4, _b4, patches4 = ax4.hist(
            n_large_list,
            bins=bins_large,
            color=COLOR_GREEN,
            alpha=0.85,
            edgecolor=EDGE_GREEN,
            linewidth=0.8,
        )
        mean4 = float(np.mean(n_large_list))
        ax4.axvline(
            mean4,
            color=MEAN_LINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            zorder=5,
            label=f"Mean = {mean4:.2f}",
        )
        _annotate_histogram_bars(ax4, n4, patches4, fontsize=9)
        xl = np.arange(l_min, l_max + 1, dtype=int)
        ax4.set_xticks(xl)
        ax4.set_xticklabels([str(v) for v in xl], fontsize=9)
        ax4.tick_params(axis="y", labelsize=9)
        ax4.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax4.set_xlabel("Movable-large instance count per scene", fontsize=10)
    ax4.set_ylabel("Number of scenes", fontsize=10)
    ax4.set_title(
        f"Movable-large sampleable instances (final 120, n = {len(n_large_list)})",
        fontsize=11,
    )
    fig4.tight_layout()
    p4 = OUT_VIZ_DIR / "histogram_sampleable_movable_large_instances.png"
    _savefig_and_verify(p4, fig4)

    # Combined panel so both distributions appear in one file (easier to spot in the file tree).
    fig5, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 4.5))
    if n_small_list:
        s_min = int(min(n_small_list))
        s_max = int(max(n_small_list))
        bs = np.arange(s_min - 0.5, s_max + 1.5, 1.0)
        c_s, _, pat_s = ax_a.hist(
            n_small_list,
            bins=bs,
            color=COLOR_BLUE,
            alpha=0.85,
            edgecolor=EDGE_BLUE,
            linewidth=0.8,
        )
        m_s = float(np.mean(n_small_list))
        ax_a.axvline(
            m_s,
            color=MEAN_LINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            zorder=5,
            label=f"Mean = {m_s:.2f}",
        )
        _annotate_histogram_bars(ax_a, c_s, pat_s, fontsize=7)
        xsa = np.arange(s_min, s_max + 1, dtype=int)
        ax_a.set_xticks(xsa)
        ax_a.set_xticklabels([str(v) for v in xsa], fontsize=7, rotation=45, ha="right")
        ax_a.legend(loc="upper right", fontsize=8, framealpha=0.92)
    ax_a.set_xlabel("Movable-small instances / scene", fontsize=9)
    ax_a.set_ylabel("Scenes", fontsize=9)
    ax_a.set_title("Movable-small (final 120)", fontsize=10)

    if n_large_list:
        l_min = int(min(n_large_list))
        l_max = int(max(n_large_list))
        bl = np.arange(l_min - 0.5, l_max + 1.5, 1.0)
        c_l, _, pat_l = ax_b.hist(
            n_large_list,
            bins=bl,
            color=COLOR_GREEN,
            alpha=0.85,
            edgecolor=EDGE_GREEN,
            linewidth=0.8,
        )
        m_l = float(np.mean(n_large_list))
        ax_b.axvline(
            m_l,
            color=MEAN_LINE_COLOR,
            linestyle="--",
            linewidth=1.4,
            zorder=5,
            label=f"Mean = {m_l:.2f}",
        )
        _annotate_histogram_bars(ax_b, c_l, pat_l, fontsize=8)
        xla = np.arange(l_min, l_max + 1, dtype=int)
        ax_b.set_xticks(xla)
        ax_b.set_xticklabels([str(v) for v in xla], fontsize=8)
        ax_b.legend(loc="upper right", fontsize=8, framealpha=0.92)
    ax_b.set_xlabel("Movable-large instances / scene", fontsize=9)
    ax_b.set_ylabel("Scenes", fontsize=9)
    ax_b.set_title("Movable-large (final 120)", fontsize=10)
    fig5.suptitle("Sampleable instances by size bucket", fontsize=11, y=1.02)
    fig5.tight_layout()
    p5 = OUT_VIZ_DIR / "histogram_movable_small_and_large_combined.png"
    _savefig_and_verify(p5, fig5)

    print(f"Updated category buckets in {RULES_PATH}")
    print(f"Wrote {OUT_STATS}")
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")
    print(f"Wrote {p3}")
    print(f"Wrote {p4}")
    print(f"Wrote {p5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
