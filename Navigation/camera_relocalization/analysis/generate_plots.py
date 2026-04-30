"""Generate D score / Vis distribution websites from difficulty_scores.json.

Scans all scenes in a test_subset directory and produces:
  - <out_dir>/d_score_distribution/index.html  — D score + path-length, pre/post joint filter
  - <out_dir>/vis_distribution/index.html       — Omni-vis histograms

Joint (D-score, path-length) tier filter is applied at preprocess time
(``precompute_difficulty.py::_assign_tier``); each scene's
``difficulty_scores.json`` carries:
  - ``pairs[*]``: only pairs that matched a tier (post-filter)
  - ``stats.pre_filter.{d,len}_bin_counts``: histograms over all candidate
    pairs (pre-filter), so we can plot the "before vs after" comparison.

Usage:
    python generate_plots.py \
        --data-dir /home/user/jingwen/Data/test_subset \
        --out-dir  /home/user/jingwen/Data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Joint (D-score, path-length) tier constraints. Must stay in sync with
# ``camera_relocalization/constants.py::DIFFICULTY_CONSTRAINTS`` and
# ``precompute_difficulty.py::_CONSTRAINTS``.
_TIERS: dict[int, dict[str, tuple]] = {
    1: {"d_range": (0.0, 1.5),  "len_range": (1, 6)},
    2: {"d_range": (1.5, 2.5),  "len_range": (7, 11)},
    3: {"d_range": (2.5, 5.0),  "len_range": (12, 20)},
}
_COLORS = {1: "#2ecc71", 2: "#e67e22", 3: "#e74c3c"}
_LABELS = {1: "D1 Easy", 2: "D2 Medium", 3: "D3 Hard"}


def _label(tier: int) -> str:
    """``D1 Easy [D 0.0-1.5, len 1-6]``."""
    cons = _TIERS[tier]
    d_lo, d_hi = cons["d_range"]
    l_lo, l_hi = cons["len_range"]
    return f"{_LABELS[tier]} [D {d_lo}-{d_hi}, len {l_lo}-{l_hi}]"


def find_scenes(data_dir: Path) -> list[tuple[str, Path]]:
    """Return list of (scene_name, json_path) for all scenes with difficulty_scores.json."""
    return [(p.parent.name, p) for p in sorted(data_dir.rglob("difficulty_scores.json"))]


def load_omni_vis_values(scene_dir: Path) -> list[float]:
    """Per-position omni_vis = sum of W_sums across 4 yaws at that (ix, iy).

    Returns empty list if visibility.json is missing.
    """
    vis_path = scene_dir / "visibility.json"
    if not vis_path.exists():
        return []
    data = json.loads(vis_path.read_text())
    states = data.get("states", [])
    w_sums = data.get("W_sums", [])
    if len(states) != len(w_sums):
        return []
    by_pos: dict[tuple[int, int], float] = {}
    for (ix, iy, _), w in zip(states, w_sums):
        by_pos[(ix, iy)] = by_pos.get((ix, iy), 0.0) + float(w)
    return list(by_pos.values())


# -- D-score / path-length plots ------------------------------------------------

def _shade_d_tiers(ax, x_max: float = 5.0) -> None:
    """Shade D-score axis with tier bands (only the filtered range)."""
    for tier, cons in _TIERS.items():
        lo, hi = cons["d_range"]
        ax.axvspan(lo, min(hi, x_max), alpha=0.10, color=_COLORS[tier], label=_label(tier))


def _shade_len_tiers(ax) -> None:
    """Shade path-length axis with tier bands."""
    for tier, cons in _TIERS.items():
        lo, hi = cons["len_range"]
        ax.axvspan(lo - 0.5, hi + 0.5, alpha=0.10, color=_COLORS[tier])


def plot_scene_distribution(
    scene_name: str,
    pre_d_edges: list[float],
    pre_d_counts: list[int],
    pre_len_edges: list[int],
    pre_len_counts: list[int],
    post_d: list[float],
    post_len: list[int],
    post_tiers: list[int],
    out_path: Path,
) -> None:
    """4-panel figure: D pre / D post / Len pre / Len post for one scene."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    pre_n = sum(pre_d_counts)
    post_n = len(post_d)

    # Top-left: D pre-filter (full range up to 30)
    ax = axes[0, 0]
    _shade_d_tiers(ax, x_max=5.0)
    if pre_n:
        bin_centers = (np.asarray(pre_d_edges[:-1]) + np.asarray(pre_d_edges[1:])) / 2
        widths = np.diff(pre_d_edges)
        ax.bar(bin_centers, pre_d_counts, width=widths, color="#7f8c8d",
               alpha=0.8, edgecolor="none")
    ax.set_title(f"D-score (pre-filter, all candidates) — N={pre_n:,}", fontsize=10)
    ax.set_xlabel("D score")
    ax.set_ylabel("count")
    ax.set_xlim(0, 30)
    ax.legend(fontsize=7, loc="upper right")

    # Top-right: D post-filter (kept pairs only, 0-5)
    ax = axes[0, 1]
    _shade_d_tiers(ax, x_max=5.0)
    if post_n:
        ax.hist(post_d, bins=np.arange(0, 5.05, 0.1), color="#2980b9", alpha=0.85, edgecolor="none")
    counts = {t: post_tiers.count(t) for t in (1, 2, 3)}
    info = " ".join(f"d{t}={counts[t]:,} ({100*counts[t]//max(post_n,1)}%)" for t in (1, 2, 3))
    ax.set_title(f"D-score (post-filter, kept pairs) — N={post_n:,}  | {info}", fontsize=10)
    ax.set_xlabel("D score")
    ax.set_ylabel("count")
    ax.set_xlim(0, 5)
    ax.legend(fontsize=7, loc="upper right")

    # Bottom-left: path length pre-filter
    ax = axes[1, 0]
    _shade_len_tiers(ax)
    if pre_n:
        bin_centers = (np.asarray(pre_len_edges[:-1]) + np.asarray(pre_len_edges[1:])) / 2
        ax.bar(bin_centers, pre_len_counts, width=1.0, color="#7f8c8d",
               alpha=0.8, edgecolor="none")
    ax.set_title("Path length (pre-filter)", fontsize=10)
    ax.set_xlabel("path length (cells)")
    ax.set_ylabel("count")
    ax.set_xlim(0, 30)

    # Bottom-right: path length post-filter, by tier
    ax = axes[1, 1]
    _shade_len_tiers(ax)
    if post_n:
        for tier in (1, 2, 3):
            tier_lens = [post_len[i] for i in range(post_n) if post_tiers[i] == tier]
            if tier_lens:
                ax.hist(tier_lens, bins=np.arange(0.5, 21.5, 1.0), color=_COLORS[tier],
                        alpha=0.7, edgecolor="white", linewidth=0.5,
                        label=f"d{tier} (n={len(tier_lens):,})")
    ax.set_title("Path length (post-filter, by tier)", fontsize=10)
    ax.set_xlabel("path length (cells)")
    ax.set_ylabel("count")
    ax.set_xlim(0, 22)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(scene_name, fontsize=12, y=1.00)
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_overall_distribution(
    pre_d_total: np.ndarray,
    pre_len_total: np.ndarray,
    post_d: list[float],
    post_len: list[int],
    post_tiers: list[int],
    n_scenes: int,
    out_path: Path,
) -> None:
    """4-panel figure for aggregate pre/post across all scenes."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.5))
    pre_n = int(pre_d_total.sum())
    post_n = len(post_d)

    # Top-left: D pre-filter
    ax = axes[0, 0]
    _shade_d_tiers(ax, x_max=5.0)
    edges = np.arange(0.0, 30.5, 0.5)
    centers = (edges[:-1] + edges[1:]) / 2
    widths = np.diff(edges)
    if pre_n:
        ax.bar(centers, pre_d_total, width=widths, color="#7f8c8d", alpha=0.8, edgecolor="none")
    ax.set_title(f"D-score pre-filter — N={pre_n:,}  (all {n_scenes} scenes)", fontsize=11)
    ax.set_xlabel("D score")
    ax.set_ylabel("count")
    ax.set_xlim(0, 30)
    ax.legend(fontsize=8, loc="upper right")

    # Top-right: D post-filter
    ax = axes[0, 1]
    _shade_d_tiers(ax, x_max=5.0)
    if post_n:
        ax.hist(post_d, bins=np.arange(0, 5.05, 0.05), color="#2980b9", alpha=0.85, edgecolor="none")
    counts = {t: post_tiers.count(t) for t in (1, 2, 3)}
    info = "  ".join(f"d{t}={counts[t]:,} ({100*counts[t]//max(post_n,1)}%)" for t in (1, 2, 3))
    ax.set_title(f"D-score post-filter — N={post_n:,}  | {info}", fontsize=11)
    ax.set_xlabel("D score")
    ax.set_ylabel("count")
    ax.set_xlim(0, 5)
    ax.legend(fontsize=8, loc="upper right")

    # Bottom-left: path length pre-filter
    ax = axes[1, 0]
    _shade_len_tiers(ax)
    if pre_n:
        edges_l = np.arange(0.5, 31.5, 1.0)
        centers_l = (edges_l[:-1] + edges_l[1:]) / 2
        ax.bar(centers_l, pre_len_total, width=1.0, color="#7f8c8d", alpha=0.8, edgecolor="none")
    ax.set_title("Path length pre-filter", fontsize=11)
    ax.set_xlabel("path length")
    ax.set_ylabel("count")
    ax.set_xlim(0, 30)

    # Bottom-right: path length post-filter by tier
    ax = axes[1, 1]
    _shade_len_tiers(ax)
    if post_n:
        for tier in (1, 2, 3):
            tier_lens = [post_len[i] for i in range(post_n) if post_tiers[i] == tier]
            if tier_lens:
                ax.hist(tier_lens, bins=np.arange(0.5, 21.5, 1.0), color=_COLORS[tier],
                        alpha=0.75, edgecolor="white", linewidth=0.5,
                        label=f"d{tier} (n={len(tier_lens):,})")
    ax.set_title("Path length post-filter (by tier)", fontsize=11)
    ax.set_xlabel("path length")
    ax.set_ylabel("count")
    ax.set_xlim(0, 22)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_per_scene_comparison(
    per_scene_tier_counts: dict[str, dict[int, int]],
    out_path: Path,
) -> None:
    """Stacked bar chart: % d1/d2/d3 per scene (post-filter)."""
    scenes = list(per_scene_tier_counts.keys())
    pct: dict[int, list[float]] = {1: [], 2: [], 3: []}
    for scene in scenes:
        tc = per_scene_tier_counts[scene]
        total = sum(tc.values()) or 1
        for t in (1, 2, 3):
            pct[t].append(100 * tc.get(t, 0) / total)

    x = np.arange(len(scenes))
    fig, ax = plt.subplots(figsize=(max(8, len(scenes) * 0.8), 4))
    ax.bar(x, pct[1], label=_LABELS[1], color=_COLORS[1], alpha=0.85)
    ax.bar(x, pct[2], bottom=pct[1], label=_LABELS[2], color=_COLORS[2], alpha=0.85)
    ax.bar(x, pct[3], bottom=[a + b for a, b in zip(pct[1], pct[2])],
           label=_LABELS[3], color=_COLORS[3], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(scenes, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("% of post-filter pairs")
    ax.set_ylim(0, 100)
    ax.set_title("Difficulty distribution per scene (joint D + len filter)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# -- Vis (omni) plots ----------------------------------------------------------

def plot_omni_vis_hist(values: list[float], scene_name: str, out_path: Path) -> None:
    """Histogram of per-position omni_vis with low-tail percentile markers."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    if values:
        vals = np.array(values)
        hi = float(np.percentile(vals, 99))
        ax.hist(vals, bins=60, range=(0, hi), color="#7b68ae", alpha=0.85, edgecolor="none")
        for q, color in [(5, "#e74c3c"), (10, "#e67e22"), (25, "#2ecc71")]:
            v = float(np.percentile(vals, q))
            ax.axvline(v, color=color, linestyle="--", linewidth=1.2, alpha=0.9,
                       label=f"p{q}={v:.2f}")
        ax.set_title(f"{scene_name} — {len(vals):,} positions, "
                     f"min={vals.min():.2f} p50={np.median(vals):.2f} max={vals.max():.2f}",
                     fontsize=10)
    else:
        ax.set_title(f"{scene_name} — no visibility data", fontsize=10)
    ax.set_xlabel("omni_vis (sum of 4 yaw W_sums)")
    ax.set_ylabel("Positions")
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_overall_omni_vis_hist(all_values: dict[str, list[float]], out_path: Path) -> None:
    """Overall omni_vis histogram across all scenes with low-tail markers."""
    flat = [v for vs in all_values.values() for v in vs]
    fig, ax = plt.subplots(figsize=(8, 4))
    if flat:
        vals = np.array(flat)
        hi = float(np.percentile(vals, 99))
        ax.hist(vals, bins=80, range=(0, hi), color="#7b68ae", alpha=0.85, edgecolor="none")
        for q, color in [(5, "#e74c3c"), (10, "#e67e22"), (15, "#f39c12"),
                         (20, "#27ae60"), (25, "#16a085")]:
            v = float(np.percentile(vals, q))
            ax.axvline(v, color=color, linestyle="--", linewidth=1.3, alpha=0.9,
                       label=f"p{q}={v:.2f}")
        n = len(all_values)
        ax.set_title(f"All {n} scenes — {len(vals):,} positions  "
                     f"min={vals.min():.2f} p50={np.median(vals):.2f} max={vals.max():.2f}",
                     fontsize=10)
    ax.set_xlabel("omni_vis (sum of 4 yaw W_sums)")
    ax.set_ylabel("Positions")
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_omni_vis_bars(vis_stats: dict[str, dict], out_path: Path) -> None:
    """Box-plot style bar chart of omni_vis percentiles per scene."""
    scenes = list(vis_stats.keys())
    p50 = [vis_stats[s].get("p50", 0) for s in scenes]
    p25 = [vis_stats[s].get("p25", 0) for s in scenes]
    p75 = [vis_stats[s].get("p75", 0) for s in scenes]
    mins = [vis_stats[s].get("min", 0) for s in scenes]
    maxs = [vis_stats[s].get("max", 0) for s in scenes]

    x = np.arange(len(scenes))
    fig, ax = plt.subplots(figsize=(max(8, len(scenes) * 0.8), 4))
    ax.bar(x, p50, color="#7b68ae", alpha=0.85, label="p50 (median)")
    ax.errorbar(x, p50,
                yerr=[np.array(p50) - np.array(p25), np.array(p75) - np.array(p50)],
                fmt="none", color="black", capsize=4, linewidth=1.5, label="p25–p75")
    ax.scatter(x, mins, marker="_", color="#e74c3c", s=60, zorder=5, label="min")
    ax.scatter(x, maxs, marker="_", color="#27ae60", s=60, zorder=5, label="max")
    ax.set_xticks(x)
    ax.set_xticklabels(scenes, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Omni-vis score")
    ax.set_title("Omnidirectional visibility per scene (sum of 4 yaw FOV scores)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# -- HTML generation -----------------------------------------------------------

def _tier_legend_html() -> str:
    """Inline tier definition table for the HTML banner."""
    rows = "".join(
        f"<li><b style='color:{_COLORS[t]}'>{_LABELS[t]}</b>: D in "
        f"[{_TIERS[t]['d_range'][0]}, {_TIERS[t]['d_range'][1]}), "
        f"len in [{_TIERS[t]['len_range'][0]}, {_TIERS[t]['len_range'][1]}]</li>"
        for t in (1, 2, 3)
    )
    return f"<ul style='margin:6px 0;padding-left:20px'>{rows}</ul>"


def generate_d_score_website(
    per_scene_pngs: dict[str, str],
    per_scene_stats: dict[str, dict],
    overall_png: str,
    comparison_png: str,
    totals: dict,
    out_dir: Path,
) -> None:
    """Write index.html for D-score / path-length distribution viz."""
    n_scenes = len(per_scene_pngs)
    pre_n = totals["pre_n"]
    post_n = totals["post_n"]
    counts = totals["tier_counts"]

    per_scene_rows = []
    for scene, png in per_scene_pngs.items():
        s = per_scene_stats[scene]
        post_total = sum(s["tier_counts"].values()) or 1
        info = " ".join(
            f"d{t}={s['tier_counts'].get(t, 0):,} ({100*s['tier_counts'].get(t, 0)//post_total}%)"
            for t in (1, 2, 3)
        )
        per_scene_rows.append(f"""
<div class="section">
  <h2>{scene}</h2>
  <div class="stats">
    Pre-filter: {s['pre_n']:,} candidates &rarr;
    Post-filter: {post_total:,} kept ({100 * post_total // max(s['pre_n'], 1)}%)<br>
    {info}
  </div>
  <img src="{png}">
</div>""")

    html = f"""<!DOCTYPE html><html><head><title>D Score / Path-Length Distribution</title>
<style>
body{{font-family:sans-serif;padding:20px;max-width:1200px;margin:0 auto;color:#333}}
h1{{color:#2c3e50}}h2{{color:#34495e;font-size:16px;margin-top:20px}}
img{{max-width:100%;border:1px solid #ddd;border-radius:6px;margin:8px 0}}
.section{{background:#fafafa;border-radius:8px;padding:16px;margin-bottom:16px;border:1px solid #eee}}
.stats{{font-size:13px;color:#555;line-height:1.6}}
.note{{background:#f0f4f8;border-left:3px solid #89CFF0;padding:8px 12px;margin:12px 0;font-size:13px;color:#444}}
</style></head><body>
<h1>D Score / Path-Length Distribution — {n_scenes} Scenes</h1>
<div class="note">
<b>Joint (D-score, path-length) tier filter</b> applied at preprocess time.
Pairs that match no tier are dropped from the manifest.
{_tier_legend_html()}
<b>Pre-filter</b>: total candidate pairs before tier assignment.
<b>Post-filter</b>: pairs kept after tier filter; runtime samples from these.
</div>
<div class="section">
  <h2>Overall Distribution (pre vs post, D and path-length)</h2>
  <div class="stats">
    Pre-filter: <b>{pre_n:,}</b> &rarr; Post-filter: <b>{post_n:,}</b>
    ({100 * post_n // max(pre_n, 1)}% retained) &nbsp;|&nbsp;
    d1: {counts[1]:,} ({100*counts[1]//max(post_n,1)}%) &nbsp;
    d2: {counts[2]:,} ({100*counts[2]//max(post_n,1)}%) &nbsp;
    d3: {counts[3]:,} ({100*counts[3]//max(post_n,1)}%)
  </div>
  <img src="{overall_png}">
</div>
<div class="section">
  <h2>Per-Scene Tier Distribution (post-filter)</h2>
  <img src="{comparison_png}">
</div>
{"".join(per_scene_rows)}
</body></html>"""
    (out_dir / "index.html").write_text(html)


def generate_vis_website(
    vis_stats: dict[str, dict],
    overall_png: str,
    out_dir: Path,
    overall_hist_png: str = "",
    per_scene_vis_png: dict[str, str] | None = None,
    all_omni: dict[str, list[float]] | None = None,
) -> None:
    """Write index.html for omni-vis distribution viz (unchanged from prior version)."""
    n_scenes = len(vis_stats)
    per_scene_vis_png = per_scene_vis_png or {}
    all_omni = all_omni or {}

    overall_hist_block = (
        f'<div class="section"><h2>Overall Histogram — use this to pick min_fov_score</h2>'
        f'<img src="{overall_hist_png}"></div>' if overall_hist_png else ""
    )
    rows = []
    for scene, stats in vis_stats.items():
        vals = all_omni.get(scene, [])
        pcts = ""
        if vals:
            arr = np.array(vals)
            pcts = " ".join(f"p{q}={np.percentile(arr, q):.2f}" for q in (5, 10, 15, 20, 25))
        vpng = per_scene_vis_png.get(scene, "")
        hist_img = f'<img src="{vpng}">' if vpng else ""
        rows.append(f"""
<div class="section">
  <h2>{scene}</h2>
  <div class="stats">
    Omni-vis: min={stats.get('min',0):.2f} p25={stats.get('p25',0):.2f}
    p50={stats.get('p50',0):.2f} p75={stats.get('p75',0):.2f} max={stats.get('max',0):.2f}<br>
    Low-tail: {pcts}
  </div>
  {hist_img}
</div>""")

    html = f"""<!DOCTYPE html><html><head><title>Vis Score Distribution</title>
<style>body{{font-family:sans-serif;padding:20px;max-width:1200px;margin:0 auto;color:#333}}
h1{{color:#2c3e50}}h2{{color:#34495e;font-size:16px;margin-top:20px}}
img{{max-width:100%;border:1px solid #ddd;border-radius:6px;margin:8px 0}}
.section{{background:#fafafa;border-radius:8px;padding:16px;margin-bottom:16px;border:1px solid #eee}}
.stats{{font-size:13px;color:#555;line-height:1.6}}
.note{{background:#f3eef8;border-left:3px solid #C3A6D8;padding:8px 12px;margin:12px 0;font-size:13px}}
</style></head><body>
<h1>Omnidirectional Vis Score Distribution</h1>
<div class="note">
<b>Omni Vis</b> = sum of FOV scores across 4 yaw directions (360° visibility)<br>
Positions with low omni-vis are filtered out as valid goals/inits.
{n_scenes} scenes loaded. Dashed lines mark p5/p10/p15/p20/p25 — pick a min_fov_score that drops the bottom tail.
</div>
{overall_hist_block}
<div class="section">
  <h2>Per-Scene Summary (percentile bars)</h2>
  <img src="{overall_png}">
</div>
{"".join(rows)}
</body></html>"""
    (out_dir / "index.html").write_text(html)


# -- Main ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path,
                        default=Path("/home/user/jingwen/Data/test_subset"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("/home/user/jingwen/Data"))
    args = parser.parse_args()

    scenes = find_scenes(args.data_dir)
    print(f"Found {len(scenes)} scenes with difficulty_scores.json")

    d_out = args.out_dir / "d_score_distribution"
    v_out = args.out_dir / "vis_distribution"
    d_out.mkdir(parents=True, exist_ok=True)
    v_out.mkdir(parents=True, exist_ok=True)

    per_scene_pngs: dict[str, str] = {}
    per_scene_stats: dict[str, dict] = {}
    per_scene_vis_png: dict[str, str] = {}
    vis_stats: dict[str, dict] = {}
    all_omni: dict[str, list[float]] = {}
    pre_d_total = np.zeros(60, dtype=np.int64)   # 30/0.5 bins
    pre_len_total = np.zeros(30, dtype=np.int64)  # 1-30 bins
    all_post_d: list[float] = []
    all_post_len: list[int] = []
    all_post_tiers: list[int] = []

    for scene_name, json_path in scenes:
        print(f"  {scene_name}...")
        data = json.loads(json_path.read_text())
        pairs = data.get("pairs", [])
        post_d = [p["d"] for p in pairs]
        post_len = [p["len"] for p in pairs]
        post_tiers = [p["tier"] for p in pairs]

        pre = data.get("stats", {}).get("pre_filter", {})
        pre_d_edges = pre.get("d_bin_edges", list(np.arange(0.0, 30.5, 0.5)))
        pre_d_counts = pre.get("d_bin_counts", [0] * 60)
        pre_len_edges = pre.get("len_bin_edges", list(range(31)))
        pre_len_counts = pre.get("len_bin_counts", [0] * 30)
        pre_n = pre.get("n_total", 0)

        # Per-scene plot (4-panel)
        png_name = f"{scene_name}_d.png"
        plot_scene_distribution(
            scene_name,
            pre_d_edges, pre_d_counts, pre_len_edges, pre_len_counts,
            post_d, post_len, post_tiers,
            d_out / png_name,
        )
        per_scene_pngs[scene_name] = png_name
        per_scene_stats[scene_name] = {
            "pre_n": pre_n,
            "tier_counts": {t: post_tiers.count(t) for t in (1, 2, 3)},
        }

        # Aggregate for overall
        if pre_d_counts:
            pre_d_total += np.asarray(pre_d_counts, dtype=np.int64)
        if pre_len_counts:
            pre_len_total += np.asarray(pre_len_counts, dtype=np.int64)
        all_post_d.extend(post_d)
        all_post_len.extend(post_len)
        all_post_tiers.extend(post_tiers)

        # Vis subwebsite (unchanged)
        vis_stats[scene_name] = data.get("stats", {}).get("omni_vis", {})
        omni_vals = load_omni_vis_values(json_path.parent)
        all_omni[scene_name] = omni_vals
        vpng = f"{scene_name}_vis.png"
        plot_omni_vis_hist(omni_vals, scene_name, v_out / vpng)
        per_scene_vis_png[scene_name] = vpng
        print(f"    pre={pre_n:,} -> post={len(pairs):,}  | saved {png_name}, {vpng}")

    # Overall plots
    print("Generating overall plots...")
    plot_overall_distribution(
        pre_d_total, pre_len_total,
        all_post_d, all_post_len, all_post_tiers,
        len(scenes), d_out / "overall_d.png",
    )
    plot_per_scene_comparison(
        {scene: per_scene_stats[scene]["tier_counts"] for scene in per_scene_pngs},
        d_out / "per_scene_comparison.png",
    )
    plot_omni_vis_bars(vis_stats, v_out / "overall_vis.png")
    plot_overall_omni_vis_hist(all_omni, v_out / "overall_vis_hist.png")

    # HTML
    generate_d_score_website(
        per_scene_pngs, per_scene_stats,
        "overall_d.png", "per_scene_comparison.png",
        totals={
            "pre_n": int(pre_d_total.sum()),
            "post_n": len(all_post_d),
            "tier_counts": {t: all_post_tiers.count(t) for t in (1, 2, 3)},
        },
        out_dir=d_out,
    )
    generate_vis_website(
        vis_stats, "overall_vis.png", v_out,
        overall_hist_png="overall_vis_hist.png",
        per_scene_vis_png=per_scene_vis_png,
        all_omni=all_omni,
    )

    print("\nDone.")
    print(f"  D score:  http://localhost:8889/jingwen/Data/d_score_distribution/index.html")
    print(f"  Vis dist: http://localhost:8889/jingwen/Data/vis_distribution/index.html")


if __name__ == "__main__":
    main()
