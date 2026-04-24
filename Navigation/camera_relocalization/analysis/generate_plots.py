"""Generate D score and Vis distribution websites from difficulty_scores.json files.

Scans all scenes in a test_subset directory and produces:
  - <out_dir>/d_score_distribution/index.html  — D score histograms
  - <out_dir>/vis_distribution/index.html       — Omni-vis histograms

Usage:
    python generate_plots.py \
        --data-dir /home/user/jingwen/Data/test_subset \
        --out-dir  /home/user/jingwen/Data
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Difficulty ranges (must match camera_relocalization constants.py DIFFICULTY_D_RANGES)
_D_RANGES = {1: (0.0, 2.0), 2: (2.0, 5.0), 3: (5.0, 30.0)}
_D_COLORS = {1: "#2ecc71", 2: "#e67e22", 3: "#e74c3c"}
_D_LABELS = {1: "D1 Easy [0,2)", 2: "D2 Medium [2,5)", 3: "D3 Hard [5,30)"}


def find_scenes(data_dir: Path) -> list[tuple[str, Path]]:
    """Return list of (scene_name, json_path) for all scenes with difficulty_scores.json."""
    results = []
    for p in sorted(data_dir.rglob("difficulty_scores.json")):
        scene_name = p.parent.name
        results.append((scene_name, p))
    return results


def load_d_scores(json_path: Path) -> list[float]:
    """Load all D score values from a difficulty_scores.json file."""
    data = json.loads(json_path.read_text())
    return [pair["d"] for pair in data.get("pairs", [])]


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


def plot_omni_vis_hist(values: list[float], scene_name: str, out_path: Path,
                       x_max: float | None = None) -> None:
    """Histogram of per-position omni_vis with percentile markers."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    if values:
        vals = np.array(values)
        hi = x_max if x_max is not None else float(np.percentile(vals, 99))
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
    """Overall histogram across all scenes with percentile markers."""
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


def load_omni_vis(json_path: Path) -> list[float]:
    """Load omni_vis stats from difficulty_scores.json (per-position, from stats)."""
    data = json.loads(json_path.read_text())
    # omni_vis stored as percentile stats in stats field
    stats = data.get("stats", {})
    omni = stats.get("omni_vis", {})
    # Reconstruct approximate distribution from percentiles for plotting
    # If pairs exist, compute from them directly via fov_scores
    # Since we don't store per-position omni_vis in pairs, use stats percentiles
    return omni  # Return the stats dict


def plot_d_histogram(d_scores: list[float], scene_name: str, out_path: Path) -> None:
    """Plot D score histogram with difficulty band shading."""
    fig, ax = plt.subplots(figsize=(7, 3.5))

    # Shade difficulty bands
    for diff, (lo, hi) in _D_RANGES.items():
        ax.axvspan(lo, min(hi, 32), alpha=0.08, color=_D_COLORS[diff], label=_D_LABELS[diff])

    if d_scores:
        ax.hist(d_scores, bins=60, range=(0, 32), color="#2980b9", alpha=0.8, edgecolor="none")
        total = len(d_scores)
        counts = {k: sum(1 for d in d_scores if lo <= d < hi) for k, (lo, hi) in _D_RANGES.items()}
        info = "  ".join(f"D{k}: {v} ({100*v/total:.0f}%)" for k, v in counts.items())
        ax.set_title(f"{scene_name} — {total:,} pairs\n{info}", fontsize=10)
    else:
        ax.set_title(f"{scene_name} — no pairs", fontsize=10)

    ax.set_xlabel("D score")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 32)
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_overall_d(all_scores: dict[str, list[float]], out_path: Path) -> None:
    """Combined D score histogram for all scenes stacked."""
    all_d = [d for scores in all_scores.values() for d in scores]
    n_scenes = len(all_scores)
    fig, ax = plt.subplots(figsize=(8, 4))

    for diff, (lo, hi) in _D_RANGES.items():
        ax.axvspan(lo, min(hi, 32), alpha=0.08, color=_D_COLORS[diff], label=_D_LABELS[diff])

    if all_d:
        ax.hist(all_d, bins=60, range=(0, 32), color="#2980b9", alpha=0.85, edgecolor="none")
        total = len(all_d)
        counts = {k: sum(1 for d in all_d if lo <= d < hi) for k, (lo, hi) in _D_RANGES.items()}
        info = "  ".join(f"D{k}: {v:,} ({100*v/total:.0f}%)" for k, v in counts.items())
        ax.set_title(f"All {n_scenes} scenes — {total:,} total pairs\n{info}", fontsize=10)

    ax.set_xlabel("D score")
    ax.set_ylabel("Count")
    ax.set_xlim(0, 32)
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_per_scene_comparison(all_scores: dict[str, list[float]], out_path: Path) -> None:
    """Stacked bar chart: % D1/D2/D3 per scene."""
    scenes = list(all_scores.keys())
    d1_pct, d2_pct, d3_pct = [], [], []
    for scene, scores in all_scores.items():
        total = len(scores) or 1
        d1_pct.append(100 * sum(1 for d in scores if _D_RANGES[1][0] <= d < _D_RANGES[1][1]) / total)
        d2_pct.append(100 * sum(1 for d in scores if _D_RANGES[2][0] <= d < _D_RANGES[2][1]) / total)
        d3_pct.append(100 * sum(1 for d in scores if _D_RANGES[3][0] <= d < _D_RANGES[3][1]) / total)

    x = np.arange(len(scenes))
    fig, ax = plt.subplots(figsize=(max(8, len(scenes) * 0.8), 4))
    ax.bar(x, d1_pct, label="D1 Easy", color=_D_COLORS[1], alpha=0.85)
    ax.bar(x, d2_pct, bottom=d1_pct, label="D2 Medium", color=_D_COLORS[2], alpha=0.85)
    ax.bar(x, d3_pct, bottom=[a + b for a, b in zip(d1_pct, d2_pct)], label="D3 Hard",
           color=_D_COLORS[3], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(scenes, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("% of pairs")
    ax.set_ylim(0, 100)
    ax.set_title("Difficulty distribution per scene")
    ax.legend(fontsize=9)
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


def generate_d_score_website(
    all_scores: dict[str, list[float]],
    per_scene_png: dict[str, str],
    overall_png: str,
    comparison_png: str,
    out_dir: Path,
) -> None:
    total_pairs = sum(len(v) for v in all_scores.values())
    all_d = [d for v in all_scores.values() for d in v]
    d1 = sum(1 for d in all_d if _D_RANGES[1][0] <= d < _D_RANGES[1][1])
    d2 = sum(1 for d in all_d if _D_RANGES[2][0] <= d < _D_RANGES[2][1])
    d3 = sum(1 for d in all_d if _D_RANGES[3][0] <= d < _D_RANGES[3][1])
    n_scenes = len(all_scores)

    per_scene_rows = ""
    for scene, png in per_scene_png.items():
        scores = all_scores[scene]
        total = len(scores) or 1
        c1 = sum(1 for d in scores if _D_RANGES[1][0] <= d < _D_RANGES[1][1])
        c2 = sum(1 for d in scores if _D_RANGES[2][0] <= d < _D_RANGES[2][1])
        c3 = sum(1 for d in scores if _D_RANGES[3][0] <= d < _D_RANGES[3][1])
        per_scene_rows += f"""
<div class="section">
  <h2>{scene}</h2>
  <div class="stats">
    Pairs: {len(scores):,} &nbsp;|&nbsp;
    D1: {c1:,} ({100*c1//total}%) &nbsp;|&nbsp;
    D2: {c2:,} ({100*c2//total}%) &nbsp;|&nbsp;
    D3: {c3:,} ({100*c3//total}%)
  </div>
  <img src="{png}">
</div>"""

    html = f"""<!DOCTYPE html><html><head><title>D Score Distribution</title>
<style>body{{font-family:sans-serif;padding:20px;max-width:1100px;margin:0 auto;color:#333}}
h1{{color:#2c3e50}}h2{{color:#34495e;font-size:16px;margin-top:20px}}
img{{max-width:100%;border:1px solid #ddd;border-radius:6px;margin:8px 0}}
.section{{background:#fafafa;border-radius:8px;padding:16px;margin-bottom:16px;border:1px solid #eee}}
.stats{{font-size:13px;color:#555;line-height:1.6}}
.note{{background:#f0f4f8;border-left:3px solid #89CFF0;padding:8px 12px;margin:12px 0;font-size:13px;color:#444}}
</style></head><body>
<h1>D Score Distribution — {n_scenes} Scenes</h1>
<div class="note">
<b>Difficulty Ranges:</b> D1 [{_D_RANGES[1][0]:.0f}, {_D_RANGES[1][1]:.0f}) Easy | D2 [{_D_RANGES[2][0]:.0f}, {_D_RANGES[2][1]:.0f}) Medium | D3 [{_D_RANGES[3][0]:.0f}, {_D_RANGES[3][1]:.0f}) Hard<br>
<b>Goal/Init yaw:</b> best-FOV direction per position (omni-vis filter applied)<br>
Total pairs: <b>{total_pairs:,}</b> &nbsp;|&nbsp; D1: {d1:,} ({100*d1//(total_pairs or 1)}%) &nbsp;|&nbsp; D2: {d2:,} ({100*d2//(total_pairs or 1)}%) &nbsp;|&nbsp; D3: {d3:,} ({100*d3//(total_pairs or 1)}%)
</div>
<div class="section">
  <h2>Overall Distribution</h2>
  <img src="{overall_png}">
</div>
<div class="section">
  <h2>Per-Scene Comparison</h2>
  <img src="{comparison_png}">
</div>
{per_scene_rows}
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
    n_scenes = len(vis_stats)
    per_scene_vis_png = per_scene_vis_png or {}
    all_omni = all_omni or {}

    overall_hist_block = ""
    if overall_hist_png:
        overall_hist_block = f"""
<div class="section">
  <h2>Overall Histogram — use this to pick min_fov_score</h2>
  <img src="{overall_hist_png}">
</div>"""

    rows = ""
    for scene, stats in vis_stats.items():
        vals = all_omni.get(scene, [])
        pcts = ""
        if vals:
            arr = np.array(vals)
            pcts = (f"p5={np.percentile(arr,5):.2f} "
                    f"p10={np.percentile(arr,10):.2f} "
                    f"p15={np.percentile(arr,15):.2f} "
                    f"p20={np.percentile(arr,20):.2f} "
                    f"p25={np.percentile(arr,25):.2f}")
        vpng = per_scene_vis_png.get(scene, "")
        hist_img = f'<img src="{vpng}">' if vpng else ""
        rows += f"""
<div class="section">
  <h2>{scene}</h2>
  <div class="stats">
    Omni-vis: min={stats.get('min',0):.2f} p25={stats.get('p25',0):.2f}
    p50={stats.get('p50',0):.2f} p75={stats.get('p75',0):.2f} max={stats.get('max',0):.2f}<br>
    Low-tail: {pcts}
  </div>
  {hist_img}
</div>"""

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
{n_scenes} scenes loaded. Dashed lines on histograms mark p5/p10/p15/p20/p25 — pick a min_fov_score that drops the bottom tail.
</div>
{overall_hist_block}
<div class="section">
  <h2>Per-Scene Summary (percentile bars)</h2>
  <img src="{overall_png}">
</div>
{rows}
</body></html>"""
    (out_dir / "index.html").write_text(html)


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

    all_scores: dict[str, list[float]] = {}
    vis_stats: dict[str, dict] = {}
    per_scene_png: dict[str, str] = {}
    all_omni: dict[str, list[float]] = {}
    per_scene_vis_png: dict[str, str] = {}

    for scene_name, json_path in scenes:
        print(f"  Loading {scene_name}...")
        data = json.loads(json_path.read_text())
        d_scores = [p["d"] for p in data.get("pairs", [])]
        all_scores[scene_name] = d_scores
        vis_stats[scene_name] = data.get("stats", {}).get("omni_vis", {})

        # Per-scene D score plot
        png_name = f"{scene_name}_d.png"
        plot_d_histogram(d_scores, scene_name, d_out / png_name)
        per_scene_png[scene_name] = png_name

        # Per-scene omni_vis histogram from visibility.json
        omni_vals = load_omni_vis_values(json_path.parent)
        all_omni[scene_name] = omni_vals
        vpng = f"{scene_name}_vis.png"
        plot_omni_vis_hist(omni_vals, scene_name, v_out / vpng)
        per_scene_vis_png[scene_name] = vpng
        print(f"    {len(d_scores):,} pairs, {len(omni_vals)} positions, saved {png_name}, {vpng}")

    # Overall plots
    print("Generating overall plots...")
    plot_overall_d(all_scores, d_out / "overall_d.png")
    plot_per_scene_comparison(all_scores, d_out / "per_scene_comparison.png")
    plot_omni_vis_bars(vis_stats, v_out / "overall_vis.png")
    plot_overall_omni_vis_hist(all_omni, v_out / "overall_vis_hist.png")

    # HTML
    generate_d_score_website(all_scores, per_scene_png,
                              "overall_d.png", "per_scene_comparison.png", d_out)
    generate_vis_website(vis_stats, "overall_vis.png", v_out,
                         overall_hist_png="overall_vis_hist.png",
                         per_scene_vis_png=per_scene_vis_png,
                         all_omni=all_omni)

    print(f"\nDone.")
    print(f"  D score:  http://localhost:8889/jingwen/Data/d_score_distribution/index.html")
    print(f"  Vis dist: http://localhost:8889/jingwen/Data/vis_distribution/index.html")


if __name__ == "__main__":
    main()
