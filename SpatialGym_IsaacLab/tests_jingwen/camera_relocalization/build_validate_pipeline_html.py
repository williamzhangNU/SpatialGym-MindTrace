"""Build the validate_pipeline HTML for Phase B-end USER GATE 0.

Layout:

- **Top**: overall test_subset distributions across all manifest entries —
  4 matplotlib histograms (omni-FOV per position, BFS path length, CR
  D-score, raw S/G FOV-IoU). Each shows the pre-filter pool (gray) and
  the post-filter survivors (colored) on the same axes, with the relevant
  thresholds drawn as dashed lines.
- **Per-scene** (one section per manifest entry):
  - Manifest entry (JSON) + relative-path badge.
  - ``walkable_grid.png``.
  - Phase-1 / phase-2 output stats.
  - Sample 1 pair per tier with ``init`` + ``goal`` first-person renders.

Usage::

    python build_validate_pipeline_html.py \\
        --data-dir /tmp/phaseBend/data \\
        --out-dir /home/user/jingwen/SpatialGym/logs/validate_pipeline
"""

from __future__ import annotations

import argparse
import json
import shutil
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


# CR-specific tier thresholds — kept in sync with constants.py::DIFFICULTY_CONSTRAINTS.
_D_TIER_EDGES = [0.0, 1.5, 2.5, 5.0]   # d1 / d2 / d3
_L_TIER_EDGES = [(1, 6), (7, 11), (12, 20)]
_OMNI_THRESHOLD = 150.0


def _entry_html(entry: dict) -> str:
    js = json.dumps(entry, indent=2)
    has_abs = any(
        str(v).startswith("/") for k, v in entry.items() if isinstance(v, str)
    )
    badge = ('<span style="color:#c00;font-weight:bold">⚠ absolute path</span>'
             if has_abs else
             '<span style="color:#080;font-weight:bold">✓ all paths relative</span>')
    return f"<pre>{escape(js)}</pre>{badge}"


def _omni_values(scene_dir: Path) -> tuple[list[float], list[float]]:
    """Return (all_positions, positions_above_threshold) omni-FOV scores."""
    vis = json.load(open(scene_dir / "visibility.json"))
    by_pos: dict[tuple[int, int], float] = {}
    for st, w in zip(vis["states"], vis["W_sums"]):
        ix, iy, _yaw = st
        by_pos[(ix, iy)] = by_pos.get((ix, iy), 0.0) + float(w)
    all_vals = list(by_pos.values())
    post = [v for v in all_vals if v >= _OMNI_THRESHOLD]
    return all_vals, post


# Diverging palette for difficulty: d1 easy (green) → d2 medium (amber) → d3 hard (coral).
_TIER_COLORS = {1: "#7cba7c", 2: "#e8c344", 3: "#e08f70"}
_PCT_COLORS = ["#d62728", "#ff7f0e", "#e8c530", "#2ca02c", "#17becf"]
_BAR_COLOR = "#a99cc7"


def _save_dist(
    name: str,
    values: list[float],
    *,
    n_scenes: int,
    bins: int = 60,
    x_label: str,
    y_label: str = "Count",
    percentiles: list[int] | None = None,
    threshold_lines: list[tuple[float, str, str]] | None = None,
    tier_split: list[int] | None = None,
    out_dir: Path,
) -> None:
    """Single styled histogram.

    Args:
        name: output filename stem (``dist_<name>.png``).
        values: data points.
        n_scenes: scene count for the title.
        bins: histogram bin count.
        x_label / y_label: axis labels.
        percentiles: percentile points to mark (e.g. ``[5, 10, 15]``).
        threshold_lines: fixed vertical lines ``(value, label, color)``.
        tier_split: per-value tier (``1`` / ``2`` / ``3``); when supplied,
            bars are stacked by tier with the :data:`_TIER_COLORS` palette
            instead of the default lavender.
        out_dir: output directory.
    """
    if not values:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    arr = np.asarray(values, dtype=float)
    bin_edges = np.histogram_bin_edges(arr, bins=bins)

    if tier_split:
        tiers = np.asarray(tier_split)
        groups = [arr[tiers == t].tolist() for t in (1, 2, 3)]
        colors = [_TIER_COLORS[t] for t in (1, 2, 3)]
        labels = [f"d{t} (n={len(groups[i]):,})" for i, t in enumerate((1, 2, 3))]
        ax.hist(groups, bins=bin_edges, color=colors, alpha=0.9,
                edgecolor="white", linewidth=0.4, stacked=True, label=labels)
    else:
        ax.hist(arr, bins=bin_edges, color=_BAR_COLOR, alpha=0.85,
                edgecolor="white", linewidth=0.4)

    mn, p50, mx = float(arr.min()), float(np.median(arr)), float(arr.max())
    if percentiles:
        for pct, color in zip(percentiles, _PCT_COLORS):
            v = float(np.percentile(arr, pct))
            ax.axvline(v, color=color, linestyle="--", linewidth=1.0,
                       label=f"p{pct}={v:.2f}")
    if threshold_lines:
        for thr, lbl, color in threshold_lines:
            ax.axvline(thr, color=color, linestyle="--", linewidth=1.2,
                       label=f"{lbl}={thr:.2f}")

    ax.set_title(
        f"All {n_scenes} scenes — {len(values):,} {y_label.lower()}  "
        f"min={mn:.2f} p50={p50:.2f} max={mx:.2f}",
        fontsize=11,
    )
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if percentiles or threshold_lines or tier_split:
        ax.legend(fontsize=9, loc="upper right", frameon=True,
                  facecolor="white", framealpha=0.9, edgecolor="#ddd")
    fig.tight_layout()
    fig.savefig(out_dir / f"dist_{name}.png", dpi=95)
    plt.close(fig)


def _scene_section(
    scene_dir: Path, entry: dict, out_dir: Path,
) -> dict:
    """Render one per-scene section + return per-scene values for aggregation."""
    pc = json.load(open(scene_dir / "pair_candidates.json"))
    pairs = json.load(open(scene_dir / "camera_relocalization" / "pairs.json"))
    pre_filter = pairs["stats"]["pre_filter"]

    fov_iou_post = [p["fov_iou"] for p in pairs["pairs"]]
    L_opt_post = [p["L_opt"] for p in pairs["pairs"]]
    d_score_post = [p["d_score"] for p in pairs["pairs"]]
    tier_post = [p["tier"] for p in pairs["pairs"]]
    _, omni_post = _omni_values(scene_dir)

    tier_counts = {f"d{t}": sum(1 for p in pairs["pairs"] if p["tier"] == t) for t in (1, 2, 3)}

    png_src = scene_dir / "walkable_grid.png"
    png_rel = ""
    if png_src.exists():
        png_dst = out_dir / "assets" / f"{entry['id']}_walkable.png"
        png_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_src, png_dst)
        png_rel = f"assets/{entry['id']}_walkable.png"

    samples: dict[int, dict] = {}
    for p in pairs["pairs"]:
        samples.setdefault(p["tier"], p)
        if len(samples) == 3:
            break

    sample_rows: list[str] = []
    for tier in (1, 2, 3):
        s = samples.get(tier)
        if not s:
            sample_rows.append(f"<tr><td>d{tier}</td><td colspan=3><i>no pair in this tier</i></td></tr>")
            continue
        init_img = f"assets/{entry['id']}_d{tier}_init.png"
        goal_img = f"assets/{entry['id']}_d{tier}_goal.png"
        init_html = (f'<img src="{init_img}" style="max-height:180px">'
                     if (out_dir / init_img).exists() else '<i>missing</i>')
        goal_html = (f'<img src="{goal_img}" style="max-height:180px">'
                     if (out_dir / goal_img).exists() else '<i>missing</i>')
        sample_rows.append(
            f"<tr><td><b>d{tier}</b></td>"
            f"<td><code>init={s['init']}<br>goal={s['goal']}<br>"
            f"L_opt={s['L_opt']} d_score={s['d_score']} fov_iou={s['fov_iou']}</code></td>"
            f"<td>{init_html}</td><td>{goal_html}</td></tr>"
        )

    body = f"""
<section>
  <h2>{escape(entry['id'])} <small>({escape(entry['dataset_type'])})</small></h2>
  <div class="row">
    <div class="col">
      <h3>Manifest entry</h3>
      {_entry_html(entry)}
    </div>
    <div class="col">
      <h3>walkable_grid.png</h3>
      {'<img src="' + png_rel + '" style="max-width:100%">' if png_rel else '<i>missing</i>'}
    </div>
  </div>
  <div class="row">
    <div class="col">
      <h3>pair_candidates.json (shared phase-1)</h3>
      <ul>
        <li>n_states: {pc['stats']['n_states']}</li>
        <li>n_pairs (BFS-reachable, L_opt ≤ 20): {pc['stats']['n_pairs']:,}</li>
      </ul>
    </div>
    <div class="col">
      <h3>camera_relocalization/pairs.json (CR phase-2)</h3>
      <ul>
        <li>n_pairs (after omni ≥ {_OMNI_THRESHOLD:.0f} + best-yaw + tier):
            {pairs['stats']['n_pairs']:,}
            (d1={tier_counts['d1']:,}, d2={tier_counts['d2']:,}, d3={tier_counts['d3']:,})</li>
      </ul>
    </div>
  </div>
  <h3>Sample pairs (1 per tier) — init / goal first-person renders</h3>
  <table>
    <thead><tr><th>Tier</th><th>Pair</th><th>init view</th><th>goal view</th></tr></thead>
    <tbody>{''.join(sample_rows)}</tbody>
  </table>
</section>
"""
    return dict(
        body=body,
        omni_post=omni_post,
        fov_iou_post=fov_iou_post,
        L_opt_post=L_opt_post,
        d_score_post=d_score_post,
        tier_post=tier_post,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "assets").mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    for ds in ("interioragent", "internscenes-gen", "scenesmith"):
        m = args.data_dir / f"manifest_{ds}.json"
        if m.exists():
            entries.extend(json.load(open(m))["scenes"])

    agg: dict[str, list] = {
        "omni_post": [], "fov_iou_post": [], "L_opt_post": [],
        "d_score_post": [], "tier_post": [],
    }
    sections: list[str] = []
    for e in entries:
        scene_dir = args.data_dir / Path(e["pairs"]).parent.parent
        if not scene_dir.is_dir():
            continue
        s = _scene_section(scene_dir, e, args.out_dir)
        sections.append(s["body"])
        for k in agg:
            agg[k].extend(s[k])

    # 4 styled single-distribution plots, post-filter only. Plots tied to a
    # tier threshold show stacked d1/d2/d3 bars; the others use lavender.
    plot_dir = args.out_dir / "assets"
    n_scenes = len(sections)
    _save_dist(
        "omni", agg["omni_post"], n_scenes=n_scenes,
        x_label="omni_vis (sum of 4 yaw W_sums) — post-filter",
        y_label="Positions",
        percentiles=[10, 25, 50, 75, 90],
        out_dir=plot_dir,
    )
    _save_dist(
        "L_opt", [float(x) for x in agg["L_opt_post"]],
        n_scenes=n_scenes, bins=20,
        x_label="L_opt (state steps) — post-filter",
        y_label="Pairs",
        threshold_lines=[
            (_L_TIER_EDGES[0][1] + 0.5, "d1/d2", "#444"),
            (_L_TIER_EDGES[1][1] + 0.5, "d2/d3", "#444"),
        ],
        tier_split=agg["tier_post"],
        out_dir=plot_dir,
    )
    _save_dist(
        "d_score", agg["d_score_post"], n_scenes=n_scenes,
        x_label="CR D-score = L × (1 − wcov) × (1 − wrel) — post-filter",
        y_label="Pairs",
        threshold_lines=[
            (_D_TIER_EDGES[1], "d1/d2", "#444"),
            (_D_TIER_EDGES[2], "d2/d3", "#444"),
        ],
        tier_split=agg["tier_post"],
        out_dir=plot_dir,
    )
    _save_dist(
        "fov_iou", agg["fov_iou_post"], n_scenes=n_scenes,
        x_label="state-state FOV-IoU (init view ∩ goal view) — post-filter",
        y_label="Pairs",
        percentiles=[10, 25, 50, 75, 90],
        out_dir=plot_dir,
    )

    # Aggregate counts for the header (matches NPD validate HTML style).
    n_pairs_total = len(agg["tier_post"])
    counts = {t: sum(1 for x in agg["tier_post"] if x == t) for t in (1, 2, 3)}
    pct = {t: 100 * counts[t] / n_pairs_total if n_pairs_total else 0 for t in (1, 2, 3)}
    datasets = sorted({e["dataset_type"] for e in entries})

    html = f"""<!doctype html>
<html><head><meta charset=utf-8><title>validate_pipeline</title>
<style>
body {{ font-family: -apple-system, sans-serif; max-width: 1500px; margin: 1em auto;
       padding: 0 1em; color: #222 }}
section {{ border-top: 2px solid #ccc; padding: 1em 0; margin: 1em 0 }}
.row {{ display: flex; gap: 2em; align-items: flex-start; flex-wrap: wrap }}
.col {{ flex: 1; min-width: 380px }}
pre {{ background: #f6f8fa; padding: 0.5em; overflow-x: auto;
      font-size: 12px; border-radius: 4px;
      font-family: ui-monospace, monospace }}
img {{ border: 1px solid #ccc; border-radius: 4px }}
.overview-grid {{ display: grid; grid-template-columns: 1fr 1fr;
                 gap: 1em; margin-top: 0.6em }}
.overview-grid img {{ width: 100%; height: auto; border: none }}
h1 {{ margin-bottom: 0.3em }}
h2 {{ margin-bottom: 0.3em }}
h4 {{ margin-bottom: 0.3em }}
small {{ color: #666; font-weight: normal }}
ul {{ font-size: 13px }}
table {{ border-collapse: collapse; width: 100%; font-size: 12px }}
th, td {{ border: 1px solid #ddd; padding: 6px; text-align: left;
         vertical-align: top }}
th {{ background: #f6f8fa }}
code {{ font-size: 11px }}
.tagline {{ color: #555; font-size: 0.95em; line-height: 1.5 }}
</style></head><body>
<h1>CR validate_pipeline</h1>
<p class="tagline">USER GATE 0 verification — <b>{n_pairs_total:,} pairs</b>
across <b>{len(sections)} scenes</b> ({", ".join(datasets)}). Joint (D-score,
L_opt) tier filter (<code>DIFFICULTY_CONSTRAINTS</code>):
d1 <b>{counts[1]:,}</b> ({pct[1]:.1f}%) ·
d2 <b>{counts[2]:,}</b> ({pct[2]:.1f}%) ·
d3 <b>{counts[3]:,}</b> ({pct[3]:.1f}%).
Manifests: <code>manifest_{{interioragent,internscenes-gen,scenesmith}}.json</code>
under the data dir.</p>

<section>
  <h2>Overall test_subset distributions (post-filter)</h2>
  <p>4 plots — all on the <b>survivors</b> after the CR phase-2 filter chain
  (<code>omni ≥ {_OMNI_THRESHOLD:.0f}</code> → best-yaw → joint (D, L_opt)
  tier). Plots whose x-axis has tier boundaries
  (<code>DIFFICULTY_CONSTRAINTS</code>) show stacked d1/d2/d3 bars so the per-tier
  shape is visible at a glance; non-tier plots use the lavender single-color
  bar with percentile markers.</p>
  <div class="overview-grid">
    <img src="assets/dist_omni.png" alt="Omni-FOV per position">
    <img src="assets/dist_L_opt.png" alt="BFS path length L_opt">
    <img src="assets/dist_d_score.png" alt="CR D-score">
    <img src="assets/dist_fov_iou.png" alt="state-state FOV-IoU">
  </div>
</section>

{"".join(sections)}
</body></html>
"""
    out = args.out_dir / "index.html"
    out.write_text(html)
    print(f"Wrote {out} ({len(sections)} scenes, 4 distribution plots)")


if __name__ == "__main__":
    main()
