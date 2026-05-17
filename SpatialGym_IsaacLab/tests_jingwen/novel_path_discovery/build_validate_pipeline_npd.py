"""Build the validate_pipeline HTML for the NPD Phase D end-to-end check.

Layout:

- **Top**: aggregate distributions across all 13 scenes —
  * ``dist_d_score.png``  tier-stacked d_score histogram (threshold lines).
  * ``dist_L_demo_per_bucket.png``  three subplots (d1/d2/d3) — L_demo per tier
    with stats overlay (n, min, p25, median, p75, max, μ), dataset-stacked bars.
  * ``dist_fov_iou.png``  lavender + percentile dashed lines.
  * ``dist_grid_iou.png``  lavender + percentile dashed lines.
  * ``dist_L_opt.png``    lavender + percentile dashed lines.
- **Per-scene** section: ``config`` / ``stats`` from ``pairs.json`` + per-tier
  counts (with relative-path badge for the manifest entry).

Mirrors ``../camera_relocalization/build_validate_pipeline_html.py`` in style
(matplotlib PNG, post-filter focus, tier-stacked / lavender + percentile).

Usage::

    python build_validate_pipeline_npd.py \\
        --data-dir /tmp/phaseBend/data \\
        --manifest /tmp/phaseBend/data/manifest_npd.json \\
        --out-dir /home/user/jingwen/SpatialGym/logs/validate_pipeline_npd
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


# Tier palette aligned with CR's validate_pipeline (green/amber/coral).
_TIER_COLORS = {1: "#7cba7c", 2: "#e8c344", 3: "#e08f70"}
_TIER_LABEL_COLORS = {1: "#2f8a3a", 2: "#b08515", 3: "#c4663d"}
_PCT_COLORS = ["#d62728", "#ff7f0e", "#e8c530", "#2ca02c", "#17becf"]
_BAR_COLOR = "#a99cc7"           # lavender — Phase B-end convention
_DATASET_COLORS = {
    "interioragent": "#6a8caf",
    "internscenes-gen": "#a96a8c",
    "scenesmith": "#8caf6a",
}

# Tier thresholds — kept in sync with precompute_npd_demo.py::_TIER_T{1,2}.
_TIER_T1: float = 13.0
_TIER_T2: float = 15.5


def _entry_html(entry: dict) -> str:
    js = json.dumps(entry, indent=2)
    has_abs = any(
        str(v).startswith("/") for k, v in entry.items() if isinstance(v, str)
    )
    badge = ('<span style="color:#c00;font-weight:bold">⚠ absolute path</span>'
             if has_abs else
             '<span style="color:#080;font-weight:bold">✓ all paths relative</span>')
    return f"<pre>{escape(js)}</pre>{badge}"


def _style_axes(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _save_lavender_dist(
    name: str, values: list[float], *,
    x_label: str, bins: int = 40, percentiles: list[int],
    n_scenes: int, out_dir: Path,
) -> None:
    """Lavender histogram + percentile dashed lines (Phase B-end style)."""
    if not values:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    arr = np.asarray(values, dtype=float)
    ax.hist(arr, bins=bins, color=_BAR_COLOR, alpha=0.85,
            edgecolor="white", linewidth=0.4)
    for pct, color in zip(percentiles, _PCT_COLORS):
        v = float(np.percentile(arr, pct))
        ax.axvline(v, color=color, linestyle="--", linewidth=1.0,
                   label=f"p{pct}={v:.2f}")
    mn, p50, mx = float(arr.min()), float(np.median(arr)), float(arr.max())
    ax.set_title(
        f"All {n_scenes} scenes — {len(values):,} pairs  "
        f"min={mn:.2f} p50={p50:.2f} max={mx:.2f}",
        fontsize=11,
    )
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    _style_axes(ax)
    ax.legend(fontsize=9, loc="upper right", frameon=True,
              facecolor="white", framealpha=0.9, edgecolor="#ddd")
    fig.tight_layout()
    fig.savefig(out_dir / f"dist_{name}.png", dpi=95)
    plt.close(fig)


def _save_d_score_dist(
    pairs_per_scene: dict[str, list[dict]], out_dir: Path,
) -> None:
    """d_score histogram, tier-stacked, with t1/t2 threshold dashed lines."""
    values: list[float] = []
    tiers: list[int] = []
    for ps in pairs_per_scene.values():
        for p in ps:
            values.append(float(p["d_score"]))
            tiers.append(int(p["tier"]))
    if not values:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    arr = np.asarray(values, dtype=float)
    t = np.asarray(tiers, dtype=int)
    bin_edges = np.histogram_bin_edges(arr, bins=50)
    groups = [arr[t == k].tolist() for k in (1, 2, 3)]
    colors = [_TIER_COLORS[k] for k in (1, 2, 3)]
    labels = [f"d{k} (n={len(groups[i]):,}, {100*len(groups[i])/len(arr):.1f}%)"
              for i, k in enumerate((1, 2, 3))]
    ax.hist(groups, bins=bin_edges, color=colors, alpha=0.9,
            edgecolor="white", linewidth=0.4, stacked=True, label=labels)
    ax.axvline(_TIER_T1, color="#333", linestyle="--", linewidth=1.2,
               label=f"t1={_TIER_T1}")
    ax.axvline(_TIER_T2, color="#333", linestyle=":", linewidth=1.2,
               label=f"t2={_TIER_T2}")
    mn, p50, mx = float(arr.min()), float(np.median(arr)), float(arr.max())
    ax.set_title(
        f"d_score — {len(values):,} pairs across {len(pairs_per_scene)} scenes  "
        f"min={mn:.2f} p50={p50:.2f} max={mx:.2f}",
        fontsize=11,
    )
    ax.set_xlabel("d_score = L_demo × (2 − fov_iou)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    _style_axes(ax)
    ax.legend(fontsize=9, loc="upper right", frameon=True,
              facecolor="white", framealpha=0.9, edgecolor="#ddd")
    fig.tight_layout()
    fig.savefig(out_dir / "dist_d_score.png", dpi=95)
    plt.close(fig)


def _save_L_demo_per_bucket(
    pairs_per_scene: dict[str, list[dict]],
    dataset_of: dict[str, str],
    out_dir: Path,
) -> None:
    """3 vertically-stacked subplots (d1/d2/d3) of L_demo, dataset-stacked bars.

    Matches the brainstorm ``diff_F1_lendist_per_bucket.png`` layout but in
    matplotlib for parity with the CR validate_pipeline.
    """
    # Bucket → list[(L_demo, dataset_type)]
    buckets: dict[int, list[tuple[int, str]]] = {1: [], 2: [], 3: []}
    for scene_id, ps in pairs_per_scene.items():
        ds = dataset_of[scene_id]
        for p in ps:
            buckets[int(p["tier"])].append((int(p["L_demo"]), ds))
    if not any(buckets.values()):
        return

    all_lens = [L for bucket in buckets.values() for L, _ in bucket]
    L_min, L_max = min(all_lens), max(all_lens)
    bin_edges = np.arange(L_min, L_max + 2) - 0.5    # integer bins centred on int values

    datasets = sorted(set(dataset_of.values()))      # deterministic legend order
    colors = [_DATASET_COLORS.get(ds, "#888") for ds in datasets]

    # Shared y-scale: max per-bin total count across buckets.
    max_count = 0
    for L_ds_list in buckets.values():
        if not L_ds_list:
            continue
        total = np.histogram([L for L, _ in L_ds_list], bins=bin_edges)[0].max()
        max_count = max(max_count, int(total))
    if max_count == 0:
        max_count = 1

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, sharey=True)
    fig.suptitle("L_demo distribution per bucket (F1)", x=0.06, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.06, 0.945,
             f"x = L_demo (state-BFS steps)  ·  shared y-scale  ·  "
             f"range [{L_min}, {L_max}]",
             color="#666", fontsize=9)

    for ax, tier in zip(axes, (1, 2, 3)):
        L_ds = buckets[tier]
        n = len(L_ds)
        ax.set_ylim(0, max_count * 1.08)

        # Per-dataset stacked bars over integer bins.
        groups = [[L for L, ds in L_ds if ds == d] for d in datasets]
        if any(groups):
            ax.hist(groups, bins=bin_edges, color=colors,
                    edgecolor="white", linewidth=0.4, stacked=True,
                    label=[f"{d} (n={len(g):,})" for d, g in zip(datasets, groups)])

        # Stats overlay.
        ldems = sorted(L for L, _ in L_ds)
        if n:
            stats = (f"n={n:,}  ·  min={ldems[0]}  ·  p25={ldems[n // 4]}  "
                     f"·  median={ldems[n // 2]}  ·  p75={ldems[3 * n // 4]}  "
                     f"·  max={ldems[-1]}  ·  μ={sum(ldems) / n:.1f}")
        else:
            stats = "n=0"
        ax.text(0.01, 0.86, stats, transform=ax.transAxes,
                fontsize=9, color="#444", family="monospace")

        # Tier label on the left margin.
        ax.text(-0.06, 0.5, f"d{tier}", transform=ax.transAxes,
                fontsize=14, fontweight="bold",
                color=_TIER_LABEL_COLORS[tier],
                va="center", ha="right")

        ax.set_ylabel("Count", fontsize=9)
        _style_axes(ax)
        if tier == 1:
            ax.legend(fontsize=8, loc="upper right", frameon=True,
                      facecolor="white", framealpha=0.9, edgecolor="#ddd")

    axes[-1].set_xlabel("L_demo (state-BFS steps)", fontsize=10)
    axes[-1].set_xlim(L_min - 0.5, L_max + 0.5)
    fig.tight_layout(rect=(0.04, 0.0, 1.0, 0.93))
    fig.savefig(out_dir / "dist_L_demo_per_bucket.png", dpi=95)
    plt.close(fig)


# -- Per-scene + main ----------------------------------------------------------

def _scene_section(scene_dir: Path, entry: dict, out_dir: Path) -> str:
    """Render one per-scene HTML block — CR-style detail.

    Layout: manifest JSON + relative-path badge | walkable_grid.png ;
    pair_candidates.json (phase-1) stats | novel_path_discovery/pairs.json
    (phase-2) stats ; sample pair table (1 per tier) with init / goal /
    waypoint first-person renders (rendered separately by
    ``render_validate_samples_npd.py``).
    """
    pc_path = scene_dir / "pair_candidates.json"
    pc = json.load(open(pc_path)) if pc_path.exists() else {"stats": {}}
    pairs_data = json.load(open(scene_dir / "novel_path_discovery" / "pairs.json"))
    stats = pairs_data.get("stats", {})

    # Copy walkable_grid.png into out_dir/assets/{scene_id}_walkable.png so
    # the HTML can reference it relatively.
    png_src = scene_dir / "walkable_grid.png"
    png_rel = ""
    if png_src.exists():
        png_dst = out_dir / "assets" / f"{entry['id']}_walkable.png"
        png_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_src, png_dst)
        png_rel = f"assets/{entry['id']}_walkable.png"

    # First pair per tier — drives the sample-render filenames produced by
    # render_validate_samples_npd.py (one-pair-per-tier convention shared with CR).
    samples: dict[int, dict] = {}
    for p in pairs_data.get("pairs", []):
        samples.setdefault(p["tier"], p)
        if len(samples) == 3:
            break

    sample_rows: list[str] = []
    for tier in (1, 2, 3):
        s = samples.get(tier)
        if s is None:
            sample_rows.append(
                f"<tr><td><b>d{tier}</b></td>"
                f"<td colspan=4><i>no pair in this tier</i></td></tr>"
            )
            continue
        cells = []
        for role in ("init", "goal", "waypoint"):
            img_rel = f"assets/{entry['id']}_d{tier}_{role}.png"
            if (out_dir / img_rel).exists():
                cells.append(f'<img src="{img_rel}" style="max-height:180px">')
            else:
                cells.append('<i>missing</i>')
        sample_rows.append(
            f"<tr><td><b>d{tier}</b></td>"
            f"<td><code>init={s['init']}<br>goal={s['goal']}<br>"
            f"waypoint={s['waypoint']}<br>"
            f"L_opt={s['L_opt']} L_demo={s['L_demo']}<br>"
            f"d_score={s['d_score']} fov_iou={s['fov_iou']} "
            f"grid_iou={s['grid_iou']}</code></td>"
            f"<td>{cells[0]}</td><td>{cells[1]}</td><td>{cells[2]}</td></tr>"
        )

    n_states_pc = pc.get("stats", {}).get("n_states", "?")
    n_pairs_pc = pc.get("stats", {}).get("n_pairs", 0)

    return f"""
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
        <li>n_states: {n_states_pc}</li>
        <li>n_pairs (BFS-reachable, L_opt ≤ 20): {n_pairs_pc:,}</li>
      </ul>
    </div>
    <div class="col">
      <h3>novel_path_discovery/pairs.json (NPD phase-2)</h3>
      <ul>
        <li>n_candidates (raw): {stats.get('n_candidates', 0):,}</li>
        <li>n_eligible (after state_iou ≤ {_STATE_IOU_CAP} + L_opt ∈ [6,12]):
            {stats.get('n_eligible', 0):,}</li>
        <li>n_accept (waypoint k=1 demo gen):
            {stats.get('n_accept', 0):,}
            (accept_rate {stats.get('accept_rate', 0):.1%})
            — d1={stats.get('count_d1', 0):,},
            d2={stats.get('count_d2', 0):,},
            d3={stats.get('count_d3', 0):,}</li>
      </ul>
    </div>
  </div>
  <h3>Sample pairs (1 per tier) — init / goal / waypoint first-person renders</h3>
  <table>
    <thead><tr><th>Tier</th><th>Pair</th><th>init view</th><th>goal view</th><th>waypoint view</th></tr></thead>
    <tbody>{''.join(sample_rows)}</tbody>
  </table>
</section>
"""


# Threshold used in scene-section blurb; mirrors precompute_npd_demo.py constant.
_STATE_IOU_CAP: float = 0.35


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="manifest_npd.json (mixed-dataset preferred)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    manifest_path = args.manifest.resolve()
    out_dir = args.out_dir.resolve()
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path) as f:
        manifest = json.load(f)
    entries = manifest.get("scenes", [])

    manifest_dir = manifest_path.parent
    pairs_per_scene: dict[str, list[dict]] = {}
    dataset_of: dict[str, str] = {}
    for entry in entries:
        scene_dir = (manifest_dir / entry["pairs"]).parent.parent.resolve()
        pj = scene_dir / "novel_path_discovery" / "pairs.json"
        if not pj.exists():
            continue
        with open(pj) as f:
            data = json.load(f)
        pairs_per_scene[entry["id"]] = data["pairs"]
        dataset_of[entry["id"]] = entry["dataset_type"]

    # Aggregate plots.
    all_pairs = [p for ps in pairs_per_scene.values() for p in ps]
    _save_d_score_dist(pairs_per_scene, assets_dir)
    _save_L_demo_per_bucket(pairs_per_scene, dataset_of, assets_dir)
    _save_lavender_dist(
        "fov_iou", [p["fov_iou"] for p in all_pairs],
        x_label="fov_iou (path-cumulative)", bins=40,
        percentiles=[10, 25, 50, 75, 90], n_scenes=len(pairs_per_scene),
        out_dir=assets_dir,
    )
    _save_lavender_dist(
        "grid_iou", [p["grid_iou"] for p in all_pairs],
        x_label="grid_iou (demo ∩ corridor cells)", bins=40,
        percentiles=[10, 25, 50, 75, 90], n_scenes=len(pairs_per_scene),
        out_dir=assets_dir,
    )
    _save_lavender_dist(
        "L_opt", [p["L_opt"] for p in all_pairs],
        x_label="L_opt (state-BFS steps)", bins=np.arange(5.5, 13.5),
        percentiles=[10, 25, 50, 75, 90], n_scenes=len(pairs_per_scene),
        out_dir=assets_dir,
    )

    # Aggregate stats line.
    n_total = len(all_pairs)
    counts = {t: sum(1 for p in all_pairs if p["tier"] == t) for t in (1, 2, 3)}
    pct = {t: 100 * counts[t] / n_total if n_total else 0 for t in (1, 2, 3)}
    n_scenes = len(pairs_per_scene)
    datasets = sorted(set(dataset_of.values()))

    # Per-scene sections (need out_dir to copy walkable_grid.png + resolve
    # sample-pair render paths under assets/).
    sections = "\n".join(
        _scene_section((manifest_dir / e["pairs"]).parent.parent.resolve(), e, out_dir)
        for e in entries
    )

    manifest_rel = (
        str(manifest_path.relative_to(data_dir.parent))
        if manifest_path.is_relative_to(data_dir.parent) else manifest_path.name
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>NPD validate_pipeline</title>
<style>
body {{ font-family: -apple-system, sans-serif; max-width: 1500px; margin: 1em auto;
       padding: 0 1em; color: #222; }}
section {{ border-top: 2px solid #ccc; padding: 1em 0; margin: 1em 0; }}
.row {{ display: flex; gap: 2em; align-items: flex-start; flex-wrap: wrap; }}
.col {{ flex: 1; min-width: 380px; }}
pre {{ background: #f6f8fa; padding: 0.5em; overflow-x: auto;
      font-size: 12px; border-radius: 4px;
      font-family: ui-monospace, monospace; }}
img {{ border: 1px solid #ccc; border-radius: 4px; }}
h1 {{ margin-bottom: 0.3em; }}
h2 {{ margin-bottom: 0.3em; }}
h3 {{ margin-bottom: 0.3em; }}
small {{ color: #666; font-weight: normal; }}
ul {{ font-size: 13px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
th, td {{ border: 1px solid #ddd; padding: 6px; text-align: left;
         vertical-align: top; }}
th {{ background: #f6f8fa; }}
code {{ font-size: 11px; }}
.overview-grid {{ display: grid; grid-template-columns: 1fr 1fr;
                  gap: 1em; margin-top: 0.6em; }}
.overview-grid img {{ width: 100%; height: auto; border: none; }}
.tagline {{ color: #555; font-size: 0.95em; line-height: 1.5; }}
</style></head>
<body>
<h1>NPD validate_pipeline</h1>
<p class="tagline">Phase D end-to-end check — <b>{n_total:,} pairs</b> across
<b>{n_scenes} scenes</b> ({", ".join(datasets)}). Tier thresholds
<b>{_TIER_T1}/{_TIER_T2}</b>:
d1 <b>{counts[1]:,}</b> ({pct[1]:.1f}%) ·
d2 <b>{counts[2]:,}</b> ({pct[2]:.1f}%) ·
d3 <b>{counts[3]:,}</b> ({pct[3]:.1f}%).
Manifest: <code>{escape(manifest_rel)}</code>.</p>

<section>
  <h2>Overall test_subset distributions (post-filter)</h2>
  <p>5 plots — all on the <b>survivors</b> after NPD phase-2's filter chain
  (<code>state_iou ≤ 0.35</code> → <code>L_opt ∈ [6, 12]</code> → waypoint-k=1
  acceptance: <code>grid_iou ≤ 0.7</code> + <code>fov_iou ≥ 0.7</code> +
  shape constraints + ≤80 waypoint tries). The d_score plot is tier-stacked
  with the threshold lines drawn; the L_demo-per-bucket plot shows the same
  data split into d1/d2/d3 subplots so per-tier shape is visible; non-tier
  plots use the lavender single-colour bar with percentile markers.</p>
  <div class="overview-grid">
    <img src="assets/dist_d_score.png" alt="d_score (tier-stacked + thresholds)">
    <img src="assets/dist_L_demo_per_bucket.png" alt="L_demo per tier (3 subplots)">
    <img src="assets/dist_fov_iou.png" alt="path-cumulative FOV-IoU">
    <img src="assets/dist_grid_iou.png" alt="grid-IoU demo vs corridor">
    <img src="assets/dist_L_opt.png" alt="L_opt distribution">
  </div>
</section>

{sections}
</body></html>"""

    (out_dir / "index.html").write_text(html)
    print(f"Wrote {out_dir / 'index.html'} + {len(list(assets_dir.glob('*.png')))} PNGs")


if __name__ == "__main__":
    main()
