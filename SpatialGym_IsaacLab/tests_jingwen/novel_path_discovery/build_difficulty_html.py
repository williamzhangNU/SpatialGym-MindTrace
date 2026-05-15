"""Build a dedicated difficulty analysis HTML page.

Compares F1 formula (d_score = L_demo · (1 + (1 - FOV_iou))) under two thresholding schemes:
  (a) quantile 33% / 66%
  (b) fixed thresholds 12 and 15

Outputs:
  /home/user/jingwen/Data/novel_path_demo_viz/difficulty.html
  /home/user/jingwen/Data/novel_path_demo_viz/diff_F1_score_dist_fixed.png
  /home/user/jingwen/Data/novel_path_demo_viz/diff_F1_lendist_per_bucket_fixed.png
  /home/user/jingwen/Data/novel_path_demo_viz/diff_F1_per_scene_fixed.png
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (
    DATASETS, generate_demo, load_fov_cache, load_scene, OUTPUT_DIR, L_OPT_RANGE,
)
from diff_F1_full_analysis import (
    collect, render_score_distribution, render_lendist_per_bucket, render_per_scene,
    BUCKET_COLORS, PALETTE,
)


FIXED_T1 = 12.0
FIXED_T2 = 15.0


def bucket_records(records, t1, t2):
    return {
        "d1": [r for r in records if r["d_score"] < t1],
        "d2": [r for r in records if t1 <= r["d_score"] < t2],
        "d3": [r for r in records if r["d_score"] >= t2],
    }


def stats_str(records):
    if not records: return "n=0"
    ldems = sorted(r["L_demo"] for r in records)
    n = len(ldems)
    fovs = [r["fov_iou"] for r in records]
    scrs = [r["d_score"] for r in records]
    return (f"n={n}  ·  L_demo: min={ldems[0]} p25={ldems[n//4]} med={ldems[n//2]} "
            f"p75={ldems[3*n//4]} max={ldems[-1]} μ={sum(ldems)/n:.1f}  ·  "
            f"FOV μ={sum(fovs)/len(fovs):.3f}  ·  "
            f"score range [{min(scrs):.2f}, {max(scrs):.2f}]")


def build_html(records, q_t1, q_t2):
    n = len(records)
    scores = [r["d_score"] for r in records]

    # quantile buckets
    q_buckets = bucket_records(records, q_t1, q_t2)
    # fixed buckets
    f_buckets = bucket_records(records, FIXED_T1, FIXED_T2)

    # per-scene
    def per_scene_table(buckets):
        scenes = sorted({f"{ds}__{lbl}" for ds, lbl, _ in DATASETS})
        rows = []
        for sid in scenes:
            cnt = {bn: sum(1 for r in buckets[bn] if r["scene_id"] == sid)
                   for bn in ("d1", "d2", "d3")}
            tot = sum(cnt.values())
            if tot == 0: continue
            rows.append((sid.split("__")[-1], cnt["d1"], cnt["d2"], cnt["d3"], tot))
        return rows

    out = ['''<!DOCTYPE html><html><head>
<meta charset="utf-8">
<title>Novel Path Demo — Difficulty Analysis (F1 formula)</title>
<style>
body{font-family:sans-serif;padding:20px;max-width:1400px;margin:0 auto;color:#222}
h1{color:#2c3e50}h2{color:#34495e;font-size:18px;margin-top:24px}
h3{color:#555;font-size:15px;margin:12px 0 6px}
.section{background:#fafafa;border-radius:8px;padding:18px;margin-bottom:24px;border:1px solid #eee}
.note{background:#f0f4f8;border-left:3px solid #89CFF0;padding:8px 12px;margin:12px 0;font-size:13px;color:#444}
.formula{font-family:monospace;font-size:14px;background:#fff;padding:8px 14px;border-left:3px solid #aa66cc;margin:12px 0}
.kv{font-family:monospace;font-size:12px;color:#555;margin:6px 0;line-height:1.6}
img{max-width:100%;border:1px solid #ddd;border-radius:4px;margin:6px 0}
table{border-collapse:collapse;font-size:13px;margin:8px 0}
th,td{padding:6px 12px;border:1px solid #ddd;text-align:right}
th{background:#f0f0f0}
.d1{background:#d4f4dd}.d2{background:#fdf3cc}.d3{background:#fbd7d4}
.compare{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:1100px){.compare{grid-template-columns:1fr}}
</style></head><body>
<h1>Novel Path Demo — Difficulty Analysis</h1>
<div class="note">
Locked design: <b>F1 formula</b> + <b>fixed thresholds 12 / 15</b> (post 2026-05-14 senior meeting, v2 waypoint k=1 data).
Earlier we compared this against quantile-based thresholding; the quantile boundaries
landed at <b>12.02 / 14.83</b> (almost identical to 12 / 15), confirming fixed integer thresholds are stable. Scheme-comparison removed for clarity — see git history if you need it.
<br><br>
<a href="index.html">← Main viz</a> &nbsp;·&nbsp;
<a href="simulation.html">Simulation page</a> &nbsp;·&nbsp;
<a href="../novel_path_demo_compare/index.html">4-way demo algo compare</a>
</div>

<div class="section">
<h2>F1 difficulty formula</h2>
<div class="formula">d_score = L_demo × (1 + (1 − FOV_iou))</div>
<div class="kv">
<b>Why F1</b>: among 5 candidate formulas tested, F1 has the strongest length-monotonicity
(spread = 5.6 between d1 and d3 means under v2 waypoint k=1) and clean length separation
(d1 max=11 ≤ d3 min=12 under fixed thresholds 12/15).
<br>
<b>Range</b>: L_demo ∈ [9, 21], FOV_iou ∈ [0.7, 1.0] → d_score ∈ [9, 27]
<br>
<b>Length dominates</b>: L_demo's relative variance (2.3×) > FOV multiplier's (1.3×), so
length sets the bucket; FOV adjusts within bucket.
</div>
</div>
''']

    # === Locked: Fixed thresholds 12 / 15 ===
    out.append(f'<div class="section">')
    out.append(f'<h2>Fixed thresholds — d_score = 12 and 15 (locked)</h2>')
    out.append(f'<div class="kv">d1 | d2 boundary: d_score = <b>{FIXED_T1:.0f}</b>  ·  '
               f'd2 | d3 boundary: d_score = <b>{FIXED_T2:.0f}</b></div>')
    out.append('<img src="diff_F1_score_dist_fixed.png">')
    out.append('<table><tr><th>bucket</th><th>n</th><th>%</th><th>L_demo range</th>'
               '<th>L_demo μ</th><th>FOV μ</th></tr>')
    for bn in ("d1", "d2", "d3"):
        sub = f_buckets[bn]
        n_b = len(sub)
        if n_b == 0:
            out.append(f'<tr class="{bn}"><td><b>{bn}</b></td><td>0</td>'
                       '<td>0%</td><td>—</td><td>—</td><td>—</td></tr>')
            continue
        ldems = sorted(r["L_demo"] for r in sub)
        out.append(f'<tr class="{bn}"><td><b>{bn}</b></td><td>{n_b}</td>'
                   f'<td>{100*n_b/n:.1f}%</td>'
                   f'<td>{ldems[0]} – {ldems[-1]}</td>'
                   f'<td>{sum(ldems)/n_b:.1f}</td>'
                   f'<td>{sum(r["fov_iou"] for r in sub)/n_b:.3f}</td></tr>')
    out.append('</table>')

    out.append('<h3>L_demo distribution per bucket</h3>')
    out.append('<img src="diff_F1_lendist_per_bucket_fixed.png">')

    out.append('<h3>Per-scene bucket count</h3>')
    out.append('<img src="diff_F1_per_scene_fixed.png">')
    out.append('<table><tr><th>scene</th><th>d1</th><th>d2</th><th>d3</th><th>total</th></tr>')
    for name, d1c, d2c, d3c, tot in per_scene_table(f_buckets):
        out.append(f'<tr><td>{name}</td>'
                   f'<td class="d1">{d1c} ({100*d1c/tot:.0f}%)</td>'
                   f'<td class="d2">{d2c} ({100*d2c/tot:.0f}%)</td>'
                   f'<td class="d3">{d3c} ({100*d3c/tot:.0f}%)</td>'
                   f'<td>{tot}</td></tr>')
    out.append('</table>')
    out.append('</div>')

    out.append('</body></html>')
    return "\n".join(out)


def main():
    records = collect()
    n = len(records)
    print(f"Total ACCEPT pairs: {n:,}\n")

    # Compute F1 d_score (already added by collect via diff_F1_full_analysis import,
    # but re-add to be safe)
    for r in records:
        r["d_score"] = r["L_demo"] * (1 + (1 - r["fov_iou"]))

    sorted_scores = sorted(r["d_score"] for r in records)
    q_t1 = sorted_scores[n // 3]
    q_t2 = sorted_scores[2 * n // 3]
    print(f"Quantile thresholds: t1={q_t1:.2f}, t2={q_t2:.2f}")
    print(f"Fixed thresholds:    t1={FIXED_T1}, t2={FIXED_T2}\n")

    # Render PNGs (fixed thresholds only; quantile PNG generation removed
    # since the HTML no longer shows Scheme A — see git history if needed).
    render_score_distribution(records, FIXED_T1, FIXED_T2,
                              OUTPUT_DIR / "diff_F1_score_dist_fixed.png")
    render_lendist_per_bucket(bucket_records(records, FIXED_T1, FIXED_T2),
                              OUTPUT_DIR / "diff_F1_lendist_per_bucket_fixed.png")
    render_per_scene(records, FIXED_T1, FIXED_T2,
                     OUTPUT_DIR / "diff_F1_per_scene_fixed.png")

    # Print fixed bucket stats
    print("Fixed thresholds (12, 15):")
    f_buckets = bucket_records(records, FIXED_T1, FIXED_T2)
    for bn, sub in f_buckets.items():
        if not sub:
            print(f"  {bn}: n=0")
            continue
        ldems = sorted(r["L_demo"] for r in sub)
        fovs = [r["fov_iou"] for r in sub]
        print(f"  {bn}: n={len(sub):>4} ({100*len(sub)/n:.1f}%)  "
              f"L_demo: min={ldems[0]} p25={ldems[len(ldems)//4]} "
              f"med={ldems[len(ldems)//2]} p75={ldems[3*len(ldems)//4]} "
              f"max={ldems[-1]} μ={sum(ldems)/len(ldems):.1f}  ·  "
              f"FOV μ={sum(fovs)/len(fovs):.3f}")

    # Per-scene fixed
    print("\nPer-scene (fixed thresholds):")
    scenes = sorted({f"{ds}__{lbl}" for ds, lbl, _ in DATASETS})
    for sid in scenes:
        cnt = {bn: sum(1 for r in f_buckets[bn] if r["scene_id"] == sid)
               for bn in ("d1", "d2", "d3")}
        tot = sum(cnt.values())
        if tot == 0: continue
        print(f"  {sid:<32}  d1={cnt['d1']:>4} ({100*cnt['d1']/tot:>4.1f}%)  "
              f"d2={cnt['d2']:>4} ({100*cnt['d2']/tot:>4.1f}%)  "
              f"d3={cnt['d3']:>4} ({100*cnt['d3']/tot:>4.1f}%)")

    # Build HTML
    html = build_html(records, q_t1, q_t2)
    out_html = OUTPUT_DIR / "difficulty.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"\nDONE: {out_html}")
    print(f"URL:  http://localhost:8889/jingwen/Data/novel_path_demo_viz/difficulty.html")


if __name__ == "__main__":
    main()
