"""Two extra analyses:

  Q2 — L_opt and L_demo distribution among ACCEPT pairs (post-§B), patched into index.html
  Q3 — New difficulty formula:  d_score = L_demo × (1 - FOV_iou)
       quantile-bucketed; per-bucket L_demo statistics

Outputs:
  /home/user/jingwen/Data/novel_path_demo_viz/lopt_distribution_accept.png
  /home/user/jingwen/Data/novel_path_demo_viz/ldemo_distribution_accept.png
  /home/user/jingwen/Data/novel_path_demo_viz/diff_E_lendist.png   (new formula)
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (
    DATASETS, generate_demo, load_fov_cache, load_scene, OUTPUT_DIR, L_OPT_RANGE,
)

PALETTE = [(52, 152, 219), (231, 76, 60), (46, 204, 113),
           (241, 196, 15), (155, 89, 182), (52, 73, 94)]


def collect_accepts():
    out = []
    for ds, lbl, dpath in DATASETS:
        scene_dir = Path(dpath)
        if not scene_dir.exists():
            continue
        sid = f"{ds}__{lbl}"
        scene = load_scene(scene_dir)
        fov_cache = load_fov_cache(sid)
        for p in scene.pairs:
            if not (L_OPT_RANGE[0] <= p["len"] <= L_OPT_RANGE[1]):
                continue
            S = tuple(p["init"]); G = tuple(p["goal"])
            res = generate_demo(S, G, scene.walkable, scene.adjacency, scene, sid, fov_cache)
            if res.code != "ACCEPT":
                continue
            out.append({"scene_id": sid, "L_opt": res.L_opt, "L_demo": res.L_demo,
                        "fov_iou": float(res.fov_iou), "grid_iou": float(res.iou)})
    return out


def histogram(records, key, bins, title, out_path, xlabel, palette_by_scene, caption=""):
    width, height = 900, 360
    pad_l, pad_b, pad_t, pad_r = 60, 50, 36, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_b - pad_t

    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except OSError:
        font = font_b = ImageFont.load_default()

    n_bins = len(bins) - 1
    counts = {sid: [0] * n_bins for sid in palette_by_scene}
    for r in records:
        v = r.get(key)
        if v is None:
            continue
        for b in range(n_bins):
            if bins[b] <= v < bins[b + 1] or (b == n_bins - 1 and v == bins[-1]):
                counts.setdefault(r["scene_id"], [0] * n_bins)[b] += 1
                break
    total_per_bin = [sum(counts.get(sid, [0] * n_bins)[b] for sid in palette_by_scene)
                     for b in range(n_bins)]
    max_count = max(total_per_bin) if total_per_bin else 1

    for ti in range(5):
        y = pad_t + plot_h - int(plot_h * ti / 4)
        v = max_count * ti / 4
        draw.line([pad_l - 4, y, pad_l + plot_w, y], fill=(220, 220, 220))
        draw.text((6, y - 6), f"{int(v)}", fill=(80, 80, 80), font=font)

    bar_w = plot_w / n_bins
    for b in range(n_bins):
        x0 = pad_l + b * bar_w
        cum = 0
        for ci, sid in enumerate(sorted(palette_by_scene)):
            c = counts.get(sid, [0] * n_bins)[b]
            if c == 0:
                continue
            h_pix = int(plot_h * c / max(max_count, 1))
            y0 = pad_t + plot_h - int(plot_h * cum / max(max_count, 1)) - h_pix
            y1 = pad_t + plot_h - int(plot_h * cum / max(max_count, 1))
            draw.rectangle([x0 + 1, y0, x0 + bar_w - 1, y1],
                           fill=palette_by_scene[sid])
            cum += c

    n_labels = min(n_bins, 12)
    step = max(1, n_bins // n_labels)
    for b in range(0, n_bins + 1, step):
        x = pad_l + int(plot_w * b / n_bins)
        draw.line([x, pad_t + plot_h, x, pad_t + plot_h + 4], fill=(120, 120, 120))
        lbl = f"{bins[b]:.2f}" if isinstance(bins[b], float) else f"{bins[b]}"
        draw.text((x - 12, pad_t + plot_h + 6), lbl, fill=(80, 80, 80), font=font)
    draw.text((pad_l + plot_w // 2 - 30, pad_t + plot_h + 22), xlabel,
              fill=(80, 80, 80), font=font)

    draw.text((pad_l, 6), title, fill=(40, 40, 40), font=font_b)
    if caption:
        draw.text((pad_l, 22), caption, fill=(100, 100, 100), font=font)

    lx = pad_l + plot_w - 240
    ly = pad_t + 6
    for ci, sid in enumerate(sorted(palette_by_scene)):
        n = sum(counts.get(sid, [0] * n_bins))
        draw.rectangle([lx, ly, lx + 10, ly + 10], fill=palette_by_scene[sid])
        draw.text((lx + 14, ly - 1), f"{sid.split('__')[-1]} (n={n})",
                  fill=(60, 60, 60), font=font)
        ly += 13

    img.save(out_path)


def patch_html(insertions: list[tuple[str, str]]):
    """Insert HTML blocks before the per-scene sections."""
    html_path = OUTPUT_DIR / "index.html"
    html = html_path.read_text(encoding="utf-8")
    marker = '<div class="section"><h2>Overall reject-code distribution'
    if marker in html:
        new_block = "\n".join(insertions) + "\n"
        html = html.replace(marker, new_block + marker)
        html_path.write_text(html, encoding="utf-8")
        print(f"[patch] inserted {len(insertions)} sections into {html_path}")
    else:
        print(f"[WARN] marker not found")


def stats(values):
    s = sorted(values)
    n = len(s)
    if n == 0: return None
    return {"n": n, "min": s[0], "p25": s[int(0.25 * n)],
            "median": s[n // 2], "p75": s[int(0.75 * n)],
            "max": s[-1], "mean": sum(s) / n}


def main():
    print("Collecting ACCEPT pairs...")
    records = collect_accepts()
    print(f"  total: {len(records):,}\n")

    palette_by_scene = {f"{ds}__{lbl}": PALETTE[i % len(PALETTE)]
                         for i, (ds, lbl, _) in enumerate(DATASETS)}

    # --- Q2: L_opt and L_demo distributions on ACCEPTs ---
    L_opts = [r["L_opt"] for r in records]
    L_demos = [r["L_demo"] for r in records]

    print(f"L_opt (ACCEPT)  range [{min(L_opts)}, {max(L_opts)}], mean {sum(L_opts)/len(L_opts):.2f}")
    print(f"L_demo (ACCEPT) range [{min(L_demos)}, {max(L_demos)}], mean {sum(L_demos)/len(L_demos):.2f}")

    # L_opt counts
    counts = {l: sum(1 for v in L_opts if v == l) for l in range(6, 13)}
    print(f"L_opt distribution: {dict(sorted(counts.items()))}")
    print()

    histogram(
        records, "L_opt", list(range(6, 14)),
        f"L_opt distribution among ACCEPT pairs (post-§B)",
        OUTPUT_DIR / "lopt_distribution_accept.png",
        xlabel="L_opt (state-BFS steps in ORIGINAL graph)",
        palette_by_scene=palette_by_scene,
        caption=f"n={len(L_opts)}  ·  range [{min(L_opts)}, {max(L_opts)}]  ·  "
                f"mean {sum(L_opts)/len(L_opts):.2f}",
    )

    histogram(
        records, "L_demo", list(range(min(L_demos), max(L_demos) + 2)),
        f"L_demo distribution among ACCEPT pairs (post-§B)",
        OUTPUT_DIR / "ldemo_distribution_accept.png",
        xlabel="L_demo (state-BFS steps after barriers)",
        palette_by_scene=palette_by_scene,
        caption=f"n={len(L_demos)}  ·  range [{min(L_demos)}, {max(L_demos)}]  ·  "
                f"mean {sum(L_demos)/len(L_demos):.2f}",
    )

    # --- Q3: new difficulty formula d = L_demo × (1 - FOV_iou) ---
    print("=" * 70)
    print("[Q3] d_score = L_demo × (1 - FOV_iou)  [no rescale on length, smooth FOV]")
    for r in records:
        r["d_score_E"] = r["L_demo"] * (1 - r["fov_iou"])
    scores = [r["d_score_E"] for r in records]
    print(f"   d_score range: [{min(scores):.2f}, {max(scores):.2f}], "
          f"mean {sum(scores)/len(scores):.2f}")

    # Quantile bucket
    sorted_idx = sorted(range(len(records)), key=lambda i: records[i]["d_score_E"])
    n = len(sorted_idx)
    n1, n2 = n // 3, 2 * n // 3
    d1_idx = sorted_idx[:n1]; d2_idx = sorted_idx[n1:n2]; d3_idx = sorted_idx[n2:]
    print()
    print(f"Quantile-bucket L_demo statistics:")
    print(f"  {'bucket':<5} {'n':>5}  {'min':>4} {'p25':>4} {'med':>4} {'p75':>4} {'max':>4} {'μ':>5}  "
          f"{'μ_FOV':>6} {'μ_score':>8}")
    for name, idxs in [("d1", d1_idx), ("d2", d2_idx), ("d3", d3_idx)]:
        ldems = [records[i]["L_demo"] for i in idxs]
        fovs = [records[i]["fov_iou"] for i in idxs]
        ds = [records[i]["d_score_E"] for i in idxs]
        s = stats(ldems)
        if not s:
            continue
        print(f"  {name:<5} {s['n']:>5}  {s['min']:>4} {s['p25']:>4} {s['median']:>4} "
              f"{s['p75']:>4} {s['max']:>4} {s['mean']:>5.1f}  "
              f"{sum(fovs)/len(fovs):>6.3f} {sum(ds)/len(ds):>8.2f}")

    # Histogram of d_score_E
    bins = [0.0 + i * 0.5 for i in range(int(max(scores) / 0.5) + 2)]
    histogram(
        records, "d_score_E", bins,
        "Difficulty score: d = L_demo × (1 - FOV_iou)",
        OUTPUT_DIR / "diff_E_score_distribution.png",
        xlabel="d_score = L_demo × (1 - FOV_iou)",
        palette_by_scene=palette_by_scene,
        caption=f"n={len(scores)}  ·  range [{min(scores):.2f}, {max(scores):.2f}]  ·  "
                f"mean {sum(scores)/len(scores):.2f}  ·  thresholds via quantile 33/66",
    )

    # Per-bucket L_demo histogram for E
    for name, idxs in [("d1", d1_idx), ("d2", d2_idx), ("d3", d3_idx)]:
        sub = [records[i] for i in idxs]
        if not sub:
            continue
        l_min = min(r["L_demo"] for r in sub)
        l_max = max(r["L_demo"] for r in sub)
        histogram(
            sub, "L_demo", list(range(l_min, l_max + 2)),
            f"E-formula bucket {name}: L_demo distribution",
            OUTPUT_DIR / f"diff_E_bucket_{name}_lendist.png",
            xlabel="L_demo",
            palette_by_scene=palette_by_scene,
            caption=f"n={len(sub)}  ·  range [{l_min}, {l_max}]"
        )

    # Patch HTML
    blocks = [
        f'<div class="section"><h2>L_opt distribution among ACCEPT pairs</h2>'
        f'<div class="codes">n={len(L_opts)}  ·  mean {sum(L_opts)/len(L_opts):.2f}  ·  range [{min(L_opts)}, {max(L_opts)}]</div>'
        f'<img src="lopt_distribution_accept.png">'
        f'<div class="codes">All eligible pairs have L_opt ∈ [6, 12] by construction; this shows post-§B ACCEPT distribution.</div>'
        f'</div>',

        f'<div class="section"><h2>L_demo distribution among ACCEPT pairs</h2>'
        f'<div class="codes">n={len(L_demos)}  ·  mean {sum(L_demos)/len(L_demos):.2f}  ·  range [{min(L_demos)}, {max(L_demos)}]</div>'
        f'<img src="ldemo_distribution_accept.png">'
        f'<div class="codes">L_demo ∈ [1.5·L_opt, 1.75·L_opt] by acceptance rule.</div>'
        f'</div>',
    ]
    patch_html(blocks)
    print(f"\nSaved:")
    for fn in ["lopt_distribution_accept.png", "ldemo_distribution_accept.png",
               "diff_E_score_distribution.png",
               "diff_E_bucket_d1_lendist.png", "diff_E_bucket_d2_lendist.png",
               "diff_E_bucket_d3_lendist.png"]:
        print(f"  {OUTPUT_DIR / fn}")


if __name__ == "__main__":
    main()
