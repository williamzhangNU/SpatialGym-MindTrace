"""Full analysis of F1 difficulty formula:  d_score = L_demo · (1 + (1 - FOV_iou))

Outputs:
  /home/user/jingwen/Data/novel_path_demo_viz/diff_F1_score_dist.png        — d_score histogram + threshold lines
  /home/user/jingwen/Data/novel_path_demo_viz/diff_F1_lendist_per_bucket.png — L_demo per bucket (stacked side-by-side)
  /home/user/jingwen/Data/novel_path_demo_viz/diff_F1_per_scene.png         — per-scene bucket breakdown
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (
    DATASETS, load_fov_cache, load_scene, OUTPUT_DIR, L_OPT_RANGE,
)
from compare_methods import generate_demo_waypoint

PALETTE = [(52, 152, 219), (231, 76, 60), (46, 204, 113),
           (241, 196, 15), (155, 89, 182), (52, 73, 94)]
BUCKET_COLORS = {"d1": (46, 204, 113), "d2": (241, 196, 15), "d3": (231, 76, 60)}


def collect():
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
            # v2: switched from barrier to Waypoint k=1 (post 2026-05-14 senior meeting)
            res = generate_demo_waypoint(
                S, G, scene.walkable, scene.adjacency, scene, sid, fov_cache,
                len_hi=1.75)
            if res.code != "ACCEPT":
                continue
            d = res.L_demo * (1 + (1 - float(res.fov_iou)))
            out.append({"scene_id": sid, "L_opt": res.L_opt, "L_demo": res.L_demo,
                        "fov_iou": float(res.fov_iou), "grid_iou": float(res.iou),
                        "d_score": d})
    return out


def render_score_distribution(records, t1, t2, out_path):
    width, height = 950, 380
    pad_l, pad_b, pad_t, pad_r = 60, 50, 50, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_b - pad_t

    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    except OSError:
        font = font_b = ImageFont.load_default()

    palette_by_scene = {f"{ds}__{lbl}": PALETTE[i % len(PALETTE)]
                       for i, (ds, lbl, _) in enumerate(DATASETS)}

    scores = [r["d_score"] for r in records]
    s_min, s_max = min(scores), max(scores)
    bins = [s_min + i * 0.5 for i in range(int((s_max - s_min) / 0.5) + 2)]
    n_bins = len(bins) - 1

    counts = {sid: [0] * n_bins for sid in palette_by_scene}
    for r in records:
        v = r["d_score"]
        for b in range(n_bins):
            if bins[b] <= v < bins[b + 1] or (b == n_bins - 1 and v == bins[-1]):
                counts.setdefault(r["scene_id"], [0] * n_bins)[b] += 1
                break
    total_per_bin = [sum(counts[sid][b] for sid in counts) for b in range(n_bins)]
    max_count = max(total_per_bin) if total_per_bin else 1

    # Y axis ticks
    for ti in range(5):
        y = pad_t + plot_h - int(plot_h * ti / 4)
        v = max_count * ti / 4
        draw.line([pad_l - 4, y, pad_l + plot_w, y], fill=(220, 220, 220))
        draw.text((6, y - 6), f"{int(v)}", fill=(80, 80, 80), font=font)

    # bars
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

    # threshold vertical lines
    for thr, label, col in [(t1, "d1|d2", (46, 204, 113)),
                             (t2, "d2|d3", (231, 76, 60))]:
        x = pad_l + int(plot_w * (thr - s_min) / (s_max - s_min))
        draw.line([x, pad_t, x, pad_t + plot_h], fill=col, width=2)
        draw.text((x + 4, pad_t + 4), f"{label}\nd={thr:.2f}",
                  fill=col, font=font_b)

    # X ticks every 2 score units
    score_step = 2
    cur = int(s_min // score_step) * score_step
    while cur <= s_max + score_step:
        x = pad_l + int(plot_w * (cur - s_min) / (s_max - s_min))
        if pad_l <= x <= pad_l + plot_w:
            draw.line([x, pad_t + plot_h, x, pad_t + plot_h + 4], fill=(120, 120, 120))
            draw.text((x - 8, pad_t + plot_h + 6), f"{cur:.0f}",
                      fill=(80, 80, 80), font=font)
        cur += score_step

    draw.text((pad_l + plot_w // 2 - 80, pad_t + plot_h + 22),
              "d_score = L_demo × (1 + (1 − FOV_iou))",
              fill=(80, 80, 80), font=font)

    draw.text((pad_l, 6), "F1 difficulty score distribution + quantile thresholds",
              fill=(40, 40, 40), font=font_b)
    draw.text((pad_l, 26), f"n={len(scores)} ACCEPT pairs  ·  range [{s_min:.2f}, {s_max:.2f}]  ·  "
              f"mean {sum(scores)/len(scores):.2f}",
              fill=(110, 110, 110), font=font)

    # legend
    lx = pad_l + plot_w - 240
    ly = pad_t + 6
    for ci, sid in enumerate(sorted(palette_by_scene)):
        n = sum(counts.get(sid, []))
        draw.rectangle([lx, ly, lx + 10, ly + 10], fill=palette_by_scene[sid])
        draw.text((lx + 14, ly - 1), f"{sid.split('__')[-1]} (n={n})",
                  fill=(60, 60, 60), font=font)
        ly += 13

    img.save(out_path)


def render_lendist_per_bucket(buckets: dict, out_path):
    """3 stacked histograms (one per bucket) of L_demo, palette by scene."""
    width, height = 950, 600
    pad_l, pad_t, gap = 90, 50, 18
    plot_w = width - pad_l - 30
    sub_h = (height - pad_t - 2 * gap) // 3 - 30

    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    except OSError:
        font = font_b = ImageFont.load_default()

    palette_by_scene = {f"{ds}__{lbl}": PALETTE[i % len(PALETTE)]
                       for i, (ds, lbl, _) in enumerate(DATASETS)}

    all_lens = [r["L_demo"] for sub in buckets.values() for r in sub]
    L_min, L_max = min(all_lens), max(all_lens)
    bins = list(range(L_min, L_max + 2))
    n_bins = len(bins) - 1

    # global max count for shared y axis
    bucket_counts = {}
    for bn, sub in buckets.items():
        c = {sid: [0] * n_bins for sid in palette_by_scene}
        for r in sub:
            for b in range(n_bins):
                if bins[b] <= r["L_demo"] < bins[b + 1] or (b == n_bins - 1 and r["L_demo"] == bins[-1]):
                    c.setdefault(r["scene_id"], [0] * n_bins)[b] += 1
                    break
        bucket_counts[bn] = c
    max_count = max(
        sum(c[sid][b] for sid in c) for c in bucket_counts.values() for b in range(n_bins)
    ) or 1

    draw.text((pad_l, 6), "L_demo distribution per bucket (F1)",
              fill=(40, 40, 40), font=font_b)
    draw.text((pad_l, 24), f"x = L_demo (state-BFS steps)  ·  shared y-scale  ·  "
              f"range [{L_min}, {L_max}]",
              fill=(110, 110, 110), font=font)

    bar_w = plot_w / n_bins
    for bi, (bn, sub) in enumerate(buckets.items()):
        y_top = pad_t + bi * (sub_h + 30 + gap)
        # bucket label
        draw.text((6, y_top + sub_h // 2 - 10), bn,
                  fill=BUCKET_COLORS[bn], font=font_b)
        # stats string
        ldems = sorted(r["L_demo"] for r in sub)
        n = len(ldems)
        if n > 0:
            stats_str = (f"n={n}  ·  min={ldems[0]}  ·  p25={ldems[n//4]}  "
                         f"·  median={ldems[n//2]}  ·  p75={ldems[3*n//4]}  "
                         f"·  max={ldems[-1]}  ·  μ={sum(ldems)/n:.1f}")
            draw.text((40, y_top + sub_h // 2 - 10), stats_str,
                      fill=(60, 60, 60), font=font)

        # y axis
        for ti in range(5):
            y = y_top + sub_h - int(sub_h * ti / 4)
            v = max_count * ti / 4
            draw.line([pad_l - 4, y, pad_l + plot_w, y], fill=(230, 230, 230))
            if ti % 2 == 0:
                draw.text((pad_l - 35, y - 6), f"{int(v)}",
                          fill=(120, 120, 120), font=font)

        c = bucket_counts[bn]
        for b in range(n_bins):
            x0 = pad_l + b * bar_w
            cum = 0
            for ci, sid in enumerate(sorted(palette_by_scene)):
                cnt = c.get(sid, [0] * n_bins)[b]
                if cnt == 0:
                    continue
                h_pix = int(sub_h * cnt / max_count)
                y0 = y_top + sub_h - int(sub_h * cum / max_count) - h_pix
                y1 = y_top + sub_h - int(sub_h * cum / max_count)
                draw.rectangle([x0 + 1, y0, x0 + bar_w - 1, y1],
                               fill=palette_by_scene[sid])
                cum += cnt

        # x ticks
        for b in range(0, n_bins + 1, 2):
            x = pad_l + int(plot_w * b / n_bins)
            draw.line([x, y_top + sub_h, x, y_top + sub_h + 4], fill=(160, 160, 160))
            draw.text((x - 8, y_top + sub_h + 6), str(bins[b]),
                      fill=(100, 100, 100), font=font)

    img.save(out_path)


def render_per_scene(records, t1, t2, out_path):
    """Per-scene bucket counts as side-by-side bars."""
    palette_by_scene = {f"{ds}__{lbl}": PALETTE[i % len(PALETTE)]
                       for i, (ds, lbl, _) in enumerate(DATASETS)}

    width, height = 900, 380
    pad_l, pad_t, pad_b = 80, 50, 50
    plot_w = width - pad_l - 30
    plot_h = height - pad_t - pad_b

    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    except OSError:
        font = font_b = ImageFont.load_default()

    scene_ids = sorted(palette_by_scene)
    bucket_per_scene = {sid: {"d1": 0, "d2": 0, "d3": 0} for sid in scene_ids}
    for r in records:
        if r["d_score"] < t1: bn = "d1"
        elif r["d_score"] < t2: bn = "d2"
        else: bn = "d3"
        bucket_per_scene[r["scene_id"]][bn] += 1

    max_v = max(max(bucket_per_scene[sid].values()) for sid in scene_ids) or 1
    n_scenes = len(scene_ids)
    group_w = plot_w / n_scenes
    bar_w = (group_w - 10) / 3

    # Y axis
    for ti in range(5):
        y = pad_t + plot_h - int(plot_h * ti / 4)
        v = max_v * ti / 4
        draw.line([pad_l - 4, y, pad_l + plot_w, y], fill=(220, 220, 220))
        draw.text((6, y - 6), f"{int(v)}", fill=(80, 80, 80), font=font)

    for si, sid in enumerate(scene_ids):
        x_base = pad_l + si * group_w + 5
        for bi, bn in enumerate(["d1", "d2", "d3"]):
            cnt = bucket_per_scene[sid][bn]
            h_pix = int(plot_h * cnt / max_v)
            x0 = x_base + bi * bar_w
            y0 = pad_t + plot_h - h_pix
            draw.rectangle([x0, y0, x0 + bar_w - 2, pad_t + plot_h],
                           fill=BUCKET_COLORS[bn])
            if cnt > 0:
                draw.text((x0 - 2, y0 - 12), str(cnt),
                          fill=(60, 60, 60), font=font)
        # scene label
        x_lbl = x_base + group_w / 2 - 30
        draw.text((x_base, pad_t + plot_h + 8), sid.split("__")[-1],
                  fill=(60, 60, 60), font=font)

    draw.text((pad_l, 6), "Per-scene bucket count (F1, quantile thresholds)",
              fill=(40, 40, 40), font=font_b)
    # legend
    lx = pad_l + plot_w - 200
    ly = pad_t + 6
    for bn in ["d1", "d2", "d3"]:
        draw.rectangle([lx, ly, lx + 10, ly + 10], fill=BUCKET_COLORS[bn])
        draw.text((lx + 14, ly - 1), bn, fill=BUCKET_COLORS[bn], font=font_b)
        ly += 14

    img.save(out_path)


def main():
    records = collect()
    n = len(records)
    print(f"Total ACCEPT pairs: {n:,}\n")

    scores = sorted(r["d_score"] for r in records)
    t1 = scores[n // 3]
    t2 = scores[2 * n // 3]

    print(f"d_score range: [{scores[0]:.2f}, {scores[-1]:.2f}]  ·  mean {sum(scores)/n:.2f}")
    print(f"Quantile thresholds (33%, 66%):")
    print(f"  d1 | d2 boundary: d_score = {t1:.2f}")
    print(f"  d2 | d3 boundary: d_score = {t2:.2f}")
    print()

    buckets = {
        "d1": [r for r in records if r["d_score"] < t1],
        "d2": [r for r in records if t1 <= r["d_score"] < t2],
        "d3": [r for r in records if r["d_score"] >= t2],
    }
    for bn, sub in buckets.items():
        ldems = sorted(r["L_demo"] for r in sub)
        fovs = [r["fov_iou"] for r in sub]
        scrs = [r["d_score"] for r in sub]
        print(f"{bn}: n={len(sub):>4} ({100*len(sub)/n:.1f}%)  "
              f"L_demo: min={ldems[0]} p25={ldems[len(ldems)//4]} "
              f"med={ldems[len(ldems)//2]} p75={ldems[3*len(ldems)//4]} "
              f"max={ldems[-1]} μ={sum(ldems)/len(ldems):.1f}  ·  "
              f"FOV μ={sum(fovs)/len(fovs):.3f}  ·  "
              f"score range [{min(scrs):.2f}, {max(scrs):.2f}]")

    # Per-scene
    print("\nPer-scene bucket count:")
    palette_by_scene = {f"{ds}__{lbl}": None for ds, lbl, _ in DATASETS}
    for sid in sorted(palette_by_scene):
        cnt = {"d1": 0, "d2": 0, "d3": 0}
        for r in records:
            if r["scene_id"] != sid: continue
            if r["d_score"] < t1: cnt["d1"] += 1
            elif r["d_score"] < t2: cnt["d2"] += 1
            else: cnt["d3"] += 1
        total = sum(cnt.values())
        if total == 0: continue
        print(f"  {sid:<32} d1={cnt['d1']:>4} ({100*cnt['d1']/total:>4.1f}%)  "
              f"d2={cnt['d2']:>4} ({100*cnt['d2']/total:>4.1f}%)  "
              f"d3={cnt['d3']:>4} ({100*cnt['d3']/total:>4.1f}%)")

    # Render PNGs
    render_score_distribution(records, t1, t2, OUTPUT_DIR / "diff_F1_score_dist.png")
    render_lendist_per_bucket(buckets, OUTPUT_DIR / "diff_F1_lendist_per_bucket.png")
    render_per_scene(records, t1, t2, OUTPUT_DIR / "diff_F1_per_scene.png")

    print(f"\nSaved 3 PNGs to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
