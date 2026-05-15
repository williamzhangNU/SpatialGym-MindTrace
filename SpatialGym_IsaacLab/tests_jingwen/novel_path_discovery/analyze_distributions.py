"""Analyze demo length distribution + LEN_HI=1.75 vs 2.0 + difficulty bucketing.

Outputs:
  /home/user/jingwen/Data/novel_path_demo_viz/demo_length_distribution.png
  /home/user/jingwen/Data/novel_path_demo_viz/len_hi_comparison.txt
  /home/user/jingwen/Data/novel_path_demo_viz/difficulty_buckets.png
  + chat-friendly summary printed to stdout
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import visualize_demo_paths as vdp
from visualize_demo_paths import (
    DATASETS, generate_demo, load_fov_cache, load_scene, OUTPUT_DIR, L_OPT_RANGE,
)

OUT = OUTPUT_DIR

PALETTE = [(52, 152, 219), (231, 76, 60), (46, 204, 113),
           (241, 196, 15), (155, 89, 182), (52, 73, 94)]


def collect(len_hi: float):
    """Re-run §B over all eligible pairs with given LEN_HI; return per-pair records."""
    saved_hi = vdp.LEN_HI
    vdp.LEN_HI = len_hi
    out = []
    for dataset, scene_label, scene_dir_str in DATASETS:
        scene_dir = Path(scene_dir_str)
        if not scene_dir.exists():
            continue
        scene_id = f"{dataset}__{scene_label}"
        scene = load_scene(scene_dir)
        fov_cache = load_fov_cache(scene_id)
        for p in scene.pairs:
            if not (L_OPT_RANGE[0] <= p["len"] <= L_OPT_RANGE[1]):
                continue
            S = tuple(p["init"])
            G = tuple(p["goal"])
            res = generate_demo(S, G, scene.walkable, scene.adjacency, scene, scene_id, fov_cache)
            out.append({
                "scene_id": scene_id,
                "code": res.code,
                "L_opt": res.L_opt,
                "L_demo": res.L_demo,
                "ratio": (res.L_demo / res.L_opt) if res.L_opt > 0 else 0.0,
                "grid_iou": float(res.iou),
                "fov_iou": float(res.fov_iou) if res.fov_iou >= 0 else None,
            })
    vdp.LEN_HI = saved_hi
    return out


def histogram(records, bin_key, bins, palette_by_scene, title, out_path,
              xlabel="x", caption=""):
    """Stacked-by-scene histogram. `bins` = list of (lo, hi) edges."""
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
    counts: dict[str, list[int]] = {sid: [0] * n_bins for sid in palette_by_scene}
    for r in records:
        v = r[bin_key]
        if v is None:
            continue
        for b in range(n_bins):
            if bins[b] <= v < bins[b + 1] or (b == n_bins - 1 and v == bins[-1]):
                counts.get(r["scene_id"], [0] * n_bins)[b] += 1
                break
    total_per_bin = [sum(counts[sid][b] for sid in counts) for b in range(n_bins)]
    max_count = max(total_per_bin) if total_per_bin else 1

    # axes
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

    # X tick labels (every other or so)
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

    # legend
    lx = pad_l + plot_w - 240
    ly = pad_t + 6
    for ci, sid in enumerate(sorted(palette_by_scene)):
        n = sum(counts.get(sid, [0] * n_bins))
        draw.rectangle([lx, ly, lx + 10, ly + 10], fill=palette_by_scene[sid])
        draw.text((lx + 14, ly - 1), f"{sid.split('__')[-1]} (n={n})",
                  fill=(60, 60, 60), font=font)
        ly += 13

    img.save(out_path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Build palette mapping
    palette_by_scene: dict[str, tuple] = {}
    for i, (ds, lbl, _) in enumerate(DATASETS):
        palette_by_scene[f"{ds}__{lbl}"] = PALETTE[i % len(PALETTE)]

    print("=" * 70)
    print("[1] Re-running §B with LEN_HI=1.75 (current)")
    rec_175 = collect(1.75)
    accepted_175 = [r for r in rec_175 if r["code"] == "ACCEPT"]
    print(f"   eligible pairs: {len(rec_175):,}")
    print(f"   ACCEPT: {len(accepted_175):,} ({100 * len(accepted_175) / max(len(rec_175), 1):.1f}%)")

    print()
    print("[2] Re-running §B with LEN_HI=2.0 (proposed wider)")
    rec_200 = collect(2.0)
    accepted_200 = [r for r in rec_200 if r["code"] == "ACCEPT"]
    print(f"   eligible pairs: {len(rec_200):,}")
    print(f"   ACCEPT: {len(accepted_200):,} ({100 * len(accepted_200) / max(len(rec_200), 1):.1f}%)")
    print(f"   Δ = +{len(accepted_200) - len(accepted_175):,} pairs "
          f"(+{100 * (len(accepted_200) / max(len(accepted_175), 1) - 1):.0f}%)")

    # Per-scene comparison
    print("\n   Per-scene ACCEPT comparison:")
    print(f"   {'scene':<32} {'1.75':>8} {'2.0':>8} {'Δ':>8}")
    for sid in palette_by_scene:
        n175 = sum(1 for r in accepted_175 if r["scene_id"] == sid)
        n200 = sum(1 for r in accepted_200 if r["scene_id"] == sid)
        print(f"   {sid:<32} {n175:>8} {n200:>8} {n200-n175:>+8}")

    # Demo length distributions
    print("\n[3] Building distribution PNGs...")

    # L_demo distribution (current 1.75)
    demo_lens_175 = [r["L_demo"] for r in accepted_175]
    if demo_lens_175:
        max_l = max(demo_lens_175)
        min_l = min(demo_lens_175)
        bins = list(range(min_l, max_l + 2))
        n_total = len(demo_lens_175)
        avg = sum(demo_lens_175) / n_total
        histogram(
            accepted_175, "L_demo", bins, palette_by_scene,
            title=f"L_demo distribution — LEN_HI=1.75 (current)",
            out_path=OUT / "demo_length_distribution_1.75.png",
            xlabel="L_demo (state-BFS steps)",
            caption=f"n={n_total}  ·  mean={avg:.1f}  ·  range [{min_l}, {max_l}]"
        )

    demo_lens_200 = [r["L_demo"] for r in accepted_200]
    if demo_lens_200:
        max_l = max(demo_lens_200)
        min_l = min(demo_lens_200)
        bins = list(range(min_l, max_l + 2))
        n_total = len(demo_lens_200)
        avg = sum(demo_lens_200) / n_total
        histogram(
            accepted_200, "L_demo", bins, palette_by_scene,
            title=f"L_demo distribution — LEN_HI=2.0 (proposed)",
            out_path=OUT / "demo_length_distribution_2.0.png",
            xlabel="L_demo (state-BFS steps)",
            caption=f"n={n_total}  ·  mean={avg:.1f}  ·  range [{min_l}, {max_l}]"
        )

    # Ratio distribution
    ratios_175 = [r["ratio"] for r in accepted_175]
    if ratios_175:
        bins = [1.5 + 0.05 * i for i in range(int((1.75 - 1.5) / 0.05) + 2)]
        avg = sum(ratios_175) / len(ratios_175)
        histogram(
            accepted_175, "ratio", bins, palette_by_scene,
            title=f"L_demo / L_opt ratio — LEN_HI=1.75",
            out_path=OUT / "demo_ratio_distribution_1.75.png",
            xlabel="L_demo / L_opt",
            caption=f"n={len(ratios_175)}  ·  mean={avg:.2f}"
        )
    ratios_200 = [r["ratio"] for r in accepted_200]
    if ratios_200:
        bins = [1.5 + 0.05 * i for i in range(int((2.0 - 1.5) / 0.05) + 2)]
        avg = sum(ratios_200) / len(ratios_200)
        histogram(
            accepted_200, "ratio", bins, palette_by_scene,
            title=f"L_demo / L_opt ratio — LEN_HI=2.0",
            out_path=OUT / "demo_ratio_distribution_2.0.png",
            xlabel="L_demo / L_opt",
            caption=f"n={len(ratios_200)}  ·  mean={avg:.2f}"
        )

    # ============== Difficulty score (rescaled sum, no weights) ==============
    print("\n[4] Difficulty score (rescaled sum, no weights, on LEN_HI=1.75 ACCEPT)...")

    def d_score(r):
        d_fov = (1.0 - r["fov_iou"]) / 0.3            # FOV ∈ [0.7, 1.0] → [1, 0]
        d_grid = (0.7 - r["grid_iou"]) / 0.7           # grid ∈ [0, 0.7] → [1, 0]
        d_len = (r["L_opt"] - 6) / 6                   # L_opt ∈ [6, 12] → [0, 1]
        # Clamp to [0, 1] each
        d_fov = max(0, min(1, d_fov))
        d_grid = max(0, min(1, d_grid))
        d_len = max(0, min(1, d_len))
        return d_fov + d_grid + d_len, d_fov, d_grid, d_len

    scored = []
    for r in accepted_175:
        if r["fov_iou"] is None:
            continue
        s, f, g, l = d_score(r)
        scored.append({**r, "d_score": s, "d_fov": f, "d_grid": g, "d_len": l})

    # Buckets: [0,1), [1,2), [2,3]
    buckets = {"d1 [0,1)": [], "d2 [1,2)": [], "d3 [2,3]": []}
    for r in scored:
        if r["d_score"] < 1.0:
            buckets["d1 [0,1)"].append(r)
        elif r["d_score"] < 2.0:
            buckets["d2 [1,2)"].append(r)
        else:
            buckets["d3 [2,3]"].append(r)

    total = len(scored)
    print(f"   total scored: {total:,}")
    for name, lst in buckets.items():
        pct = 100 * len(lst) / max(total, 1)
        if lst:
            mean_l = sum(r["L_opt"] for r in lst) / len(lst)
            mean_demo = sum(r["L_demo"] for r in lst) / len(lst)
            mean_fov = sum(r["fov_iou"] for r in lst) / len(lst)
            mean_grid = sum(r["grid_iou"] for r in lst) / len(lst)
            print(f"   {name:<14}  n={len(lst):>5} ({pct:>5.1f}%)  "
                  f"L_opt={mean_l:.1f}  L_demo={mean_demo:.1f}  "
                  f"FOV={mean_fov:.2f}  grid={mean_grid:.2f}")
        else:
            print(f"   {name:<14}  n=0")

    # Difficulty score distribution
    if scored:
        bins = [i * 0.2 for i in range(int(3.0 / 0.2) + 2)]
        histogram(
            scored, "d_score", bins, palette_by_scene,
            title=f"d_score distribution (rescaled-sum, no weights, LEN_HI=1.75)",
            out_path=OUT / "difficulty_score_distribution.png",
            xlabel="d_score = d_FOV + d_grid + d_len  (each ∈ [0,1])",
            caption=f"n={len(scored)}  ·  buckets at d=1, 2"
        )

    # Per-bucket L_demo distribution (your worry: do d1 pairs have many long ones?)
    print("\n[5] Per-bucket L_demo distribution...")
    for bname, lst in buckets.items():
        if not lst:
            continue
        max_l = max(r["L_demo"] for r in lst)
        min_l = min(r["L_demo"] for r in lst)
        bins = list(range(min_l, max_l + 2))
        # use a per-bucket palette by scene
        histogram(
            lst, "L_demo", bins, palette_by_scene,
            title=f"L_demo within {bname}",
            out_path=OUT / f"diff_bucket_{bname.split()[0]}_lendist.png",
            xlabel="L_demo",
            caption=f"n={len(lst)}  ·  range [{min_l}, {max_l}]"
        )

    print("\nDone. Outputs:")
    for p in [
        "demo_length_distribution_1.75.png",
        "demo_length_distribution_2.0.png",
        "demo_ratio_distribution_1.75.png",
        "demo_ratio_distribution_2.0.png",
        "difficulty_score_distribution.png",
        "diff_bucket_d1_lendist.png",
        "diff_bucket_d2_lendist.png",
        "diff_bucket_d3_lendist.png",
    ]:
        print(f"  {OUT / p}")


if __name__ == "__main__":
    main()
