"""Compare 4 difficulty formulas with quantile bucketing + full L_demo statistics.

Each formula: rank ACCEPT pairs by d_score, split into 33%/33%/33% (d1/d2/d3),
per-bucket report L_demo's full distribution (min/p25/median/p75/max + count).

Output:
  /home/user/jingwen/Data/novel_path_demo_viz/difficulty_formula_comparison.png
  + chat-friendly stdout table
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (
    DATASETS, generate_demo, load_fov_cache, load_scene, OUTPUT_DIR, L_OPT_RANGE,
)


def collect_accepts():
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
            if res.code != "ACCEPT":
                continue
            out.append({
                "scene_id": scene_id,
                "L_opt": res.L_opt,
                "L_demo": res.L_demo,
                "grid_iou": float(res.iou),
                "fov_iou": float(res.fov_iou),
            })
    return out


def axes(r):
    """Each axis ∈ [0, 1] with 1 = hardest."""
    d_fov = max(0, min(1, (1.0 - r["fov_iou"]) / 0.3))
    d_grid = max(0, min(1, (0.7 - r["grid_iou"]) / 0.7))
    d_len = max(0, min(1, (r["L_opt"] - 6) / 6))
    return d_fov, d_grid, d_len


FORMULAS = {
    "A) sum equal":      lambda f, g, l: f + g + l,           # range [0, 3]
    "B) FOV only":       lambda f, g, l: f,                    # range [0, 1]
    "C) FOV + 0.3·len":  lambda f, g, l: 0.7 * f + 0.3 * l,    # range [0, 1]
    "D) multiplicative": lambda f, g, l: f * g * l,            # range [0, 1]
}


def quantile_bucket(values: list[float], record_indices: list[int]):
    """Sort by value, split 33/33/33 into d1/d2/d3 (idx_in_records)."""
    sorted_pairs = sorted(zip(values, record_indices))
    n = len(sorted_pairs)
    n1 = n // 3
    n2 = 2 * n // 3
    d1 = [idx for _, idx in sorted_pairs[:n1]]
    d2 = [idx for _, idx in sorted_pairs[n1:n2]]
    d3 = [idx for _, idx in sorted_pairs[n2:]]
    return d1, d2, d3


def stats(records: list[dict], indices: list[int], key: str) -> dict:
    """min/p25/median/p75/max + mean."""
    vals = sorted(records[i][key] for i in indices)
    if not vals:
        return {"n": 0}
    n = len(vals)
    return {
        "n": n,
        "min": vals[0],
        "p25": vals[int(0.25 * n)],
        "median": vals[n // 2],
        "p75": vals[int(0.75 * n)],
        "max": vals[-1],
        "mean": sum(vals) / n,
    }


def render_comparison(records, results_per_formula, out_path):
    """Boxplot-like bars showing L_demo range per bucket per formula."""
    # results_per_formula: dict[name, dict[bucket_name, stats_dict]]
    width, height = 1100, 520
    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    except OSError:
        font = font_b = ImageFont.load_default()

    L_demo_max = max(r["L_demo"] for r in records)
    L_demo_min = min(r["L_demo"] for r in records)
    pad_l, pad_t, pad_b = 80, 50, 50
    plot_w = width - pad_l - 30
    plot_h = height - pad_t - pad_b
    n_formulas = len(FORMULAS)
    row_h = plot_h / n_formulas

    bucket_colors = {"d1": (46, 204, 113), "d2": (241, 196, 15), "d3": (231, 76, 60)}

    draw.text((pad_l, 6), "L_demo per difficulty bucket (quantile 33/33/33) — 4 formulas",
              fill=(40, 40, 40), font=font_b)
    draw.text((pad_l, 26), f"x = L_demo (state-BFS steps)   |   range [{L_demo_min}, {L_demo_max}]   |   "
              f"box=[p25, p75], whiskers=[min, max], dot=median",
              fill=(110, 110, 110), font=font)

    # X axis ticks
    for v in range(L_demo_min, L_demo_max + 1):
        x = pad_l + int(plot_w * (v - L_demo_min) / max(L_demo_max - L_demo_min, 1))
        draw.line([x, pad_t + plot_h, x, pad_t + plot_h + 4], fill=(180, 180, 180))
        if v % 2 == 0:
            draw.text((x - 6, pad_t + plot_h + 6), str(v), fill=(80, 80, 80), font=font)

    for fi, (fname, fres) in enumerate(results_per_formula.items()):
        y_top = pad_t + fi * row_h
        # formula label
        draw.text((6, y_top + row_h / 2 - 6), fname, fill=(40, 40, 40), font=font_b)

        # 3 sub-rows for d1, d2, d3
        sub_h = row_h / 3.5
        for bi, bname in enumerate(["d1", "d2", "d3"]):
            s = fres[bname]
            if s["n"] == 0:
                continue
            sub_y = y_top + 8 + bi * sub_h
            color = bucket_colors[bname]
            # whiskers (min-max)
            x_min = pad_l + int(plot_w * (s["min"] - L_demo_min) / max(L_demo_max - L_demo_min, 1))
            x_max = pad_l + int(plot_w * (s["max"] - L_demo_min) / max(L_demo_max - L_demo_min, 1))
            x_p25 = pad_l + int(plot_w * (s["p25"] - L_demo_min) / max(L_demo_max - L_demo_min, 1))
            x_p75 = pad_l + int(plot_w * (s["p75"] - L_demo_min) / max(L_demo_max - L_demo_min, 1))
            x_med = pad_l + int(plot_w * (s["median"] - L_demo_min) / max(L_demo_max - L_demo_min, 1))

            cy = int(sub_y + sub_h / 2)
            # whiskers line
            draw.line([x_min, cy, x_max, cy], fill=color, width=2)
            draw.line([x_min, cy - 4, x_min, cy + 4], fill=color, width=2)
            draw.line([x_max, cy - 4, x_max, cy + 4], fill=color, width=2)
            # box (p25-p75)
            draw.rectangle([x_p25, cy - 8, x_p75, cy + 8],
                           fill=(*color, 80), outline=color, width=2)
            # median dot
            draw.ellipse([x_med - 4, cy - 4, x_med + 4, cy + 4],
                         fill=(255, 255, 255), outline=color, width=2)
            # label
            draw.text((6, cy - 6),
                      f"  {bname} (n={s['n']}, μ={s['mean']:.1f})",
                      fill=color, font=font)

    img.save(out_path)


def main():
    print("Collecting ACCEPT pairs (LEN_HI=1.75)...")
    records = collect_accepts()
    print(f"  total ACCEPT: {len(records):,}\n")

    results = {}
    for fname, fcalc in FORMULAS.items():
        # compute d_score
        scores = []
        for r in records:
            f, g, l = axes(r)
            scores.append(fcalc(f, g, l))
        d1_idx, d2_idx, d3_idx = quantile_bucket(scores, list(range(len(records))))
        results[fname] = {
            "d1": stats(records, d1_idx, "L_demo"),
            "d2": stats(records, d2_idx, "L_demo"),
            "d3": stats(records, d3_idx, "L_demo"),
            "score_range": (min(scores), max(scores)),
        }

    # Print table
    print(f"{'formula':<22} {'bucket':<5} {'n':>5}  "
          f"{'min':>4} {'p25':>4} {'median':>6} {'p75':>4} {'max':>4} {'mean':>6}")
    print("-" * 78)
    for fname, fres in results.items():
        for bn in ("d1", "d2", "d3"):
            s = fres[bn]
            print(f"{fname:<22} {bn:<5} {s['n']:>5}  "
                  f"{s['min']:>4} {s['p25']:>4} {s['median']:>6} "
                  f"{s['p75']:>4} {s['max']:>4} {s['mean']:>6.1f}")
        print()

    # Render comparison
    out_path = OUTPUT_DIR / "difficulty_formula_comparison.png"
    render_comparison(records, results, out_path)
    print(f"PNG: {out_path}")

    # Quick "monotonicity score": want d1 mean L < d2 mean L < d3 mean L
    print("\nMonotonicity check (L_demo mean per bucket should increase d1→d2→d3):")
    for fname, fres in results.items():
        m1, m2, m3 = fres["d1"]["mean"], fres["d2"]["mean"], fres["d3"]["mean"]
        ok = "✓" if m1 <= m2 <= m3 else "✗"
        print(f"  {fname:<22} d1={m1:.1f}, d2={m2:.1f}, d3={m3:.1f}   {ok}   spread={m3-m1:.1f}")


if __name__ == "__main__":
    main()
