"""Compare difficulty formulas where length dominates and FOV/grid is a smooth multiplier.

Each formula multiplies raw L_demo by a smooth term involving (1-FOV) [and optionally (1-grid)].
Goal: L_demo monotonically increases d1 → d2 → d3 (i.e. length-monotonic)
      while FOV still has visible effect within each tier.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (
    DATASETS, generate_demo, load_fov_cache, load_scene, OUTPUT_DIR, L_OPT_RANGE,
)

PALETTE = [(52, 152, 219), (231, 76, 60), (46, 204, 113),
           (241, 196, 15), (155, 89, 182), (52, 73, 94)]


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
            res = generate_demo(S, G, scene.walkable, scene.adjacency, scene, sid, fov_cache)
            if res.code != "ACCEPT":
                continue
            out.append({"scene_id": sid, "L_opt": res.L_opt, "L_demo": res.L_demo,
                        "fov_iou": float(res.fov_iou), "grid_iou": float(res.iou)})
    return out


# Formulas to compare. Each takes (L_demo, FOV_iou, grid_iou) → d_score.
FORMULAS = {
    "F1: L_demo · (1 + (1-FOV))": lambda l, f, g: l * (1 + (1 - f)),
    "F2: L_demo / FOV":            lambda l, f, g: l / max(f, 1e-3),
    "F3: L_demo / FOV^2":          lambda l, f, g: l / max(f, 1e-3) ** 2,
    "F4: L_demo · exp(2·(1-FOV))": lambda l, f, g: l * math.exp(2 * (1 - f)),
    "F5: L_demo · (1+(1-FOV)+0.3·(1-grid))": lambda l, f, g: l * (1 + (1 - f) + 0.3 * (1 - g)),
}


def stats(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0: return None
    return {"n": n, "min": s[0], "p25": s[int(0.25 * n)],
            "median": s[n // 2], "p75": s[int(0.75 * n)],
            "max": s[-1], "mean": sum(s) / n}


def main():
    records = collect()
    print(f"Total ACCEPT pairs: {len(records):,}\n")

    print(f"L_demo: range [{min(r['L_demo'] for r in records)}, "
          f"{max(r['L_demo'] for r in records)}], "
          f"mean {sum(r['L_demo'] for r in records) / len(records):.2f}")
    print(f"FOV_iou: range [{min(r['fov_iou'] for r in records):.3f}, "
          f"{max(r['fov_iou'] for r in records):.3f}], "
          f"mean {sum(r['fov_iou'] for r in records) / len(records):.3f}")
    print(f"grid_iou: range [{min(r['grid_iou'] for r in records):.3f}, "
          f"{max(r['grid_iou'] for r in records):.3f}]\n")

    print("=" * 92)
    print(f"{'formula':<40} {'bucket':<5} {'n':>5}  "
          f"{'L_demo (min/p25/med/p75/max/μ)':<28}  {'μ_FOV':>6} {'spread':>8}")
    print("-" * 92)
    for fname, fcalc in FORMULAS.items():
        scores = [(fcalc(r["L_demo"], r["fov_iou"], r["grid_iou"]), i)
                  for i, r in enumerate(records)]
        scores.sort()
        n = len(scores)
        n1, n2 = n // 3, 2 * n // 3
        d1 = [records[i] for _, i in scores[:n1]]
        d2 = [records[i] for _, i in scores[n1:n2]]
        d3 = [records[i] for _, i in scores[n2:]]

        bucket_means_L = []
        for bn, sub in [("d1", d1), ("d2", d2), ("d3", d3)]:
            ldems = [r["L_demo"] for r in sub]
            fovs = [r["fov_iou"] for r in sub]
            s = stats(ldems)
            bucket_means_L.append(s["mean"])
            ldemo_str = f"{s['min']:>2}/{s['p25']:>2}/{s['median']:>2}/{s['p75']:>2}/{s['max']:>2}/{s['mean']:>4.1f}"
            spread_str = ""
            if bn == "d1":
                # print formula name on first row
                print(f"{fname:<40} {bn:<5} {s['n']:>5}  {ldemo_str:<28}  {sum(fovs)/len(fovs):>6.3f}")
            else:
                print(f"{'':<40} {bn:<5} {s['n']:>5}  {ldemo_str:<28}  {sum(fovs)/len(fovs):>6.3f}")
        spread = bucket_means_L[2] - bucket_means_L[0]
        ok = "✓" if bucket_means_L[0] < bucket_means_L[1] < bucket_means_L[2] else "?"
        print(f"{'':<40} {'spread':<5} {'':<5}  {'(d3μ − d1μ)':<28}  {ok:>6} {spread:>8.2f}")
        print()


if __name__ == "__main__":
    main()
