"""Camera-reloc-style joint (L_demo, FOV-IoU) tier filter.

Both axes split into 3 tiers (33%/33%/33% quantile). Joint tier = both axes
match. Pairs at "off-diagonal" (e.g. easy-FOV but long-len) get dropped.

Outputs:
  /home/user/jingwen/Data/novel_path_demo_viz/joint_tier_heatmap.png
  + chat-friendly summary
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (
    DATASETS, generate_demo, load_fov_cache, load_scene, OUTPUT_DIR, L_OPT_RANGE,
)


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
            out.append({
                "scene_id": sid, "L_demo": res.L_demo, "L_opt": res.L_opt,
                "fov_iou": float(res.fov_iou), "grid_iou": float(res.iou),
            })
    return out


def quantile_thresholds(values: list, q1: float, q2: float):
    s = sorted(values)
    n = len(s)
    return s[int(q1 * n)], s[int(q2 * n)]


def main():
    records = collect()
    print(f"Total ACCEPT pairs: {len(records):,}\n")

    # Length axis: sort ascending → short=easy
    L_thr1, L_thr2 = quantile_thresholds([r["L_demo"] for r in records], 1/3, 2/3)
    print(f"L_demo thresholds: short ≤ {L_thr1}, mid ≤ {L_thr2}, long > {L_thr2}")

    # FOV-IoU axis: sort descending → high=easy. Use 1-FOV ascending instead, same idea.
    # Easy = FOV high; hard = FOV low
    F_thr_hard, F_thr_easy = quantile_thresholds(
        [r["fov_iou"] for r in records], 1/3, 2/3)
    print(f"FOV-IoU thresholds: low ≤ {F_thr_hard:.3f} (hard), "
          f"mid ≤ {F_thr_easy:.3f} (medium), high > {F_thr_easy:.3f} (easy)")
    print()

    # Categorize
    def L_tier(v):  # 0=short(easy), 1=mid, 2=long(hard)
        if v <= L_thr1: return 0
        if v <= L_thr2: return 1
        return 2

    def F_tier(v):  # 0=high(easy), 1=mid, 2=low(hard)
        if v > F_thr_easy: return 0
        if v > F_thr_hard: return 1
        return 2

    # 3x3 grid count
    grid = [[0]*3 for _ in range(3)]   # grid[L_tier][F_tier]
    for r in records:
        grid[L_tier(r["L_demo"])][F_tier(r["fov_iou"])] += 1

    print("3×3 distribution (rows = length tier, cols = FOV tier):")
    print(f"{'':<14} {'F-easy':>10} {'F-mid':>10} {'F-hard':>10}")
    for li, name in enumerate(["L-short", "L-mid", "L-long"]):
        row = grid[li]
        print(f"{name:<14} {row[0]:>10} {row[1]:>10} {row[2]:>10}")
    print()

    # Joint tier:
    # d1 = (L-short, F-easy)
    # d2 = (L-mid, F-mid)
    # d3 = (L-long, F-hard)
    # rest = dropped
    d1_n = grid[0][0]
    d2_n = grid[1][1]
    d3_n = grid[2][2]
    kept = d1_n + d2_n + d3_n
    drop = len(records) - kept
    print(f"Joint diagonal (strict):")
    print(f"  d1 (short × easy):  {d1_n:>5}")
    print(f"  d2 (mid × mid):     {d2_n:>5}")
    print(f"  d3 (long × hard):   {d3_n:>5}")
    print(f"  KEPT total:         {kept:>5} ({100*kept/len(records):.0f}%)")
    print(f"  DROPPED:            {drop:>5} ({100*drop/len(records):.0f}%)")

    # Looser version: allow off-diagonal-by-1
    # d1 = (L_tier <= 0 AND F_tier <= 0) — already strict
    # Looser d1 = (L_tier+F_tier <= 1)
    print(f"\nLoose joint (sum of tiers ≤ N):")
    for max_sum in (0, 1, 2):
        n_d1 = sum(grid[i][j] for i in range(3) for j in range(3)
                   if max(i, j) == 0 and max_sum >= 0 or
                   (i + j <= max_sum and max(i, j) <= 1 and max_sum < 2) or
                   max_sum >= 2 and i + j <= max_sum)
    # Simpler: report 3 schemes
    print("\nScheme 1 — STRICT diagonal:")
    print(f"  d1 = (L0 ∧ F0)   d2 = (L1 ∧ F1)   d3 = (L2 ∧ F2)")
    print(f"  → kept {kept} / {len(records)} ({100*kept/len(records):.0f}%)")

    # Scheme 2: relaxed — d1=corner, d2=center+adjacent, d3=opposite-corner
    s2_d1 = grid[0][0]
    s2_d3 = grid[2][2]
    s2_d2 = sum(grid[i][j] for i in range(3) for j in range(3)
                if (i, j) not in [(0, 0), (2, 2)])
    s2_kept = s2_d1 + s2_d2 + s2_d3
    print("\nScheme 2 — RELAXED (corners→d1/d3, everything else→d2):")
    print(f"  d1 = (L0,F0) corner     {s2_d1:>5}")
    print(f"  d3 = (L2,F2) corner     {s2_d3:>5}")
    print(f"  d2 = everything else    {s2_d2:>5}")
    print(f"  → kept {s2_kept} / {len(records)} (100%) — nothing dropped")

    # Scheme 3: pure length-based 3-tier (no FOV)
    s3_d1 = sum(grid[0])
    s3_d2 = sum(grid[1])
    s3_d3 = sum(grid[2])
    print("\nScheme 3 — PURE LENGTH 3-tier (FOV ignored):")
    print(f"  d1 = L-short            {s3_d1:>5}")
    print(f"  d2 = L-mid              {s3_d2:>5}")
    print(f"  d3 = L-long             {s3_d3:>5}")
    print(f"  → kept all (100%); FOV variance within bucket")

    # Render heatmap
    render_heatmap(grid, L_thr1, L_thr2, F_thr_hard, F_thr_easy,
                   OUTPUT_DIR / "joint_tier_heatmap.png")
    print(f"\nHeatmap: {OUTPUT_DIR / 'joint_tier_heatmap.png'}")


def render_heatmap(grid, L_thr1, L_thr2, F_thr_hard, F_thr_easy, out_path):
    cell = 110
    pad_l, pad_t = 100, 60
    width = pad_l + 3 * cell + 30
    height = pad_t + 3 * cell + 80

    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        font_big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = font_b = font_big = ImageFont.load_default()

    max_v = max(max(row) for row in grid) or 1
    F_labels = ["F-easy\n(FOV high)", "F-mid", "F-hard\n(FOV low)"]
    L_labels = ["L-short\n(L_demo low)", "L-mid", "L-long\n(L_demo high)"]

    draw.text((pad_l, 6),
              "Joint (L_demo, FOV-IoU) 3×3 — quantile 33/33/33 each axis",
              fill=(40, 40, 40), font=font_big)
    draw.text((pad_l, 28),
              f"L_demo: short ≤ {L_thr1} | mid ≤ {L_thr2} | long > {L_thr2}     "
              f"FOV: easy > {F_thr_easy:.2f} | mid > {F_thr_hard:.2f} | hard ≤ {F_thr_hard:.2f}",
              fill=(110, 110, 110), font=font)

    # column headers (FOV tiers)
    for j in range(3):
        x = pad_l + j * cell
        for li, line in enumerate(F_labels[j].split("\n")):
            draw.text((x + 8, pad_t - 36 + li * 14), line, fill=(60, 60, 60), font=font_b)

    # row labels (L tiers)
    for i in range(3):
        y = pad_t + i * cell
        for li, line in enumerate(L_labels[i].split("\n")):
            draw.text((6, y + cell // 2 - 14 + li * 14), line, fill=(60, 60, 60), font=font_b)

    # cells
    for i in range(3):
        for j in range(3):
            v = grid[i][j]
            x = pad_l + j * cell
            y = pad_t + i * cell
            ratio = v / max_v
            # heat color: white → blue
            r = int(255 - 100 * ratio)
            g = int(255 - 80 * ratio)
            b = 255
            color = (r, g, b)
            # diagonal cells highlighted with thick border
            on_diag = (i == j)
            draw.rectangle([x, y, x + cell, y + cell], fill=color,
                           outline=(50, 150, 50) if on_diag else (180, 180, 180),
                           width=4 if on_diag else 1)
            # number in cell
            cx = x + cell // 2
            cy = y + cell // 2
            txt = str(v)
            try:
                tw = font_big.getbbox(txt)[2]
            except AttributeError:
                tw = 30
            draw.text((cx - tw // 2, cy - 10), txt,
                      fill=(20, 20, 20) if ratio < 0.6 else (255, 255, 255),
                      font=font_big)
            if on_diag:
                tier_name = ["d1", "d2", "d3"][i]
                draw.text((x + 6, y + 6), tier_name,
                          fill=(20, 100, 20), font=font_b)

    # caption
    total = sum(sum(row) for row in grid)
    diag = grid[0][0] + grid[1][1] + grid[2][2]
    draw.text((pad_l, pad_t + 3 * cell + 10),
              f"Diagonal (strict joint tier) keeps {diag}/{total} = {100*diag/total:.0f}%",
              fill=(40, 40, 40), font=font_b)
    draw.text((pad_l, pad_t + 3 * cell + 28),
              "Off-diagonal cells = mismatched (e.g. long demo BUT high FOV)",
              fill=(110, 110, 110), font=font)

    img.save(out_path)


if __name__ == "__main__":
    main()
