"""S/G state-state FOV-IoU analysis.

For every eligible pair (L_opt ∈ [6, 12]) in all 13 test_subset scenes:
  state_iou = overlap[(S, G)] / (W_sums[S] + W_sums[G] - overlap)

Outputs:
  /home/user/jingwen/Data/sg_iou_analysis/distribution.png  — full histogram
  /home/user/jingwen/Data/sg_iou_analysis/sg_iou_records.json — per-pair records (for downstream render script)
  + chat summary
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA_ROOT = Path("/home/user/jingwen/Data/test_subset")
OUT_DIR = Path("/home/user/jingwen/Data/sg_iou_analysis")
L_OPT_RANGE = (6, 12)

# All 13 scenes (dataset, label, abs_path)
SCENES = [
    ("interioragent", "kujiale_0003", DATA_ROOT / "interioragent/kujiale_0003"),
    ("interioragent", "kujiale_0035", DATA_ROOT / "interioragent/kujiale_0035"),
    ("internscenes-gen", "10038_bedroom", DATA_ROOT / "internscenes-gen/bedroom/10038"),
    ("internscenes-gen", "12211_bedroom", DATA_ROOT / "internscenes-gen/bedroom/12211"),
    ("internscenes-gen", "12277_bedroom", DATA_ROOT / "internscenes-gen/bedroom/12277"),
    ("internscenes-gen", "12002_diningroom", DATA_ROOT / "internscenes-gen/diningroom/12002"),
    ("internscenes-gen", "6007_livingroom", DATA_ROOT / "internscenes-gen/livingroom/6007"),
    ("internscenes-gen", "6421_livingroom", DATA_ROOT / "internscenes-gen/livingroom/6421"),
    ("internscenes-gen", "7209_livingroom", DATA_ROOT / "internscenes-gen/livingroom/7209"),
    ("scenesmith", "scene_047_house", DATA_ROOT / "scenesmith/house/scene_047"),
    ("scenesmith", "scene_099_house", DATA_ROOT / "scenesmith/house/scene_099"),
    ("scenesmith", "scene_081_room", DATA_ROOT / "scenesmith/room/scene_081"),
    ("scenesmith", "scene_120_room", DATA_ROOT / "scenesmith/room/scene_120"),
]


def compute_sg_iou_for_scene(scene_dir: Path) -> tuple[list[dict], dict]:
    """Return list of pair records + scene meta."""
    with open(scene_dir / "visibility.json") as f:
        vis = json.load(f)
    with open(scene_dir / "difficulty_scores.json") as f:
        diff = json.load(f)

    states: list[tuple[int, int, int]] = [tuple(s) for s in vis["states"]]
    state_to_idx = {s: i for i, s in enumerate(states)}
    W_sums = vis["W_sums"]
    overlap = vis["overlap"]   # dict[str "i,j" → float]

    records = []
    for p in diff.get("pairs", []):
        if not (L_OPT_RANGE[0] <= p["len"] <= L_OPT_RANGE[1]):
            continue
        S = tuple(p["init"])
        G = tuple(p["goal"])
        Si = state_to_idx.get(S)
        Gi = state_to_idx.get(G)
        if Si is None or Gi is None:
            continue  # state missing from visibility (shouldn't happen)
        if Si == Gi:
            iou = 1.0
        else:
            key = f"{min(Si, Gi)},{max(Si, Gi)}"
            inter = overlap.get(key, 0.0)
            union = W_sums[Si] + W_sums[Gi] - inter
            iou = inter / union if union > 1e-9 else 0.0
        records.append({
            "S": list(S), "G": list(G),
            "S_idx": Si, "G_idx": Gi,
            "L_opt": p["len"], "tier": p.get("tier"),
            "iou": iou,
        })
    return records, {"n_states": len(states)}


def render_histogram(per_scene: dict[str, list[float]], out_path: Path) -> None:
    width, height = 1000, 380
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

    palette = [
        (52, 152, 219), (231, 76, 60), (46, 204, 113),
        (241, 196, 15), (155, 89, 182), (52, 73, 94),
        (26, 188, 156), (230, 126, 34), (149, 165, 166),
        (192, 57, 43), (44, 62, 80), (39, 174, 96),
        (211, 84, 0),
    ]
    palette_by_scene = {sid: palette[i % len(palette)]
                         for i, sid in enumerate(sorted(per_scene))}

    n_bins = 20
    bin_edges = [i / n_bins for i in range(n_bins + 1)]
    counts = {sid: [0] * n_bins for sid in per_scene}
    for sid, vals in per_scene.items():
        for v in vals:
            b = min(int(v * n_bins), n_bins - 1)
            counts[sid][b] += 1
    total_per_bin = [sum(counts[sid][b] for sid in counts) for b in range(n_bins)]
    max_count = max(total_per_bin) if total_per_bin else 1

    # Y-axis ticks
    for ti in range(5):
        y = pad_t + plot_h - int(plot_h * ti / 4)
        v = max_count * ti / 4
        draw.line([pad_l - 4, y, pad_l + plot_w, y], fill=(220, 220, 220))
        draw.text((6, y - 6), f"{int(v)}", fill=(80, 80, 80), font=font)

    bar_w = plot_w / n_bins
    for b in range(n_bins):
        x0 = pad_l + b * bar_w
        cum = 0
        for ci, sid in enumerate(sorted(per_scene)):
            c = counts[sid][b]
            if c == 0:
                continue
            h_pix = int(plot_h * c / max(max_count, 1))
            y0 = pad_t + plot_h - int(plot_h * cum / max(max_count, 1)) - h_pix
            y1 = pad_t + plot_h - int(plot_h * cum / max(max_count, 1))
            draw.rectangle([x0 + 1, y0, x0 + bar_w - 1, y1],
                           fill=palette_by_scene[sid])
            cum += c

    # X-axis ticks
    for ti in range(0, n_bins + 1, 2):
        x = pad_l + int(plot_w * ti / n_bins)
        draw.line([x, pad_t + plot_h, x, pad_t + plot_h + 4], fill=(120, 120, 120))
        draw.text((x - 12, pad_t + plot_h + 6), f"{ti / n_bins:.2f}",
                  fill=(80, 80, 80), font=font)
    draw.text((pad_l + plot_w // 2 - 30, pad_t + plot_h + 22),
              "state-state FOV-IoU(S, G)", fill=(80, 80, 80), font=font)

    n_total = sum(len(v) for v in per_scene.values())
    all_vals = [v for vs in per_scene.values() for v in vs]
    avg = sum(all_vals) / max(len(all_vals), 1)
    sorted_v = sorted(all_vals)
    med = sorted_v[len(sorted_v) // 2] if sorted_v else 0
    p25 = sorted_v[len(sorted_v) // 4] if sorted_v else 0
    p75 = sorted_v[3 * len(sorted_v) // 4] if sorted_v else 0
    draw.text((pad_l, 6),
              "S/G state-state FOV-IoU — distribution across 13 scenes",
              fill=(40, 40, 40), font=font_b)
    draw.text((pad_l, 26),
              f"n={n_total} eligible (L_opt ∈ [6, 12]) pairs  ·  "
              f"mean={avg:.3f}  ·  p25={p25:.3f}  ·  median={med:.3f}  ·  p75={p75:.3f}",
              fill=(110, 110, 110), font=font)

    # Legend
    lx = pad_l + plot_w - 240
    ly = pad_t + 6
    sorted_scenes = sorted(per_scene)
    n_legend = min(len(sorted_scenes), 13)
    for ci, sid in enumerate(sorted_scenes[:n_legend]):
        n = len(per_scene[sid])
        if n == 0:
            continue
        mu = sum(per_scene[sid]) / n
        draw.rectangle([lx, ly, lx + 10, ly + 10], fill=palette_by_scene[sid])
        label = sid.split("__")[-1]
        if len(label) > 18:
            label = label[:18]
        draw.text((lx + 14, ly - 1), f"{label} (n={n}, μ={mu:.2f})",
                  fill=(60, 60, 60), font=font)
        ly += 13

    img.save(out_path)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    per_scene_iou: dict[str, list[float]] = {}

    print("Computing S/G IoU per scene...")
    print(f"{'scene_id':<32} {'n_eligible':>12} {'μ_iou':>8} {'p25':>6} {'med':>6} {'p75':>6} {'max':>6}")
    print("-" * 80)
    for dataset, label, scene_dir in SCENES:
        scene_id = f"{dataset}__{label}"
        if not scene_dir.exists():
            print(f"{scene_id:<32}  MISSING")
            continue
        records, meta = compute_sg_iou_for_scene(scene_dir)
        for r in records:
            r["scene_id"] = scene_id
            r["dataset"] = dataset
            r["scene_dir"] = str(scene_dir)
        all_records.extend(records)

        ious = [r["iou"] for r in records]
        per_scene_iou[scene_id] = ious
        if ious:
            s = sorted(ious)
            print(f"{scene_id:<32} {len(ious):>12,} "
                  f"{sum(ious)/len(ious):>8.3f} "
                  f"{s[len(s)//4]:>6.3f} {s[len(s)//2]:>6.3f} "
                  f"{s[3*len(s)//4]:>6.3f} {s[-1]:>6.3f}")
        else:
            print(f"{scene_id:<32} {0:>12} (no eligible pairs)")

    # Overall
    print("-" * 80)
    all_ious = [r["iou"] for r in all_records]
    if all_ious:
        s = sorted(all_ious)
        print(f"{'TOTAL':<32} {len(all_ious):>12,} "
              f"{sum(all_ious)/len(all_ious):>8.3f} "
              f"{s[len(s)//4]:>6.3f} {s[len(s)//2]:>6.3f} "
              f"{s[3*len(s)//4]:>6.3f} {s[-1]:>6.3f}")

    # Threshold scan
    print("\nThreshold scan (drop pairs above):")
    print(f"  {'threshold':<10} {'drop_n':>8} {'drop_%':>8} {'kept':>8}")
    for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7):
        drop = sum(1 for r in all_records if r["iou"] > t)
        kept = len(all_records) - drop
        print(f"  {t:<10.2f} {drop:>8,} {100*drop/max(len(all_records),1):>7.1f}% {kept:>8,}")

    # Histogram
    render_histogram(per_scene_iou, OUT_DIR / "distribution.png")
    print(f"\nHistogram: {OUT_DIR / 'distribution.png'}")

    # Save records JSON for downstream renders
    (OUT_DIR / "sg_iou_records.json").write_text(json.dumps(all_records, indent=1))
    print(f"Records: {OUT_DIR / 'sg_iou_records.json'} ({len(all_records):,} pairs)")


if __name__ == "__main__":
    main()
