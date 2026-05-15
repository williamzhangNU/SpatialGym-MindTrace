"""Compute keyframe-count distribution across all 6 viz scenes' ACCEPT pairs.

Uses the same extract_keyframes(cap=3) logic as render_demo_simulation.py.
Outputs a stacked-by-scene PNG histogram + adds a section to index.html.

Run:
    /root/miniconda3/envs/spatial_gym/bin/python \\
        /home/user/jingwen/SpatialGym/SpatialGym_IsaacLab/tests_jingwen/novel_path_discovery/compute_keyframe_distribution.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (
    DATASETS, generate_demo, load_fov_cache, load_scene, OUTPUT_DIR, L_OPT_RANGE,
)

KEYFRAME_CAP = 3


def extract_keyframes(state_path, cap: int = KEYFRAME_CAP):
    """Same logic as render_demo_simulation.py — used here only to count K."""
    if not state_path:
        return []
    keyframes = [(state_path[0], "Start state", "")]
    for i in range(1, len(state_path)):
        prev = state_path[i - 1]
        cur = state_path[i]
        if cur[2] == prev[2]:
            last_state, last_lbl, last_action = keyframes[-1]
            if last_action.startswith("move_forward") and last_state[2] == cur[2]:
                cnt = int(last_action.split()[-1])
                if cnt < cap:
                    keyframes[-1] = (cur, f"after move_forward {cnt + 1}",
                                     f"move_forward {cnt + 1}")
                    continue
            keyframes.append((cur, "after move_forward 1", "move_forward 1"))
        else:
            yaw_diff = (cur[2] - prev[2]) % 4
            tname = {1: "turn_left", 3: "turn_right", 2: "turn_back"}[yaw_diff]
            keyframes.append((cur, f"after {tname}", tname))
    return keyframes


def collect_keyframe_counts():
    """Per-scene list of K values (number of keyframes) for every ACCEPT pair."""
    out: dict[str, list[int]] = {}
    for dataset, scene_label, scene_dir_str in DATASETS:
        scene_dir = Path(scene_dir_str)
        if not scene_dir.exists():
            continue
        scene_id = f"{dataset}__{scene_label}"
        scene = load_scene(scene_dir)
        fov_cache = load_fov_cache(scene_id)
        ks: list[int] = []
        for p in scene.pairs:
            if not (L_OPT_RANGE[0] <= p["len"] <= L_OPT_RANGE[1]):
                continue
            S = tuple(p["init"])
            G = tuple(p["goal"])
            res = generate_demo(S, G, scene.walkable, scene.adjacency, scene, scene_id, fov_cache)
            if res.code != "ACCEPT":
                continue
            kfs = extract_keyframes(res.demo_path, cap=KEYFRAME_CAP)
            ks.append(len(kfs))
        out[scene_id] = ks
        if ks:
            print(f"{scene_id}: n={len(ks)}, K mean={sum(ks)/len(ks):.1f}, "
                  f"range=[{min(ks)}, {max(ks)}]")
    return out


def render_histogram(per_scene: dict, out_path: Path):
    if not per_scene:
        return
    palette = [(52, 152, 219), (231, 76, 60), (46, 204, 113), (241, 196, 15),
               (155, 89, 182), (52, 73, 94)]
    width, height = 900, 360
    pad_l, pad_b, pad_t, pad_r = 60, 40, 30, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_b - pad_t

    img = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except OSError:
        font = font_b = ImageFont.load_default()

    all_ks = [k for ks in per_scene.values() for k in ks]
    if not all_ks:
        return
    k_min, k_max = min(all_ks), max(all_ks)
    bins = list(range(k_min, k_max + 2))  # one bin per integer K
    n_bins = len(bins) - 1

    counts = {sid: [0] * n_bins for sid in per_scene}
    for sid, ks in per_scene.items():
        for k in ks:
            b = k - k_min
            counts[sid][b] += 1
    total_per_bin = [sum(counts[sid][b] for sid in counts) for b in range(n_bins)]
    max_count = max(total_per_bin) if total_per_bin else 1

    # Y axis ticks
    for ti in range(5):
        y_val = max_count * ti / 4
        y = pad_t + plot_h - int(plot_h * ti / 4)
        draw.line([pad_l - 4, y, pad_l + plot_w, y], fill=(220, 220, 220))
        draw.text((6, y - 6), f"{int(y_val)}", fill=(80, 80, 80), font=font)

    # Stacked bars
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
                           fill=palette[ci % len(palette)])
            cum += c

    # X axis ticks (every integer K value)
    for b in range(n_bins):
        x = pad_l + int(plot_w * (b + 0.5) / n_bins)
        draw.text((x - 5, pad_t + plot_h + 6), f"{bins[b]}",
                  fill=(80, 80, 80), font=font)

    # Title + legend
    draw.text((pad_l, 6),
              f"Demo keyframe count K (cap=3) — {len(all_ks)} ACCEPT pairs",
              fill=(40, 40, 40), font=font_b)
    lx = pad_l + plot_w - 240
    ly = pad_t + 6
    for ci, sid in enumerate(sorted(per_scene)):
        n = len(per_scene[sid])
        if n == 0:
            continue
        mean_v = sum(per_scene[sid]) / n
        draw.rectangle([lx, ly, lx + 10, ly + 10],
                       fill=palette[ci % len(palette)])
        label = f"{sid.split('__')[-1]} (n={n}, μ={mean_v:.1f})"
        draw.text((lx + 14, ly - 1), label, fill=(60, 60, 60), font=font)
        ly += 13

    img.save(out_path)


def patch_html(per_scene: dict, hist_path: Path):
    """Insert a 'Keyframe count distribution' section right after the FOV-IoU section."""
    html_path = OUTPUT_DIR / "index.html"
    html = html_path.read_text(encoding="utf-8")

    all_ks = [k for ks in per_scene.values() for k in ks]
    if not all_ks:
        return
    sorted_ks = sorted(all_ks)
    med = sorted_ks[len(sorted_ks) // 2]
    n_total = len(all_ks)
    block = (
        f'<div class="section">\n'
        f'<h2>Demo keyframe count K — distribution (cap=3 for consecutive forwards)</h2>\n'
        f'<div class="codes">n={n_total} ACCEPT pairs &nbsp;·&nbsp; '
        f'mean={sum(all_ks) / n_total:.1f} &nbsp;·&nbsp; median={med} &nbsp;·&nbsp; '
        f'min={min(all_ks)} &nbsp;·&nbsp; max={max(all_ks)}</div>\n'
        f'<img src="{hist_path.name}">\n'
        f'<div class="codes">'
        f'K = number of frames the agent receives at turn 0. Computed by merging '
        f'consecutive forwards into chunks of ≤3 (turns always separate).'
        f'</div></div>\n'
    )
    # insert before the per-scene sections (right after FOV-IoU section)
    marker = '<div class="section"><h2>Overall reject-code distribution'
    if marker in html:
        html = html.replace(marker, block + marker)
        html_path.write_text(html, encoding="utf-8")
        print(f"[patch] inserted keyframe distribution into {html_path}")
    else:
        print(f"[WARN] could not find marker in index.html; appending fallback")
        html_path.write_text(html.replace('</body>', block + '</body>'), encoding="utf-8")


def main():
    per_scene = collect_keyframe_counts()
    hist_path = OUTPUT_DIR / "keyframe_count_distribution.png"
    render_histogram(per_scene, hist_path)
    patch_html(per_scene, hist_path)
    print(f"\nDONE. {hist_path}")
    print(f"URL:  http://localhost:8889/jingwen/Data/novel_path_demo_viz/index.html")


if __name__ == "__main__":
    main()
