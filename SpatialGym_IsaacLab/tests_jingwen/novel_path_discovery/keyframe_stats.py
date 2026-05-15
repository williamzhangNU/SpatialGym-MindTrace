"""Keyframe-count statistics per method per scene.

For every (S, G) pair with L_opt ∈ [6, 12] in each demo-compare scene, run all
4 demo-generation methods; for each ACCEPT result, extract keyframes
(consecutive move_forwards merged with cap=3 — matches what the agent sees at
turn 0) and count. Aggregates per (scene, method): n_accept, mean K, [min, max].

Run:
    python3 keyframe_stats.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from visualize_demo_paths import (   # noqa: E402
    DATASETS, L_OPT_RANGE, load_scene, load_fov_cache, SceneData,
)
from compare_methods import (   # noqa: E402
    generate_barrier_with_len_hi, generate_demo_waypoint,
    generate_demo_2waypoint, generate_demo_costshape,
)

CAP = 3   # matches MAX_CONSECUTIVE_FORWARDS in compare_methods.py + agent prompt


def count_keyframes(state_path: list, cap: int = CAP) -> int:
    """Number of keyframes after merging consecutive same-yaw move_forwards with cap."""
    if not state_path:
        return 0
    keyframes = [(state_path[0], "")]  # (state, last_action_str)
    for i in range(1, len(state_path)):
        prev, cur = state_path[i - 1], state_path[i]
        if cur[2] == prev[2]:   # same yaw → forward
            last_state, last_action = keyframes[-1]
            if last_action.startswith("move_forward") and last_state[2] == cur[2]:
                cnt = int(last_action.split()[-1])
                if cnt < cap:
                    keyframes[-1] = (cur, f"move_forward {cnt + 1}")
                    continue
            keyframes.append((cur, "move_forward 1"))
        else:
            keyframes.append((cur, "turn"))
    return len(keyframes)


METHODS = [
    ("barrier",     lambda S, G, sc, sid, cache: generate_barrier_with_len_hi(
        S, G, sc.walkable, sc.adjacency, sc, sid, cache, 1.75)),
    ("waypoint_k1", lambda S, G, sc, sid, cache: generate_demo_waypoint(
        S, G, sc.walkable, sc.adjacency, sc, sid, cache, len_hi=1.75)),
    ("waypoint_k2", lambda S, G, sc, sid, cache: generate_demo_2waypoint(
        S, G, sc.walkable, sc.adjacency, sc, sid, cache, len_hi=1.75)),
    ("cost_shape",  lambda S, G, sc, sid, cache: generate_demo_costshape(
        S, G, sc.walkable, sc.adjacency, sc, sid, cache, len_hi=1.75)),
]


def main():
    t_start = time.time()
    # rows[scene_id][method_id] = list of keyframe counts (one per ACCEPT pair)
    rows: dict[str, dict[str, list[int]]] = {}

    for dataset, scene_label, scene_dir_str in DATASETS:
        scene_dir = Path(scene_dir_str)
        if not scene_dir.exists():
            continue
        scene_id = f"{dataset}__{scene_label}"
        scene = load_scene(scene_dir)
        fov_cache = load_fov_cache(scene_id)

        eligible = [p for p in scene.pairs
                    if L_OPT_RANGE[0] <= p["len"] <= L_OPT_RANGE[1]]
        print(f"\n=== {scene_id}: {len(eligible):,} eligible pairs ===")

        rows[scene_id] = {m: [] for m, _ in METHODS}
        t0 = time.time()
        for j, p in enumerate(eligible):
            S = tuple(p["init"]); G = tuple(p["goal"])
            for method_id, fn in METHODS:
                res = fn(S, G, scene, scene_id, fov_cache)
                if res.code == "ACCEPT":
                    rows[scene_id][method_id].append(
                        count_keyframes(res.demo_path, cap=CAP))
            if (j + 1) % 500 == 0:
                el = time.time() - t0
                rate = (j + 1) / el
                print(f"  ... {j + 1}/{len(eligible)} ({el:.1f}s, {rate:.0f} pairs/s)")
        print(f"  done {len(eligible)} pairs in {time.time() - t0:.1f}s")

    # ── Tables ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("Keyframe-count stats per (scene, method)  — keyframes = # frames the agent sees at turn 0")
    print("=" * 78)
    print(f"{'Scene':<28} {'method':<12} {'n':>6} {'mean K':>8} {'min':>4} {'max':>4}")
    print("-" * 78)
    for scene_id, methods_stats in rows.items():
        for method_id, _ in METHODS:
            ks = methods_stats[method_id]
            n = len(ks)
            if n == 0:
                print(f"{scene_id:<28} {method_id:<12} {0:>6} {'—':>8} {'—':>4} {'—':>4}")
            else:
                mean_k = sum(ks) / n
                print(f"{scene_id:<28} {method_id:<12} {n:>6,} {mean_k:>8.1f} "
                      f"{min(ks):>4} {max(ks):>4}")
        print("-" * 78)

    # Per-method overall
    print("\n" + "=" * 78)
    print("Overall (pooled across scenes)")
    print("=" * 78)
    print(f"{'method':<12} {'n_total':>9} {'mean K':>8} {'min':>4} {'max':>4}")
    for method_id, _ in METHODS:
        all_ks = [k for sid in rows for k in rows[sid][method_id]]
        n = len(all_ks)
        if n == 0:
            print(f"{method_id:<12} {0:>9} {'—':>8} {'—':>4} {'—':>4}")
        else:
            print(f"{method_id:<12} {n:>9,} {sum(all_ks)/n:>8.1f} "
                  f"{min(all_ks):>4} {max(all_ks):>4}")

    print(f"\nTotal time: {time.time() - t_start:.1f}s")

    # Slide-format table (compact, one row per scene per method)
    print("\nMarkdown table for slide:")
    print(f"| Scene | method | n | mean K | range |")
    print(f"|---|---|---:|---:|:---:|")
    for scene_id, methods_stats in rows.items():
        short_id = scene_id.split("__")[1]
        for method_id, _ in METHODS:
            ks = methods_stats[method_id]
            if not ks:
                print(f"| {short_id} | {method_id} | 0 | — | — |")
            else:
                print(f"| {short_id} | {method_id} | {len(ks):,} | "
                      f"{sum(ks)/len(ks):.1f} | [{min(ks)}, {max(ks)}] |")


if __name__ == "__main__":
    main()
