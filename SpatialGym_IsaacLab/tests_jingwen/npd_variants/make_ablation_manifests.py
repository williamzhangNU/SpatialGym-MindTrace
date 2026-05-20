"""Build pinned 2-scene mini-manifests for the NPD text-only ablation.

For each dataset, picks the first N scenes whose ``difficulty_counts`` has
d1>0 AND d2>0 AND d3>0 — so the *same* scenes are usable at every difficulty
and the d1/d2/d3 runs do not drift to different scene selections.

The mini-manifest is written **next to** the source manifest: entry paths
(``usd`` / ``walkable_cells`` / ``pairs`` / ``visibility``) are relative to the
manifest directory, so the location must match.

Experimental — lives under ``tests_jingwen/``, never shipped.

Usage:
    python make_ablation_manifests.py --manifest-dir <dir holding manifest_npd_*.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DATASETS = ("interioragent", "internscenes-gen", "scenesmith")


def pick_all_tier_scenes(scenes: list[dict], n: int) -> list[dict]:
    """First ``n`` scenes with pairs at all three difficulty tiers."""
    out: list[dict] = []
    for s in scenes:
        dc = s.get("difficulty_counts", {})
        if dc.get("d1", 0) > 0 and dc.get("d2", 0) > 0 and dc.get("d3", 0) > 0:
            out.append(s)
        if len(out) == n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest-dir", type=Path, required=True,
        help="Directory holding manifest_npd_<dataset>.json files.",
    )
    ap.add_argument("--n-scenes", type=int, default=2)
    args = ap.parse_args()

    mdir = args.manifest_dir.resolve()
    for ds in DATASETS:
        src = mdir / f"manifest_npd_{ds}.json"
        if not src.exists():
            print(f"  SKIP {ds}: {src} not found")
            continue
        manifest = json.loads(src.read_text())
        scenes = manifest.get("scenes", [])
        picked = pick_all_tier_scenes(scenes, args.n_scenes)
        if len(picked) < args.n_scenes:
            print(f"  WARN {ds}: only {len(picked)} all-tier scenes found "
                  f"(wanted {args.n_scenes})")
        if not picked:
            continue
        out = src.with_name(f"manifest_npd_{ds}_ablation.json")
        out.write_text(json.dumps({"scenes": picked}, indent=2))
        ids = ", ".join(s.get("id", "?") for s in picked)
        print(f"  {ds}: {len(picked)} scenes [{ids}] -> {out.name}")


if __name__ == "__main__":
    main()
