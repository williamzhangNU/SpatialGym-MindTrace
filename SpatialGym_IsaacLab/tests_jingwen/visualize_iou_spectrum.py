"""Visualize the weighted-FOV-IoU metric by rendering state pairs across the
IoU spectrum for a single scene.

Samples ~13 state pairs (covering IoU buckets from 1.0 down to near-0),
renders each unique state's RGB view via the CameraRelocalizationEnv, and
writes a standalone ``<out_dir>/<dataset>_<scene>.html`` with pairs sorted
by IoU descending. Pure sanity check — no VLM, no eval loop.

Usage (per scene, because lighting presets don't mix):
    python tests_jingwen/visualize_iou_spectrum.py \\
        --dataset interioragent --scene-id kujiale_0003 \\
        --manifest /home/user/jingwen/Data/manifest_test_ia.json

The companion ``visualize_iou_spectrum.sh`` loops over 3 target scenes and
builds a top-level ``index.html`` linking all three per-scene pages.
"""

from __future__ import annotations

# ---- CLI args (before AppLauncher) ----
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True,
                    choices=["interioragent", "internscenes-gen", "scenesmith"])
parser.add_argument("--scene-id", required=True,
                    help="Scene id as it appears in the manifest (e.g. kujiale_0003).")
parser.add_argument("--manifest", type=Path, required=True,
                    help="Full manifest JSON path for the scene's dataset.")
parser.add_argument("--pairs-per-bucket", type=int, default=3)
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/iou_sanity"))
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True  # TiledCamera needs this

app_launcher = AppLauncher(vars(args))
simulation_app = app_launcher.app


# ---- Post-AppLauncher imports ----
import html
import json
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image

import spatial_gym.environmental  # noqa: F401  — triggers gym.register()
from spatial_gym.environmental.camera_relocalization.camera_relocalization_env import (
    CameraRelocalizationEnv,
)
from spatial_gym.environmental.camera_relocalization.camera_relocalization_env_cfg import (
    CameraRelocalizationEnvCfg,
)


# IoU buckets (lo, hi) — the 1.0 sanity pair is added separately.
_BUCKETS: tuple[tuple[float, float], ...] = (
    (0.6, 0.95),
    (0.3, 0.6),
    (0.1, 0.3),
    (0.0, 0.1),
)


@dataclass
class PairSpec:
    """One rendered state pair with its IoU and PNG paths."""

    a_state: tuple[int, int, int]
    b_state: tuple[int, int, int]
    iou: float
    img_a_rel: str
    img_b_rel: str


def build_one_scene_manifest(src_manifest: Path, scene_id: str) -> Path:
    """Write a 1-scene manifest to ``/tmp`` with USD rewritten to an absolute path.

    The env resolves ``entry["usd"]`` relative to the manifest's parent dir;
    since we write the tmp manifest under ``/tmp``, we must rewrite the USD
    path to absolute (derived from the source manifest's dir) so the env
    can still find the scene file.
    """
    src_dir = src_manifest.parent
    data = json.loads(src_manifest.read_text())
    target = None
    for e in data["scenes"]:
        if e["id"] == scene_id:
            target = dict(e)
            usd = Path(target["usd"])
            if not usd.is_absolute():
                usd = (src_dir / usd).resolve()
            target["usd"] = str(usd)
            break
    if target is None:
        raise SystemExit(f"scene {scene_id!r} not found in {src_manifest}")
    tmp = Path(f"/tmp/manifest_iou_{scene_id}.json")
    tmp.write_text(json.dumps({"scenes": [target]}, indent=2))
    return tmp


def sample_pairs(
    visibility,
    pairs_per_bucket: int,
    rng: random.Random,
) -> list[tuple[tuple[int, int, int], tuple[int, int, int], float]]:
    """Sample pairs across IoU buckets from a loaded ``VisibilityData``.

    Returns ``[(state_a, state_b, iou), ...]`` sorted by IoU descending.
    Always includes one ``(same_state, same_state)`` sanity pair at IoU = 1.0.
    """
    states = list(visibility.state_to_idx.keys())
    n = len(states)
    buckets: dict[tuple[float, float], list] = {b: [] for b in _BUCKETS}

    # Random sampling: try up to 10_000 random pairs (ignoring duplicates).
    attempts = min(10_000, n * (n - 1) // 2)
    want_per_bucket = pairs_per_bucket * 3   # over-collect for good spread
    for _ in range(attempts):
        ia, ib = rng.randint(0, n - 1), rng.randint(0, n - 1)
        if ia == ib:
            continue
        sa, sb = states[ia], states[ib]
        iou = visibility.weighted_iou(sa, sb)
        for lo, hi in _BUCKETS:
            if lo <= iou < hi and len(buckets[(lo, hi)]) < want_per_bucket:
                buckets[(lo, hi)].append((sa, sb, iou))
                break
        # Early exit when every bucket has enough
        if all(len(v) >= want_per_bucket for v in buckets.values()):
            break

    out: list = [(states[0], states[0], 1.0)]   # sanity pair
    for b in _BUCKETS:
        cands = buckets[b]
        rng.shuffle(cands)
        out.extend(cands[:pairs_per_bucket])
    out.sort(key=lambda x: -x[2])
    return out


def render_state(env, ix: int, iy: int, yaw: int) -> np.ndarray:
    """Set env pose to ``(ix, iy, yaw)``, sync + render, return RGB ``(H, W, 3)``."""
    env._pos_idx[0, 0] = ix
    env._pos_idx[0, 1] = iy
    env._yaw_idx[0] = yaw
    env._write_camera_poses()
    env._sync_and_render()
    rgb = env.scene["camera"].data.output["rgb"][0, ..., :3]
    return rgb.detach().cpu().numpy().astype(np.uint8)


def write_html(
    out_path: Path,
    dataset: str,
    scene_id: str,
    specs: list[PairSpec],
) -> None:
    """Write a standalone HTML page listing pairs sorted by IoU."""
    rows = []
    for spec in specs:
        rows.append(f"""
<div class="pair">
  <div class="meta">IoU: <b>{spec.iou:.4f}</b>
    &nbsp;|&nbsp; A = ({spec.a_state[0]}, {spec.a_state[1]}, yaw {spec.a_state[2]})
    &nbsp;|&nbsp; B = ({spec.b_state[0]}, {spec.b_state[1]}, yaw {spec.b_state[2]})
  </div>
  <div class="imgs">
    <figure><img src="{spec.img_a_rel}"><figcaption>state A</figcaption></figure>
    <figure><img src="{spec.img_b_rel}"><figcaption>state B</figcaption></figure>
  </div>
</div>""")

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>IoU spectrum — {html.escape(dataset)} / {html.escape(scene_id)}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#f0f0f0;color:#222;font-family:system-ui,sans-serif;font-size:14px;padding:0 0 60px}}
.header{{background:#1a1a2e;color:#eee;padding:18px 30px;margin-bottom:16px}}
.header h1{{font-size:18px}}
.header .sub{{font-size:12px;color:#aaa;margin-top:4px}}
main{{padding:0 24px}}
.pair{{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px 14px;margin-bottom:8px}}
.meta{{font-size:12px;font-family:ui-monospace,monospace;color:#555;margin-bottom:8px}}
.meta b{{color:#1a1a2e;font-size:14px}}
.imgs{{display:flex;gap:12px}}
figure{{font-size:11px;color:#666}}
img{{height:200px;border-radius:4px;border:1px solid #bbb;display:block;margin-bottom:3px}}
</style></head><body>
<div class="header">
  <h1>Weighted-FOV-IoU sanity check — {html.escape(dataset)} / {html.escape(scene_id)}</h1>
  <div class="sub">{len(specs)} pairs sampled across IoU buckets; sorted by IoU descending.
    High IoU should look visually similar, low IoU should look different.</div>
</div>
<main>{"".join(rows)}</main>
</body></html>
"""
    out_path.write_text(page)


def main() -> None:
    rng = random.Random(args.seed + hash(args.scene_id) & 0xFFFFFFFF)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(exist_ok=True)

    # 1. Mini manifest + env
    tmp_manifest = build_one_scene_manifest(args.manifest, args.scene_id)

    cfg = CameraRelocalizationEnvCfg()
    cfg.manifest = str(tmp_manifest)
    cfg.num_variations = 1
    cfg.num_repeats = 1
    cfg.seed = args.seed
    cfg.scene.num_envs = 1

    env = CameraRelocalizationEnv(cfg)
    env.reset()

    vis = env._visibility.get(0)
    if vis is None:
        raise SystemExit(
            f"No visibility.json for {args.scene_id}; "
            "check manifest has a 'visibility' field for this entry."
        )

    # 2. Sample pairs and collect unique states to render
    pair_triples = sample_pairs(vis, args.pairs_per_bucket, rng)
    print(f"[{args.dataset}/{args.scene_id}] sampled {len(pair_triples)} pairs")

    unique_states: set[tuple[int, int, int]] = set()
    for sa, sb, _ in pair_triples:
        unique_states.add(sa)
        unique_states.add(sb)

    # 3. Render each unique state
    state_to_png: dict[tuple[int, int, int], str] = {}
    for i, state in enumerate(sorted(unique_states)):
        rgb = render_state(env, state[0], state[1], state[2])
        slug = f"{args.dataset}_{args.scene_id}_{state[0]}_{state[1]}_{state[2]}.png"
        Image.fromarray(rgb).save(img_dir / slug)
        state_to_png[state] = f"images/{slug}"
        if (i + 1) % 5 == 0 or i == len(unique_states) - 1:
            print(f"  rendered {i + 1}/{len(unique_states)}")

    env.close()

    # 4. Build pair specs + write HTML
    specs = [
        PairSpec(
            a_state=sa,
            b_state=sb,
            iou=iou,
            img_a_rel=state_to_png[sa],
            img_b_rel=state_to_png[sb],
        )
        for sa, sb, iou in pair_triples
    ]

    html_path = out_dir / f"{args.dataset}_{args.scene_id}.html"
    write_html(html_path, args.dataset, args.scene_id, specs)
    print(f"\nHTML: {html_path}")
    rel = str(html_path).replace("/home/user/", "")
    print(f"  → http://localhost:8889/{rel}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
