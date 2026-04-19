"""Preprocess one scene (walkable grid + difficulty + PNG) for a given dataset.

No Isaac Sim / AppLauncher — just imports the preprocess package and runs
``run_scene`` on one scene. Output goes under
``logs/validate_pipeline/<dataset>/`` as ``pair_info.json`` +
``walkable_grid.png``.

Run **before** ``validate_render.py`` for the same dataset. Must be a
separate Python process from render: this script imports ``pxr`` which,
if loaded before ``AppLauncher`` starts Isaac Sim, breaks its USD bindings.

Usage:
    /home/user/isaacsim/python.sh tests_jingwen/validate_full_pipeline.py \\
        --dataset interioragent
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

DATASET_MANIFESTS = {
    "interioragent": "manifest_test_ia.json",
    "internscenes-gen": "manifest_test_intern.json",
    "scenesmith": "manifest_test_scenesmith.json",
}

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True,
                    choices=sorted(DATASET_MANIFESTS.keys()))
parser.add_argument("--data-dir", type=str, default="/home/user/jingwen/Data")
parser.add_argument("--out-dir", type=Path,
                    default=Path("/home/user/jingwen/SpatialGym/logs/validate_pipeline"))
parser.add_argument("--scene-index", type=int, default=0,
                    help="Index into the test manifest's ``scenes`` list.")
args = parser.parse_args()

manifest_path = Path(args.data_dir) / DATASET_MANIFESTS[args.dataset]
scenes = json.loads(manifest_path.read_text())["scenes"]
scene_entry = scenes[args.scene_index]
scene_id = scene_entry["id"]

# The preprocessed JSONs live alongside walkable_cells.json — for some
# datasets (e.g. scenesmith) the USD file itself is nested one level
# deeper, so derive scene_dir from the walkable_cells path instead.
scene_dir = Path(scene_entry["walkable_cells"]).parent
print(f"[preprocess] dataset={args.dataset} scene={scene_id} scene_dir={scene_dir}")

GEN_DIR = Path(__file__).resolve().parent.parent \
    / "assets/utils/generators/environmental/camera_relocalization"
sys.path.insert(0, str(GEN_DIR))

from batch_precompute import run_scene  # noqa: E402


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


out_root = args.out_dir / args.dataset
out_root.mkdir(parents=True, exist_ok=True)

wj = scene_dir / "walkable_cells.json"
dj = scene_dir / "difficulty_scores.json"
png = scene_dir / "walkable_grid.png"

pre_hashes = {p.name: sha256_of(p) for p in (wj, dj, png) if p.exists()}

name, n_pairs, elapsed, status = run_scene((
    scene_dir, args.dataset,
    0.25, 1.6, 90.0, 90.0, 0.5, 0.0,  # step, cam_h, h_fov, v_fov, move_step, min_fov
    True,  # force
))
print(f"[preprocess]   {name}: {status} ({elapsed:.1f}s)")

post_hashes = {p.name: sha256_of(p) for p in (wj, dj, png)}
diffs: list[str] = []
for fname, h in post_hashes.items():
    prev = pre_hashes.get(fname)
    if prev and prev != h:
        diffs.append(f"{fname}: CHANGED")
    elif not prev:
        diffs.append(f"{fname}: NEW")
    else:
        diffs.append(f"{fname}: stable")
print(f"[preprocess]   hash report: {' | '.join(diffs)}")

shutil.copy2(png, out_root / "walkable_grid.png")

with dj.open() as f:
    diff_json = json.load(f)
stats = diff_json.get("stats", {})
pairs = diff_json.get("pairs", [])

first_d1 = next((p for p in pairs if 0.0 <= p["d"] <= 1.0), None)
if first_d1 is None:
    print(f"[preprocess]   WARNING: no d1 pair found, using first pair")
    first_d1 = pairs[0] if pairs else None

pair_info = {
    "scene_id": scene_id,
    "dataset": args.dataset,
    "scene_entry": scene_entry,
    "n_pairs_total": stats.get("n_pairs", len(pairs)),
    "d1_count": stats.get("d1_count"),
    "d2_count": stats.get("d2_count"),
    "d3_count": stats.get("d3_count"),
    "selected_pair": first_d1,
    "preprocess_status": status,
    "preprocess_elapsed_sec": round(elapsed, 2),
    "hash_report": diffs,
}
(out_root / "pair_info.json").write_text(json.dumps(pair_info, indent=2))
print(f"[preprocess]   n_pairs={stats.get('n_pairs', '?')} "
      f"d1/d2/d3={stats.get('d1_count')}/{stats.get('d2_count')}/{stats.get('d3_count')}")
print(f"[preprocess] DONE")
