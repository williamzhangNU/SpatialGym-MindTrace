#!/bin/bash
# Render IoU-spectrum sanity-check pages for 3 target scenes (1 per dataset)
# and build a top-level index.html linking them.
#
# Each scene spawns its own Isaac Sim process (lighting presets don't mix).
# Per-scene page: <out_dir>/<dataset>_<scene>.html
# Top-level:      <out_dir>/index.html

set -euo pipefail
cd "$(dirname "$0")/.."

export ISAACLAB_PYTHONPATH="/root/IsaacLab/source/isaaclab:/root/IsaacLab/source/isaaclab_tasks:/root/IsaacLab/source/isaaclab_assets:/root/IsaacLab/source/isaaclab_rl"
export SPATIALGYM_PYTHONPATH="$(pwd)/source/spatial_gym_core:$(pwd)/source/spatial_gym_environmental:$(pwd)/source/spatial_gym_figural"
export PYTHONPATH="${ISAACLAB_PYTHONPATH}:${SPATIALGYM_PYTHONPATH}:${PYTHONPATH:-}"

PYTHON=/home/user/isaacsim/python.sh
OUT_DIR=/home/user/jingwen/SpatialGym/logs/iou_sanity

# Clean previous output
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

# (dataset, scene_id, manifest) tuples
declare -A MANIFESTS=(
    [interioragent]=/home/user/jingwen/Data/manifest_test_ia.json
    [internscenes-gen]=/home/user/jingwen/Data/manifest_test_intern.json
    [scenesmith]=/home/user/jingwen/Data/manifest_test_scenesmith.json
)
declare -A SCENES=(
    [interioragent]=kujiale_0003
    [internscenes-gen]=6421
    [scenesmith]=scene_120
)

for ds in interioragent internscenes-gen scenesmith; do
    echo "=========================================="
    echo "=== $ds : ${SCENES[$ds]}"
    echo "=========================================="
    "$PYTHON" tests_jingwen/visualize_iou_spectrum.py \
        --dataset "$ds" \
        --scene-id "${SCENES[$ds]}" \
        --manifest "${MANIFESTS[$ds]}" \
        --out-dir "$OUT_DIR" \
        --headless
done

# Build top-level index.html linking all per-scene pages
python3 - <<PY
import html
from pathlib import Path
out = Path("$OUT_DIR")
pages = sorted(out.glob("*_*.html"))
links = []
for p in pages:
    ds, _, rest = p.stem.partition("_")
    links.append(f'<li><a href="{p.name}">{html.escape(ds)} / {html.escape(rest)}</a></li>')
(out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>IoU spectrum sanity check</title>
<style>
body{{background:#f0f0f0;font-family:system-ui,sans-serif;padding:30px;color:#222}}
h1{{font-size:22px;color:#1a1a2e}}
p{{color:#666;font-size:13px;max-width:700px;margin:10px 0 20px}}
ul{{list-style:none;padding:0}}
li{{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px 16px;margin-bottom:8px}}
a{{color:#3949ab;text-decoration:none;font-weight:600;font-size:15px}}
a:hover{{text-decoration:underline}}
</style></head><body>
<h1>Weighted-FOV-IoU sanity check</h1>
<p>For each of 3 target scenes (1 per dataset), we sampled ~13 state pairs
covering IoU buckets from 1.0 down to near-0 and rendered both views.
High IoU ⇒ visually similar; low IoU ⇒ visually different.</p>
<ul>{"".join(links)}</ul>
</body></html>
""")
print(f"[index] {out / 'index.html'}")
PY

echo "=========================================="
echo "DONE"
echo "  Open: http://localhost:8889/jingwen/SpatialGym/logs/iou_sanity/index.html"
echo "=========================================="
