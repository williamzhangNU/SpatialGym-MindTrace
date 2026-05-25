#!/usr/bin/env bash
# Run 4 tasks back-to-back with N envs each, save one image per env
set -e
cd /home/user/isaacsim/SpatialGym/SpatialGym_IsaacLab
ROOT=$(pwd)
LOG_BASE=/home/user/isaacsim/SpatialGym/objaverse++/_work/task_previews

rm -rf "$LOG_BASE"
mkdir -p "$LOG_BASE"

run_task() {
  local label=$1 task=$2 manifest=$3 nvar=$4
  echo ""
  echo "================== $label (n=$nvar) =================="
  /root/miniconda3/envs/spatial_gym/bin/python scripts/evaluate.py \
    --task "$task" --agent random --headless \
    --save_trajectories --log_image_envs $nvar \
    --max_turns 1 \
    --log_dir "$LOG_BASE/$label" \
    env.manifest="$manifest" \
    env.num_variations=$nvar env.num_repeats=1 2>&1 | tail -8
}

run_task mental_rotation_obj37 \
  SpatialGym-MentalRotation-v0 \
  "$ROOT/assets/data/figural/objaverse++/manifest.json" \
  37

run_task mental_rotation_blocks10 \
  SpatialGym-MentalRotation-v0 \
  "$ROOT/assets/data/figural/random_shapes/manifest.json" \
  10

run_task perspective_taking_clevr10 \
  SpatialGym-PerspectiveTaking-v0 \
  "$ROOT/assets/data/figural/clevr_objects/manifest.json" \
  10

run_task spatial_relation_sr10 \
  SpatialGym-SpatialRelation-v0 \
  "$ROOT/assets/data/figural/spatial_relation/manifest.json" \
  10

echo ""
echo "==================== summary ===================="
find "$LOG_BASE" -name "*.png" | wc -l | xargs -I{} echo "total PNGs: {}"
for d in "$LOG_BASE"/*/; do
  echo "$(basename $d): $(find "$d" -name "env*_t0_*.png" 2>/dev/null | wc -l) initial-frame images"
done
