# Camera Relocalization — `SpatialGym-CameraRelocalization-v0` (@jingwen)

> 通用 checklist 先看 [README.md](README.md)。预处理见 [../assets.md §3](../assets.md#3-camera-relocalization--preprocess--manifest-jingwen)。示例见 [../visualizations.md](../visualizations.md)。

## 通用静态检查

读源码 / manifest 确认：

- [ ] `move_forward [N]` / `turn_left` / `turn_right` / `turn_back` / `done` 经 `ACTION_RE` parse —— 大小写无关；`move_forward` 的乘数无符号、默认 1
- [ ] `DIFFICULTY_MAX_STEPS[d] = {1: 15, 2: 20, 3: 30}` 覆盖 cfg `max_episode_steps`（Hydra override 之后）
- [ ] Manifest 必须 single-dataset —— mixed `dataset_type` 触发 env init 报错；用 `run_preprocess.sh` 产出的 per-dataset manifest
- [ ] Manifest entry 必须有 `difficulty_counts`；若 `d{difficulty} <= 0` env init 报错
- [ ] Lighting 依 `dataset_type`：`interioragent` 只用 scene 自带光；`internscenes-gen` 加 dome + distant；`scenesmith` 加 dome + per-env point
- [ ] **Parse fail**：非法 action 字符串 → `{"action": None}`、回落 NOOP，不崩
- [ ] **Action failed**：blocked move 触发 `info["action_failed"]=True`，下一 obs 文本前缀 `"Your last move was blocked."`
- [ ] **Max step**：truncation 命中 `DIFFICULTY_MAX_STEPS[d]`；`fov_iou` 仍写入 `episode_info['per_env']`

---

## 1. Smoke + 目标-初始两张图 + 多 difficulty

```bash
for d in 1 2 3; do
  python scripts/evaluate.py --task SpatialGym-CameraRelocalization-v0 --agent random --headless \
      env.difficulty=$d env.num_variations=2 env.num_repeats=2 \
      env.manifest=assets/data/environmental/camera_relocalization/test_subset/manifest_interioragent.json \
      --save_trajectories --log_image_envs 2 --log_dir logs/cr-d$d
done
```

**看哪里**：`logs/cr-d*/*/*/run_*/{images/, trajectories.jsonl, summary.json}`。

**期望**：
- [ ] step 0 同时落 **goal** 与 **agent init pose** 两张图；之后 turn 只暴露 current
- [ ] truncation 上限 = `DIFFICULTY_MAX_STEPS[d]`（15 / 20 / 30）—— `episode_length_buf` 在该点截断
- [ ] 同 variation 的 2 个 repeat 共享 `(init, goal)` 对（per-variation seed = `derive_seed(seed, "pose", var_id)`）

## 2. Blocked move + 全或无的多步

```bash
python scripts/evaluate.py --task SpatialGym-CameraRelocalization-v0 --agent random --headless \
    env.difficulty=2 env.num_variations=4 env.num_repeats=2 \
    env.manifest=assets/data/environmental/camera_relocalization/test_subset/manifest_interioragent.json \
    --save_trajectories --log_image_envs 4 --log_dir logs/cr-block
```

**期望**：
- [ ] 出现 blocked move 时：env 原地不动；`info["action_failed"]=True`；下一 obs 文本前缀 `"Your last move was blocked."`
- [ ] `move_forward 3` 任一 sub-step 被挡 → 全步回滚至原 cell（`apply_forward_tensor` 的 all-or-nothing）
- [ ] 4 cardinal yaw：`turn_left` 后 `turn_right` 回到原 yaw；`turn_back` 翻转 180°

## 3. `done` 终止 + success 判定 + `fov_iou` 落盘

```bash
python scripts/evaluate.py --task SpatialGym-CameraRelocalization-v0 --agent random --headless \
    env.difficulty=1 env.num_variations=4 env.num_repeats=2 \
    env.manifest=assets/data/environmental/camera_relocalization/test_subset/manifest_interioragent.json \
    --save_trajectories --log_dir logs/cr-done
```

**期望**：
- [ ] 任一 `done` action 立刻终止 episode；success 当且仅当 `pos_idx == goal_pos_idx` AND `yaw_idx == goal_yaw_idx`
- [ ] `_done_requested` 累积 —— 多次 `done` 也只导致一次终止
- [ ] `episode_info()['per_env']` 含 `goal_pos` / `goal_yaw_idx` / `bfs_distance` / `fov_iou`，长度 = `num_envs`
- [ ] `fov_iou` 在 terminate / truncate 时由 `VisibilityData.score` 填入；`visibility.json` 缺失时为 0
