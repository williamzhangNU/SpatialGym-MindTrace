# Mental Rotation — `SpatialGym-MentalRotation-v0`

> 通用 checklist 先看 [README.md](README.md)。

## 通用静态检查

读源码确认（不跑 episode）：

- [ ] `turntable / tilt / roll [N]` 在 `parse_action` 中支持 signed integer multiplier，默认 `+1`
- [ ] Step 走 world-frame 复合 —— 实际计算等价于 `quat_mul(delta, current)`（`turntable 1` 后 `tilt 1` 与直接复合两次 delta 结果一致）

---

## 1. Smoke + 图像 + 截断 + B-repeat 共享 seed

```bash
python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent random --headless \
    env.difficulty=2 env.num_variations=2 env.num_repeats=4 \
    --save_trajectories --log_image_envs 2 --log_dir logs/mr-smoke
```

**看哪里**：`logs/mr-smoke/*/*/run_*/` 下的 `images/` + `trajectories.jsonl` + `summary.json`。

**期望**：
- [ ] `images/` 在 step 0 同时落 **goal** 与 **initial pose** 两张图（明显不同）
- [ ] 同 variation 的 B=4 个 repeat 共享 `episode_info`（同 `target_quat` + `initial_quat`）；按 variation 分组后每组 episode_info 唯一
- [ ] 没在 20 步内触发 `done` 的 env：`summary` / `trajectories` 显示 `success=False`、`turns=20`、无 crash

## 2. 多步 / 负数 `[N]` 落 grid

```bash
python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent random --headless \
    env.difficulty=3 env.num_variations=4 env.num_repeats=1 \
    --save_trajectories --log_image_envs 4 --log_dir logs/mr-grid
```

**期望**：
- [ ] `trajectories.jsonl` 中出现 `[N]` 为负值或 `|N|>1` 的 action 字符串
- [ ] 这些 action 之后的 quaternion 仍落在 difficulty grid 上（可写回离散 grid index）

## 3. `env.random_goal=False` → goal = identity

```bash
python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent random --headless \
    env.random_goal=False env.num_variations=2 env.num_repeats=1 \
    --save_trajectories --log_dir logs/mr-no-rand-goal
```

**期望**：
- [ ] `episode_info` 中 target quaternion ≈ `(1, 0, 0, 0)`（identity）
- [ ] Success 当且仅当 current quaternion 回到 identity

## 4. `DIFFICULTY_RANGES[d]` ⇔ `shortest_steps` 分布

```bash
for d in 1 2 3; do
  python scripts/evaluate.py --task SpatialGym-MentalRotation-v0 --agent random --headless \
      env.difficulty=$d env.num_variations=8 env.num_repeats=1 \
      --save_trajectories --log_dir logs/mr-dist-d$d
done
```

**期望**：
- [ ] 每 difficulty 的 8 个 `episode_info.shortest_steps` 取值都落在 `DIFFICULTY_RANGES[d]` 范围内
