# Mental Rotation — `SpatialGym-MentalRotation-v0` (@zhuangzhe)

> 通用 checklist 先看 [README.md](README.md)。示例见 [../visualizations.md](../visualizations.md)。

## 通用静态检查

读源码确认（不跑 episode）：

- [ ] `yaw / pitch / roll [N]` 在 `parse_action` 中支持 signed integer multiplier，默认 `+1`（旧名 `turntable / tilt / roll` 已废）
- [ ] Step 走 world-frame 复合 —— 实际计算等价于 `quat_mul(delta, current)`（`yaw 1` 后 `pitch 1` 与直接复合两次 delta 结果一致）
- [ ] **Parse fail**：非法 axis / 非整数 N → `{"action": None}`、回落 NOOP
- [ ] **Action failed**：MR 无非法动作概念（rotation 总合法），不应暴露 `info["action_failed"]`
- [ ] **Max step**：cfg `max_episode_steps` 命中即截断；`success=False` 落 summary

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

## 5. BFS shortest-path + reachable-map 正确性

[`rotation_utils.py::_bfs`](../../source/spatial_gym_figural/spatial_gym/figural/mental_rotation/rotation_utils.py) 与 `build_reachable_map` 是 MR 的核心 oracle —— `episode_info.shortest_steps` 的正确性、initial pose 采样的合法性都依赖它。需要显式 visualize 校验，呈现方式自由（独立脚本 / notebook / unit test + 画图都行）。

**期望**：
- [ ] 距离层 d=0 恰有 1 个状态（identity）；d=1 有 6 个（`±yaw / ±pitch / ±roll`）；总数与 grid 解析推导一致
- [ ] 对任意 `q_target` 在 reachable map 中：`_bfs(q_start, q_target)` 返回的 action sequence 用 `quat_mul` 链复现能命中 `q_target`（容忍 quaternion 双覆盖：`q` 与 `-q` 视为同位姿）
- [ ] 提交一张可读的 reachable-map 图（每距离层一张球面散点 / axis-angle 投影都可）+ 一条 bfs path overlay → [../visualizations.md](../visualizations.md)
