# Active Closure — `SpatialGym-ActiveClosure-v0` (@pingyue)

> 通用 checklist 先看 [README.md](README.md)。示例见 [../visualizations.md](../visualizations.md)。

## 通用静态检查

读源码 / 单 episode 即可确认：

- [ ] `view N`：用户输入 1-indexed N ∈ [1, 6]，parser 映射成 0-indexed `N-1`，env 再 clamp 到 `[0, NUM_VIEWPOINTS-1]`
- [ ] `done LETTER` 是 terminator —— 成功当且仅当 LETTER ↔ `target_label_idx`
- [ ] 初始 visibility ≈ `1 - removal_rate`（每 voxel）；difficulty preset (1/2/3 → 40/60/80 %) 在 `__init__` 应用
- [ ] Manifest 每 entry 含 `options: list[str]` 与 `answer_idx: int` —— env 缺 key 抛 `KeyError`
- [ ] **Parse fail**：非法 `view` / `reveal` / `done` 语法 → `{"action": None}`、回落 NOOP，不崩
- [ ] **Action failed**：`reveal` 越界（visibility 已 100 %）→ `info["action_failed"]=True`，state 不推进
- [ ] **Max step**：cfg `max_episode_steps` 命中即截断；未 `done` 的 env 在 `summary.json` 中 `success=False`

---

## 1. Smoke + reveal 单调性 + view 切换

```bash
python scripts/evaluate.py --task SpatialGym-ActiveClosure-v0 --agent random --headless \
    env.difficulty=2 env.manifest=assets/data/figural/manifest.json \
    env.num_variations=2 env.num_repeats=4 \
    --save_trajectories --log_image_envs 2 --log_dir logs/ac-smoke
```

**看哪里**：`logs/ac-smoke/*/*/run_*/{trajectories.jsonl, images/}`。

**期望**：
- [ ] 每次 `reveal` 后 `get_visibility_pct(env_id)` 严格递增，最终饱和于 100 %
- [ ] `view N` 切到该视角后 `images/` 出现对应方位的渲染
- [ ] `done LETTER` 命中 `target_label_idx` 的 env 标 `success=True`，否则 `False`

## 2. 底视角渲染（up-axis 退化检查）

```bash
python scripts/evaluate.py --task SpatialGym-ActiveClosure-v0 --agent random --headless \
    env.difficulty=1 env.manifest=assets/data/figural/manifest.json \
    env.num_variations=1 env.num_repeats=1 \
    --save_trajectories --log_image_envs 1 --log_dir logs/ac-bottom
```

在 trajectories 里找到 `view 6`（camera 在 `(0.001, 0, -1)`）的那一 step。

**期望**：
- [ ] 该 step 的 `images/` 清晰渲染，无 up-axis degeneracy 伪影

## 3. PointInstancer offset 补偿

```bash
python scripts/evaluate.py --task SpatialGym-ActiveClosure-v0 --agent random --headless \
    env.difficulty=2 env.manifest=assets/data/figural/manifest.json \
    env.num_variations=2 env.num_repeats=1 \
    --save_trajectories --log_image_envs 2 --log_dir logs/ac-offset
```

**期望**：
- [ ] 不同 variation 的 voxel 出现在各自 env 原点附近，而**不**是 2× 原点位置（PointInstancer offset 已被补偿）

## 4. 终止后下一 reset 重新随机化 hidden voxel

```bash
python scripts/evaluate.py --task SpatialGym-ActiveClosure-v0 --agent random --headless \
    env.difficulty=2 env.manifest=assets/data/figural/manifest.json \
    env.num_variations=1 env.num_repeats=4 \
    --save_trajectories --log_image_envs 4 --log_dir logs/ac-rerand
```

**期望**：
- [ ] 同一 variation 的 B=4 repeat 拿到**相同**的隐藏 voxel pattern（per-variation seed 一致）
- [ ] 但某个 env 触发 `done` 后下一 episode 的 hidden voxel 集合按 env RNG 重 roll，与上一个 episode 不同
