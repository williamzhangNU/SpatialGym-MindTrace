# Spatial Relation — `SpatialGym-SpatialRelation-v0` (@zhuangzhe)

> 通用 checklist 先看 [README.md](README.md)。示例见 [../visualizations.md](../visualizations.md)。
> **Heads-up**：env 主体即将重写（action-goal modality 对齐 + state API），详见 [../pending-tasks.md](../pending-tasks.md)。当前 checklist 适用于现有 plain env，重写后会刷新。

## 通用静态检查

读源码 / manifest 确认：

- [ ] `place(<desc>, <cell>)` parse 容忍空白：`place(red cube, D5)`、`place( red cube , d5 )` 都通过
- [ ] `match_target` 是 fuzzy match：跨 `_descriptions` 不区分大小写、允许额外空白
- [ ] `name_to_cell` 拒绝越界 cell（如 7×7 grid 上的 `H9`）
- [ ] Cell 编码 round-trip：`col * grid_size + row` ↔ `(col, row)`
- [ ] Hidden slot（`tidx >= num_targets`）停在 `(0, 0, -10)`，不出现在渲染中
- [ ] `extract_constraints` 遵守 `DIFFICULTY_TYPES[d]` allow-list（不引入越级关系类型）
- [ ] Background 物体位置从 manifest meta 读取，长度 = `num_bgs`

---

## 1. Smoke + difficulty 覆盖 + max_episode_steps 覆盖

```bash
for d in 1 2 3; do
  python scripts/evaluate.py --task SpatialGym-SpatialRelation-v0 --agent random --headless \
      env.difficulty=$d env.grid_size=7 \
      env.manifest=assets/data/figural/spatial_relation/manifest.json \
      env.num_variations=2 env.num_repeats=2 \
      --save_trajectories --log_image_envs 2 --log_dir logs/sr-d$d
done
```

**期望**：
- [ ] 每个 difficulty 都跑完 episode，未崩
- [ ] `DIFFICULTY_CONFIGS[d].max_episode_steps` 覆盖 cfg 的 `max_episode_steps`（`difficulty=3` 时步上限按 D3 配置）
- [ ] 同 variation 的 2 个 repeat 共享 goal layout

## 2. `done` 满足 / 不满足约束 → success 正确

跑完上面后，在 `logs/sr-d2/*/*/run_*/trajectories.jsonl` 中找到 `done` step 的两类 env：

**期望**：
- [ ] `done` 且全部 constraint 满足 → `success=True`
- [ ] `done` 但至少 1 个 constraint 未满足 → `success=False`；下一 obs 或 final info 中列出每条 constraint 的 `OK / NOT satisfied`
- [ ] 用 goal layout 直接 place 每个 target → 全部 constraint `OK`（sanity：goal 构造的 constraint 集自洽）

## 3. 重置后 hidden slot / 复 place 行为

```bash
python scripts/evaluate.py --task SpatialGym-SpatialRelation-v0 --agent random --headless \
    env.difficulty=2 env.grid_size=7 \
    env.manifest=assets/data/figural/spatial_relation/manifest.json \
    env.num_variations=2 env.num_repeats=1 \
    --save_trajectories --log_image_envs 2 --log_dir logs/sr-replace
```

**期望**：
- [ ] 同一 target 二次 `place` 改写其槽位 pose；feedback 正确反映新 cell
- [ ] Hidden slot 在所有 render 中都不可见（位于 `(0, 0, -10)`）
