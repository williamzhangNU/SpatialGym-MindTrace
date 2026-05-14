# Perspective Taking — `SpatialGym-PerspectiveTaking-v0` (@zhuangzhe)

> 通用 checklist 先看 [README.md](README.md)。示例见 [../visualizations.md](../visualizations.md)。

## 通用静态检查

读源码确认：

- [ ] `step_deg` 校验：env 在 `step_deg` 不整除 `360` 或 `MAX_ELEVATION_DEG=90` 时抛错
- [ ] 在 `el_idx == 0` 时渲染相机使用 `MIN_EL_OFFSET_DEG`（小幅正俯仰），避免 floor clipping
- [ ] Success 条件：`done` **且**精确 grid 匹配（`_viewpoint_match`）
- [ ] **Parse fail**：非法 `az` / `el` 语法 → `{"action": None}`、`get_fail_prompt` 注入到下一 obs、不打断 multi-turn
- [ ] **Action failed**：`el_idx == 0` 时 `el -1` 是 no-op；`info["action_failed"]=True`（base_env canonical key）
- [ ] **Max step**：cfg `max_episode_steps` 命中即截断；`success=False` 落 summary

---

## 1. Smoke + 目标-初始两张图

```bash
python scripts/evaluate.py --task SpatialGym-PerspectiveTaking-v0 --agent random --headless \
    env.difficulty=2 env.step_deg=30 env.manifest=<clevr manifest> \
    env.num_variations=2 env.num_repeats=4 \
    --save_trajectories --log_image_envs 2 --log_dir logs/pt-smoke
```

**看哪里**：`logs/pt-smoke/*/*/run_*/{images/, trajectories.jsonl}`。

**期望**：
- [ ] step 0 同时落 **target** 与 **agent initial pose** 两张图（在 difficulty 距离范围内的两个不同 grid cell）
- [ ] 同 variation 的 B=4 repeat 共享 target + initial cell
- [ ] `episode_info.shortest_steps = Manhattan(az_diff, el_diff) + 1`（含 `done`），与初始 agent ↔ target 距离一致

## 2. Azimuth 循环 / Elevation 边界

```bash
python scripts/evaluate.py --task SpatialGym-PerspectiveTaking-v0 --agent random --headless \
    env.difficulty=3 env.step_deg=30 env.manifest=<clevr manifest> \
    env.num_variations=4 env.num_repeats=1 \
    --save_trajectories --log_dir logs/pt-bound
```

**期望**：
- [ ] `trajectories.jsonl` 中出现 `az +N` 后 `az -N` 回到同 cell（循环）
- [ ] `el_idx == 0` 处的 `el -1` 是 no-op；该 turn 的 info 含 `action_failed=True`
