# Tasks — 功能验证

每个 task 都先跑通本页的「通用检查」，再去对应 task 文件做 task-specific 验证。

## Task 列表

| Task | Gym ID | 状态 | 文档 |
|---|---|---|---|
| Mental Rotation | `SpatialGym-MentalRotation-v0` | ready | [mental-rotation.md](mental-rotation.md) |
| Active Closure | `SpatialGym-ActiveClosure-v0` | ready | [active-closure.md](active-closure.md) |
| Perspective Taking | `SpatialGym-PerspectiveTaking-v0` | ready | [perspective-taking.md](perspective-taking.md) |
| Spatial Relation | `SpatialGym-SpatialRelation-v0` | **env 即将重写** | [spatial-relation.md](spatial-relation.md) |
| Camera Relocalization | `SpatialGym-CameraRelocalization-v0` | ready | [camera-relocalization.md](camera-relocalization.md) |
| Novel Path Discovery | _未注册_ | **skeleton — env 未实现** | 见 [../state-api-refactor.md](../state-api-refactor.md) §任务列表 |

> **NovelPathDiscovery** 当前是 skeleton：`novel_path_discovery_env.py` / `_env_cfg.py` 共 6 个 TODO（grid walls / agent prim / TiledCamera / `_pre_physics_step` 移动 / `_get_observations` / `_reset_idx` 随机 start-goal / reward）。FD-MC 接入与 state API 迁移都阻塞在 env 主体完成；本目录暂不为其建文件，等 env 落地一次到位。
>
> **SpatialRelation** env 主体即将按新 state API 重写（per-target tuple state + ragged `None` slot + 字符串 feedback 与默认 `to_tensors`/`from_tensors` 契合度不好）。重写完成后 [spatial-relation.md](spatial-relation.md) 的 checklist 需刷新。

---

## 通用静态检查

读源码 / 配置即可确认，无需跑 episode：

- [ ] Action set 与 `constants.ACTIONS` 一致 —— NOOP **不**在 `action_set` 内（`BaseVLMEnv` 自动在 index 0 prepend）
- [ ] `parse_action` 接受文档列出的全部语法（positive / negative / no-arg 变体）
- [ ] `parse_action` 在解析失败时返回 `{"action": None}`，base 回落到 NOOP

## 通用动态检查 — 单条 smoke run

每个 task 都按下面跑一次 random、再跑一次 API（K=2 × B=4）。

```bash
python scripts/evaluate.py --task <GYM_ID> --agent random --headless \
    env.num_variations=2 env.num_repeats=4 \
    --save_trajectories --log_image_envs 2 --log_dir logs/_smoke
```

四个 figural task 也可以一次扫完（更快，但只跑 random 且步数少）：

```bash
bash tests/run_smoke.sh                    # 全部 figural
bash tests/run_smoke.sh MentalRotation     # 单 task
```

**看哪里**：`logs/_smoke/<task>/<model>/run_*/` 下的 `trajectories.jsonl` / `summary.json` / `images/`。

**期望**：
- [ ] Multi-turn：同一 env 的多步 state 沿 action 单调推进；per-env action 不串到其他 env
- [ ] Truncation：所有 env 都没声明 `done` 时，每个 env 恰好在 `max_episode_steps` 截断
- [ ] Early termination：单 env 自己 `done` → 自动 reset；其他 env 不受影响继续
- [ ] 重置后下一 obs 反映**新** episode（goal / options 已重 roll）
- [ ] `episode_info()` 长度 == `num_envs`，里面 per-env key 与该 task 文档一致
- [ ] `trajectories.jsonl` 每 turn 一条；`summary.json` 含 `success_rate` + `avg_turns`
