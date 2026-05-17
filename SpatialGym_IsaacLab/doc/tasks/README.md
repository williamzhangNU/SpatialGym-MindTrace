# Tasks — 功能验证

每个 task 文件顶部都有自己的「通用静态检查」段（parse-fail / action-failed / max-step 三类），下面才是 task-specific 的 smoke + 边界。本页只放索引 + 跨 task 共享的 smoke 命令。

## Task 列表

| Task | Gym ID | Owner | 状态 | 文档 |
|---|---|---|---|---|
| Mental Rotation | `SpatialGym-MentalRotation-v0` | @zhuangzhe | ready | [mental-rotation.md](mental-rotation.md) |
| Active Closure | `SpatialGym-ActiveClosure-v0` | @pingyue | ready | [active-closure.md](active-closure.md) |
| Perspective Taking | `SpatialGym-PerspectiveTaking-v0` | @zhuangzhe | ready | [perspective-taking.md](perspective-taking.md) |
| Camera Relocalization | `SpatialGym-CameraRelocalization-v0` | @jingwen | ready | [camera-relocalization.md](camera-relocalization.md) |
| Spatial Relation | `SpatialGym-SpatialRelation-v0` | @zhuangzhe | **env 即将重写** | [spatial-relation.md](spatial-relation.md) + [../pending-tasks.md](../pending-tasks.md) |
| Novel Path Discovery | _未注册_ | @jingwen | **skeleton — env 未实现** | [../pending-tasks.md](../pending-tasks.md) |

## 通用 smoke run（每个 task 都跑一次）

```bash
python scripts/evaluate.py --task <GYM_ID> --agent random --headless \
    env.num_variations=2 env.num_repeats=4 \
    --save_trajectories --log_image_envs 2 --log_dir logs/_smoke
```

或四个 figural task 一次扫完：

```bash
bash tests/run_smoke.sh                    # 全部 figural
bash tests/run_smoke.sh MentalRotation     # 单 task
```

跑通后用 `python scripts/analyze.py report logs/_smoke/<task>/random/run_*/` 生成 md report，按 [../visualizations.md](../visualizations.md) 放进 `doc/visualizations/<task>/`。

各 task 文件的 smoke 节里继续列具体期望（`success_rate` / `episode_info` 字段等）。
