# Assignments

## @pingyue

| Timeline | 任务 | 文档 |
|---|---|---|
| 2026-05-17 | Active Closure — smoke + 边界 + FD-MC + 示例 | [tasks/active-closure.md](tasks/active-closure.md) |
| TBD | Review @zhuangzhe 的 SpatialRelation design doc | [pending-tasks.md §1](pending-tasks.md#1-spatialrelation--env-重写-zhuangzhe) |

**Checklist**

- Active Closure (2026-05-17)
  - [ ] smoke
  - [ ] 边界
  - [ ] FD-MC
  - [ ] 示例
- Review SpatialRelation design (TBD)
  - [ ] 读完 design doc
  - [ ] 给 @zhuangzhe 反馈

**Deferred — ID-MC 任务接入**（register 行可与 FD 任务一起做；只有跑 validation recipes gated by [MR FD+ID 验证](dynamics/README.md#5-mr-fdid-验证current-focus)）

- Active Closure ID-MC (TBD)
  - [ ] **(可即做)** 加 `SpatialGym-ActiveClosure-ID-MC-v0` register (`active_closure/__init__.py`，参考 [dynamics/README.md §2](dynamics/README.md#2-接入新-task) 模板)
  - [ ] **(gated)** 跑 [debugging-recipes.md](dynamics/debugging-recipes.md) Tier A (#1 / #3 / #7) 全绿
  - 备注：action 词表小，撞 GT 概率高 → 可选 hard-negative `PathDistractorSampler`

## @zhuangzhe

| Timeline | 任务 | 文档 |
|---|---|---|
| 2026-05-16 | Mental Rotation 深色 scene | [tasks/mental-rotation.md](tasks/mental-rotation.md) |
| 2026-05-17 | Assets — figural pack download + generators smoke + 示例 | [assets.md](assets.md) |
| 2026-05-17 | Mental Rotation — smoke + BFS / reachable-map + FD-MC + 示例 | [tasks/mental-rotation.md](tasks/mental-rotation.md) |
| 2026-05-17 | Perspective Taking — smoke + 边界 + FD-MC + 示例 | [tasks/perspective-taking.md](tasks/perspective-taking.md) |
| 2026-05-17 | SpatialRelation — design（写完和 @pingyue 对一遍） | [pending-tasks.md §1](pending-tasks.md#1-spatialrelation--env-重写-zhuangzhe) |
| 2026-05-17 | random_blocks 材质改造（固定材质 + 可视边界） | [assets.md §2](assets.md#random-blocks-材质改造) |
| 2026-05-21 | SpatialRelation — 实现（env + state API + smoke + FD-MC） | [pending-tasks.md §1](pending-tasks.md#1-spatialrelation--env-重写-zhuangzhe) |
| 2026-05-21 | Mental Folding — 新 task（design + 实现 + FD-MC） | [pending-tasks.md §3](pending-tasks.md#3-mental-folding--新-task-zhuangzhe) |
| TBD | random_blocks difficulty 重设计 | [assets.md §2](assets.md#random-blocks-difficulty-设计-optional-低优) |

**Checklist**

- Mental Rotation 深色 scene (2026-05-16)
  - [ ] 替换 `StudioBoothSceneCfg` 浅色背景
- Assets — figural pack (2026-05-17)
  - [ ] pack download
  - [ ] generators smoke
  - [ ] 示例
- Mental Rotation (2026-05-17)
  - [ ] smoke
  - [ ] BFS / reachable-map
  - [ ] FD-MC
  - [ ] 示例
- Perspective Taking (2026-05-17)
  - [ ] smoke
  - [ ] 边界
  - [ ] FD-MC
  - [ ] 示例
- SpatialRelation — design (2026-05-17)
  - [ ] 写完 design
  - [ ] 与 @pingyue 对一遍
- random_blocks 材质改造 (2026-05-17)
  - [ ] 固定材质
  - [ ] 可视边界
- SpatialRelation — 实现 (2026-05-21)
  - [ ] env
  - [ ] state API
  - [ ] smoke
  - [ ] FD-MC
- Mental Folding — 新 task (2026-05-21)
  - [ ] design
  - [ ] 实现
  - [ ] FD-MC
- random_blocks difficulty 重设计 (TBD)
  - [ ] 设计方案
  - [ ] 实现

**Deferred — ID-MC 任务接入**（register 行可与 FD 任务一起做；只有跑 validation recipes gated by [MR FD+ID 验证](dynamics/README.md#5-mr-fdid-验证current-focus)）

- Perspective Taking ID-MC (TBD)
  - [ ] **(可即做)** 加 `SpatialGym-PerspectiveTaking-ID-MC-v0` register (`perspective_taking/__init__.py`)
  - [ ] **(gated)** 跑 [debugging-recipes.md](dynamics/debugging-recipes.md) Tier A (#1 / #3 / #7) 全绿
  - 备注：`el` 越界 path 走 GT retry 兜底；hard-negative 可选
- SpatialRelation ID-MC (TBD，再 gated by SR env 重写完成)
  - [ ] **(可即做，gated by SR env 重写)** 加 `SpatialGym-SpatialRelation-ID-MC-v0` register
  - [ ] **(gated by §3.1)** 跑 [debugging-recipes.md](dynamics/debugging-recipes.md) Tier A (#1 / #3 / #7) 全绿
  - 备注：single-step terminal，`path_length=(1,1)`

## @jingwen

| Timeline | 任务 | 文档 |
|---|---|---|
| 2026-05-17 | CR preprocess + manifest 验证 + 示例（含 scene 样本） | [assets.md §3](assets.md#3-camera-relocalization--preprocess--manifest-jingwen) |
| 2026-05-17 | Camera Relocalization — smoke + 边界 + FD-MC + 示例 | [tasks/camera-relocalization.md](tasks/camera-relocalization.md) |
| 2026-05-21 | NovelPathDiscovery — 实现（env + state API + smoke + FD-MC） | [pending-tasks.md §2](pending-tasks.md#2-novelpathdiscovery--实现-jingwen) |

**Checklist**

- CR preprocess + manifest (2026-05-17)
  - [ ] preprocess
  - [ ] manifest 验证
  - [ ] 示例（含 scene 样本）
- Camera Relocalization (2026-05-17)
  - [ ] smoke
  - [ ] 边界
  - [ ] FD-MC
  - [ ] 示例
- NovelPathDiscovery — 实现 (2026-05-21)
  - [ ] env
  - [ ] state API
  - [ ] smoke
  - [ ] FD-MC

**Deferred — ID-MC 任务接入**（register 行可与 FD 任务一起做；只有跑 validation recipes gated by [MR FD+ID 验证](dynamics/README.md#5-mr-fdid-验证current-focus)）

- Camera Relocalization ID-MC (TBD)
  - [ ] **(可即做)** 加 `SpatialGym-CameraRelocalization-ID-MC-v0` register (`camera_relocalization/__init__.py`)
  - [ ] **(gated)** 跑 [debugging-recipes.md](dynamics/debugging-recipes.md) Tier A (#1 / #3 / #7) 全绿
  - 备注：`move_forward` 撞墙触发 GT retry 兜底；hard-negative 可复用 FOV-IoU 邻域
