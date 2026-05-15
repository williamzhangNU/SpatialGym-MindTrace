# SpatialGym 开发文档

资源 hygiene、task 功能验证、Forward Dynamics + State API 重构的 living checklist 都在这里。

## 索引

| 章节 | 内容 |
|---|---|
| [assets.md](assets.md) | 资源下载、生成、HF 上传、camera-relocalization 预处理 |
| [tasks/README.md](tasks/README.md) | 5 个 task 的功能验证总览 + 通用 checklist |
| ↳ [tasks/mental-rotation.md](tasks/mental-rotation.md) | MR — quaternion rotation |
| ↳ [tasks/active-closure.md](tasks/active-closure.md) | AC — voxel reveal / viewpoint |
| ↳ [tasks/perspective-taking.md](tasks/perspective-taking.md) | PT — camera (az, el) grid |
| ↳ [tasks/spatial-relation.md](tasks/spatial-relation.md) | SR — place objects on grid |
| ↳ [tasks/camera-relocalization.md](tasks/camera-relocalization.md) | CR — navigate to goal pose |
| [dynamics/README.md](dynamics/README.md) | FD-MC 进度、task 接入、约定 |
| ↳ [dynamics/debugging-recipes.md](dynamics/debugging-recipes.md) | 11 条 FD-MC 调试 recipe |
| [state-api-refactor.md](state-api-refactor.md) | State API 重构进行中清单 |

## 实现状态

| 模块 | 状态 | 说明 |
|---|---|---|
| MR / AC / PT / CR | ready | 5 task 的 plain env + FD-MC 接入都已上线，state API 已迁移；smoke 验证逐项落到 [tasks/](tasks/) 与 [dynamics/README.md](dynamics/README.md) |
| SpatialRelation | env 即将重写 | 当前 plain env 可用；state API 迁移与 graph 配套等 env 主体重写后再一次到位（见 [state-api-refactor.md](state-api-refactor.md)） |
| NovelPathDiscovery | **skeleton —— env 未实现** | `novel_path_discovery_env.py` / `_env_cfg.py` 共 6 个 TODO（grid walls / agent prim / TiledCamera / `_pre_physics_step` / `_get_observations` / `_reset_idx` / reward）；FD-MC 与 state API 都阻塞在 env 主体完成 |
| Codebase 其他 TODO | tracked | `active_closure_graph.py:10` 的 `view N` 扩展已在 [dynamics/README.md](dynamics/README.md) AC 行收录；其余源码内无悬而未决的 TODO/FIXME |

## 阅读约定

- `- [ ]` 是待办，确认通过后改成 `- [x]`。
- **调试 / 验证类**统一格式：**一段命令 → 看哪里 → 期望**。失败时照"看哪里"定位即可，不必反复翻命令。
- 每个 task 文件顶部都有「通用静态检查」段——读源码 / 单次 smoke 就能观察的不变量；下面才是按场景 1:1 配对的命令-检查。
- 命令默认 cwd = `SpatialGym_IsaacLab/`；conda env 默认 `spatial_gym`（标注 "outside Isaac Sim env" 的另说）。
