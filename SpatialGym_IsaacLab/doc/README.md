# SpatialGym 开发文档

资源 hygiene、task 功能验证、Forward Dynamics + State API 重构的 living checklist 都在这里。每条 todo 顶部都标 owner，跑通后按 [visualizations.md](visualizations.md) 放一份示例。

## 索引

| 章节 | 内容 |
|---|---|
| [assignments.md](assignments.md) | **按人列任务 index**（owner 入口在这里） |
| [assets.md](assets.md) | 资源下载、生成、camera-relocalization 预处理（含 owner） |
| [tasks/README.md](tasks/README.md) | 5 个 task 索引 + 通用 smoke 命令 |
| ↳ [tasks/mental-rotation.md](tasks/mental-rotation.md) | MR — quaternion rotation (@zhuangzhe) |
| ↳ [tasks/active-closure.md](tasks/active-closure.md) | AC — voxel reveal / viewpoint (@pingyue) |
| ↳ [tasks/perspective-taking.md](tasks/perspective-taking.md) | PT — camera (az, el) grid (@zhuangzhe) |
| ↳ [tasks/spatial-relation.md](tasks/spatial-relation.md) | SR — 现状 checklist；重写见 [pending-tasks.md](pending-tasks.md) |
| ↳ [tasks/camera-relocalization.md](tasks/camera-relocalization.md) | CR — navigate to goal pose (@jingwen) |
| [pending-tasks.md](pending-tasks.md) | 未完成 task：SpatialRelation 重写 + NovelPathDiscovery 实现 + Mental Folding 新 task |
| [dynamics/README.md](dynamics/README.md) | Dynamics MC 进度、task 接入、约定 (FD-MC + ID-MC) |
| ↳ [dynamics/debugging-recipes.md](dynamics/debugging-recipes.md) | FD-MC + ID-MC 通用调试 recipes + assignment |
| ↳ [dynamics/inverse-mc-plan.md](dynamics/inverse-mc-plan.md) | ID-MC 设计要点 + 接入其它 task 的 next-up checklist |
| [state-api-refactor.md](state-api-refactor.md) | State API 重构进行中清单 |
| [visualizations.md](visualizations.md) | 示例样本的统一约定 |

## 实现状态

| 模块 | 状态 | Owner | 说明 |
|---|---|---|---|
| MR / AC / PT / CR | ready | 见各 task 文档 | plain env + FD-MC 已上线，state API 已迁移；MR 已上 ID-MC，其它 task ID-MC 接入见 [dynamics/inverse-mc-plan.md §3.2](dynamics/inverse-mc-plan.md#32-横向接入其它-task) |
| SpatialRelation | env 即将重写 | @zhuangzhe | 详见 [pending-tasks.md §1](pending-tasks.md) |
| NovelPathDiscovery | skeleton — env 未实现 | @jingwen | 详见 [pending-tasks.md §2](pending-tasks.md) |
| Mental Folding | 待 design | @zhuangzhe | 新 task，类比 MR 但操作 2D→3D 折叠；详见 [pending-tasks.md §3](pending-tasks.md) |
| 其他源码 TODO | tracked | — | `active_closure_graph.py:10` 的 `view N` 扩展已在 [dynamics/README.md](dynamics/README.md) AC 行收录；其余源码内无悬而未决的 TODO/FIXME |

## 阅读约定

- `- [ ]` 是待办，确认通过后改成 `- [x]`。
- **Owner 标记**：每节 / 每 task 顶部用 `(@name)` 标 owner，子条目沿用该 owner（除非另标）。
- **调试 / 验证类**统一格式：**一段命令 → 看哪里 → 期望**。失败时照"看哪里"定位。
- 每个 task 文件顶部都有「通用静态检查」段（parse-fail / action-failed / max-step），下面才是按场景 1:1 配对的命令-检查。
- 命令默认 cwd = `SpatialGym_IsaacLab/`；conda env 默认 `spatial_gym`（标注 "outside Isaac Sim env" 的另说）。
- 跑通后按 [visualizations.md](visualizations.md) 放示例，并在原 todo 行后追加链接。
