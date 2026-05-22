# SpatialGym RL Training — 架构设计

> 给现有 Isaac Lab VLM 评测 codebase 加 RL 训练支持。
> **不修改现有 codebase**；所有训练代码作为独立 sibling extension 引入。

## TL;DR

1. **架构**：in-process Gymnasium adapter（MVP）→ Ray Actor（多任务并发时）。**永远不用 HTTP/gRPC service** — Ray Actor 已经是"加进程边界的 in-process"，处理 GPU tensor 零拷贝 + 多机训练，比自建 service 简单 10×。

2. **训练库**：只支持 verl（2026 VLM-RL 主流）。不写 framework-agnostic abstraction。需要换库时复制一份 runner 文件即可。

3. **现有代码改动极小**。`BaseSpatialEnv` / `BaseVLMEnv` / `MultiTurnOrchestrator` 行为 0 改动。
   唯一新增：[`spatial_gym/protocol.py`](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py)
   — namespace-root 纯 Python 契约层（types + builders + constants），跨 eval/train 共享。
   `core/` 内部相关符号点改成从 `protocol` re-export，所有现有 caller 0 改动。
   训练代码主体全部在新 sibling extension `SpatialGym_RLTraining/`。

4. **K×B 是 free win**：`num_repeats=B` 天然对齐 GRPO group size，`num_variations=K` 是每步的 unique prompt 数。

5. **Git**：新分支 `rl-training` + 新 sibling extension，不用 submodule。

## 文档导航

| 文档 | 用途 |
|---|---|
| [00-roadmap.md](00-roadmap.md) | **长期 phase-level track**（living，每个 phase 完成后 review） |
| [00-architecture.md](00-architecture.md) | Q1–Q4 答案 + tradeoff 表 + Ray Actor 升级路径 |
| [01-phase0-checklist.md](01-phase0-checklist.md) | Phase 0 MVP sprint detail + **当前进度与下一步** |
| [02-directory-structure.md](02-directory-structure.md) | 新代码目录布局 + 模块职责 + **现有代码需要适配什么** |
| [03-references.md](03-references.md) | verl / OpenRLHF / SkyRL / GRPO 资料 |
| [04-verl-runner-design.md](04-verl-runner-design.md) | **D2 verl runner 设计**（v0.7.1 实证 + code skeleton + ADR 修正） |
