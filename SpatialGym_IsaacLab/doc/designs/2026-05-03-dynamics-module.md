# Dynamics 评估模块 — 设计文档

**日期**：2026-05-03（最近更新 2026-05-04）
**状态**：core + MentalRotation shipped
**作者**：py

## 目标

在已有 SpatialGym task 之上叠加 **dynamics 评估模块**，测试 VLM 对 state
transition 的理解。首版 = **Forward Dynamics + Multiple-Choice (FD-MC)**：给定
初始场景 + 一段动作，让 VLM 从多张候选图中选出动作执行后的正确场景。

**核心抽象**：state = node，action = edge，path = `tuple[edge, ...]`。所有原语
围绕 `(state, action)` 图展开。任何"在图上查询"的新形式（inverse / free-form /
multi-step）都基于同一套类型扩展，task 端零改动。

## Non-goals

- 不修改任何已有 task env 的 `_pre_physics_step` / `_reset_idx` 内部逻辑
- 不引入 Manager workflow
- 不动 GRPO / 训练循环
- 不要求 task graph 为 multi-step 建模 state-conditional validity 或纯函数 transition —— 多步路径直接在真 env 上 step；env 终止则跳过该 env

## 总体架构

| 关注点 | 决策 |
|---|---|
| Wrapper 形态 | **组合（不继承）**：`ForwardDynamicsMCEnv(env, task_graph, cfg)` + `VLMForwardDynamicsMCEnv(dyn_env, vlm_cfg)` |
| 职责切分 | **env**：state I/O（`get_states / set_states / commit_states`）+ 物理 step；**task graph**：(state, action) 图拓扑（`edges / sample_state`） |
| Task 接入 | 每 task 增 1 个文件 `{task}_graph.py` 实现 `BaseTaskGraph`；env 端 override 3 个 state I/O 方法；`StateNode` 子类放 `{task}/constants.py`（共享类型） |
| 类型契约 | ABC + `@abstractmethod`。`BaseTaskGraph` 仅 2 个抽象方法（`edges` / `sample_state`）。`BaseSpatialEnv.get_states / set_states / commit_states` 默认 `NotImplementedError`，opt-in override |
| State / Action / Path | State = task 自定义 frozen dataclass（hashable）。Action = `ActionEdge(name, tensor)`，tensor 长度任意 → 多 DOF 直接支持。Path = `ActionPath(edges: tuple[ActionEdge, ...])`，`name` property 自动 join |
| Path 长度 | `ForwardDynamicsMCCfg.path_length_range: tuple[int, int] = (1, 1)`，每个 env 在 `[min, max]` 内独立采样 |
| 多步执行 | wrapper 在真 env 上逐步 `env.step`；env 终止 / 截断则该 env 标记 `valid=False`，metric 自动剔除（不引入 `next_state` 这种纯函数 transition 建模） |
| Distractor 采样 | 可插拔 `DistractorSampler` 基类。默认 `RandomDistractorSampler`；MR 已 ship hard-negative `MentalRotationNeighborDistractorSampler` |
| 渲染批量化 | 按候选槽位外循环：`env.set_states → env.commit_states → sync_and_render → capture` 一次。**总共 D + 2 次 render**（1 initial + 1 GT + D distractors，path_length 不影响渲染数：多步 `env.step` 中间 frame 丢弃，仅最后一步 capture） |
| VLM 形式 | 单字母 A/B/C/D（**MC = multiple-choice**），复用 `MultiTurnOrchestrator(max_turns=1)` |
| Gym ID | 每 task 每 mode 单独：`SpatialGym-{Task}-FD-MC-v0`（form 后缀显式预留扩展空间） |
| Cfg 边界 | `ForwardDynamicsMCCfg / VLMForwardDynamicsMCEnvCfg` 与 EnvCfg / VLMEnvCfg / AgentCfg / OrchestratorCfg **严格独立，从不嵌套** |

## 类映射表（FD-MC ↔ 原 SpatialGym）

| 新类 | 对应/类比原类 | 关系 | 备注 |
|---|---|---|---|
| `BaseDynamicsEnv` (ABC) | （新增） | sim 层契约基类 | FD-MC / future inverse / free-form 都继承 |
| `ForwardDynamicsMCEnv(BaseDynamicsEnv)` | `BaseSpatialEnv` | 组合 | `reset() → list[MCQuery]`；proxy orchestrator 接口 |
| `VLMForwardDynamicsMCEnv` | `BaseVLMEnv` | 同接口异实 | 单 turn MCQ，不继承 BaseVLMEnv |
| `ForwardDynamicsMCCfg` / `VLMForwardDynamicsMCEnvCfg` | `EnvCfg` / `VLMEnvCfg` | 独立 dataclass | 不嵌套 |
| `ForwardDynamicsMCMetrics` | `BaseTaskMetrics` | 继承 | 加 per-action accuracy；按 `valid` 过滤 |
| `BaseTaskGraph` (ABC) | （新增） | 2 抽象方法（`edges` / `sample_state`） | task 自定义图拓扑；状态 I/O 由 env 实现 |
| `ActionEdge` / `ActionPath` / `MCQuery` / `StateNode` | （新增） | 原语 | path 长度 1 即单步 |
| `MentalRotationGraph` / `MentalRotationNeighborDistractorSampler` | （新增） | `BaseTaskGraph` / `DistractorSampler` 子类 | MR 端两个 opt-in 类 |
| `RotationState` | （新增） | frozen dataclass | 放在 `mental_rotation/constants.py` 给 env / graph / sampler 共享 |
| `SpatialGym-MentalRotation-FD-MC-v0` | `SpatialGym-MentalRotation-v0` | 并列 gym ID | 同 env class，原 ID 不动 |

## 文件布局

```
source/spatial_gym_core/spatial_gym/core/
  base_env.py                  # +get_states / set_states / commit_states (NotImplementedError default)
  dynamics/
    __init__.py                # re-exports
    base.py                    # primitives + BaseTaskGraph + BaseDynamicsEnv + DistractorSampler*
    forward_mc.py              # ForwardDynamicsMCEnv(+Cfg+Metrics) + VLMForwardDynamicsMCEnv(+Cfg)
    # future:  inverse_mc.py, forward_freeform.py, ...

source/spatial_gym_figural/spatial_gym/figural/mental_rotation/
  constants.py                 # +RotationState (shared frozen dataclass)
  mental_rotation_env.py       # +get_states / set_states / commit_states overrides
  mental_rotation_graph.py     # MentalRotationGraph + MentalRotationNeighborDistractorSampler
  __init__.py                  # gym.register `SpatialGym-MentalRotation-FD-MC-v0`
  # mental_rotation_env_cfg.py 完全不动

scripts/
  run_forward_dynamics.py      # 入口脚本
```

新 task opt-in 成本：
1. `{task}/constants.py` 加 `StateNode` frozen dataclass
2. `{task}_env.py` override `get_states / set_states / commit_states`
3. `{task}_graph.py` 实现 `BaseTaskGraph.edges / sample_state`
4. `__init__.py` 加 `SpatialGym-{Task}-FD-MC-v0` gym.register（含 `task_graph_entry_point` / `fd_cfg_entry_point` / `vlm_cfg_entry_point`）

## 数据流

```
{Task}Env (existing) ─── public state I/O (get_states/set_states/commit_states) ───┐
        ▲                                                                           │
        │ env.step                                                                  │
{Task}Graph(BaseTaskGraph)  ────────────────────────────────────────────────────────┘
        │  edges, sample_state
        ▼
ForwardDynamicsMCEnv(BaseDynamicsEnv)
        │  reset() → 1 initial render + walk path × env.step + 1 GT capture
        │           + D distractor renders + per-env shuffle
        │  → list[MCQuery]  (其中 valid=False 的 env 由 metric 剔除)
        ▼
VLMForwardDynamicsMCEnv → MultiTurnOrchestrator(max_turns=1)
```

**多步 GT walk**：每个 env 独立采样 `length_i ∈ path_length_range`，max length
驱动外层 step 循环。已完成的 env 在剩余 step 走 NOOP（action 全零）。任一 env
任意 step 触发 `terminated | truncated` 即标记 `valid=False`，最终 metric 剔除。
渲染只在最后一步 capture，所以 path_length 不影响 D+2 渲染总数。

## 实现 Checklist（追踪进度）

> 进度规则：完成项 `[x]`；未完成 `[ ]`；偏差用 `(note: ...)` 追加。

### Core (shipped)

- [x] `core/dynamics/base.py` —— `StateNode / ActionEdge / ActionPath / MCQuery / BaseTaskGraph(ABC, 2 abstract) / BaseDynamicsEnv / DistractorSampler*`
- [x] `core/dynamics/forward_mc.py` —— `ForwardDynamicsMCCfg(path_length_range) / ForwardDynamicsMCEnv(walk-and-step) / VLMForwardDynamicsMCEnv / ForwardDynamicsMCMetrics(valid filter)`
- [x] `core/dynamics/__init__.py` + `core/__init__.py` —— re-exports
- [x] `core/base_env.py` —— public `get_states / set_states / commit_states`（NotImplementedError 默认）

### MentalRotation 接入 (shipped)

- [x] `mental_rotation/constants.py` —— `RotationState` 共享 frozen dataclass
- [x] `mental_rotation_env.py` —— override `get_states / set_states / commit_states`（batched index assignment）；`_pre_physics_step / _reset_idx` 不动
- [x] `mental_rotation_graph.py` —— `MentalRotationGraph(edges + sample_state)` + `MentalRotationNeighborDistractorSampler`
- [x] `__init__.py` —— `gym.register SpatialGym-MentalRotation-FD-MC-v0`

### 入口与文档 (shipped)

- [x] `scripts/run_forward_dynamics.py`
- [x] README dynamics 章节 + 本设计文档

### 端到端验证 (前置：Isaac Lab 环境)

- [ ] FD-MC 单步：`python scripts/run_forward_dynamics.py --task SpatialGym-MentalRotation-FD-MC-v0 --agent random --headless`
- [ ] FD-MC 多步：手动改 `path_length_range=(2, 3)`；预期 `query.action.name` 显示 `→` join，渲染数仍 D+2

### 其他 task opt-in (待做)

> 当前仅 MentalRotation 接入 FD-MC。下列 figural / environmental task 都需按"opt-in 成本"四步流程接入（`constants.StateNode` + env state I/O override + graph + gym.register）。每个 task 都需要 task-specific 决策（state payload、edge 集合、distractor 策略）；不是机械重复。

- [ ] **PerspectiveTaking** (`spatial_gym/figural/perspective_taking/`) —— state = `(agent_az_idx, agent_el_idx, target_az_idx, target_el_idx)` 元组；edges = 视点位移
- [ ] **ActiveClosure** (`spatial_gym/figural/active_closure/`) —— state = `(current_view, submitted_label_idx)`；edges = 视图切换 / label 提交
- [ ] **SpatialRelation** (`spatial_gym/figural/spatial_relation/`) —— state = target placement tuple；edges = 物体放置动作
- [ ] **CameraRelocalization** (`spatial_gym/environmental/camera_relocalization/`) —— state = camera SE(3)；edges = 离散位姿动作
- [ ] **NovelPathDiscovery** (`spatial_gym/environmental/novel_path_discovery/`) —— state = agent SE(2) + visited mask；edges = 导航动作

### Cross-cutting task-side conventions (待做)

> MR 不需要这两条（rotation 总是合法、状态总是会变），但其它 task 有不合法 / 无效动作的概念，必须支持下面两点。FD wrapper 已经在等这两个信号；env 没暴露就退化成"全部成功"。

- [ ] **`info["action_failed"]: Tensor[bool]` per env** —— 各 task `_pre_physics_step` / `_get_dones` 通过 `self._step_info["action_failed"] = ...` 暴露上一步是否无效（不可达 / 不合法 / 物理冲突）。失败**不**触发 `terminated / truncated`（episode 仍在跑），只是状态没推进。FD `_walk_paths` 已经把它 OR 进 `ever_invalid`，标记 `valid=False` 让 metric 剔除
- [ ] **失败时不更新渲染 buffer** —— 上一步 action_failed 时，env 的 `_get_observations` / 相机渲染**不**应返回新图，因为状态未变。否则 FD candidate 渲染会出现"换汤不换药"的图，干扰 MCQ；目前是约定，未来可以在 `BaseSpatialEnv` 侧自动 short-circuit

## 核心设计决策（已确定）

| 问题 | 决策 |
|---|---|
| State payload | task 自定义 frozen dataclass（Hashable），绝对世界系 |
| Distractor 默认 | `RandomDistractorSampler` —— hash 去重 + `max_resamples` 重采，超出报错 |
| Distractor 相机 | 强制复用 GT 相机 / 光照（统一走 `_sync_and_render()`） |
| Action arity | `tuple[float, ...]` 长度任意；多 DOF 已支持 |
| Multi-step 建模 | **不**让 graph 提供 `next_state` / `supported_edges` —— 直接 `env.step` 走真物理；终止即标记 invalid，metric 剔除。理由：避免在 graph 端复刻 `_pre_physics_step` 的状态转移逻辑（违反 Isaac Lab 单一真值源原则） |
| Wrapper 是否继承 base | **否**（组合更 modular） |
| 类型契约形式 | ABC + `@abstractmethod`（去掉 Protocol / runtime_checkable） |
| Letters | `string.ascii_uppercase`（A-Z），按 `num_distractors + 1` 切片 |
| Orchestrator | 复用 `MultiTurnOrchestrator(max_turns=1)`，不写新 orchestrator |
| State / Edge metadata 扩展 (rejected) | `frozen dataclass + Hashable` 已类型安全；`ActionEdge.name` 字符串编码足以支撑 metric 维度划分；`meta: dict` 会引入 `Any` 违反 CLAUDE.md "avoid Any" |
