# Dynamics 评估模块 — 设计文档

**日期**：2026-05-03
**状态**：草稿，待 review
**作者**：py

## 目标

在已有 SpatialGym task 之上叠加一个 **dynamics 评估模块**，测试 VLM 对 state
transition 的理解。首版实现 **forward dynamics (FD)**：给定初始场景与动作，让
VLM 从多张候选图中选出动作执行后的正确场景。

**核心抽象**：state = node，action = edge。一个 dynamics 任务就是在每个 task
自然诱导出的 (state, action) 图上的查询。所有数据类型（`StateNode`、
`ActionEdge`）与接口（`DynamicsProvider`）都围绕这个抽象展开 —— 任何"在图上
查询"的新任务都能基于同一套类型扩展，task 端不需要二次改动。

## Non-goals

- 不修改任何已有 task env 文件（包括 `BaseSpatialEnv` 和各 `{Task}Env`、
  `{Task}EnvCfg`）
- 不引入 Manager workflow
- 不动 GRPO / 训练循环

## 总体架构

| 关注点 | 决策 |
|---|---|
| Wrapper 形态 | **组合**：`ForwardDynamicsEnv(env, provider)` 与 `BaseVLMEnv(env)` 同构。不继承 `DirectRLEnv`，也不是 `gym.Wrapper` |
| Task 接入 | 每个 opt-in task **新增 1 个文件** `{task}_dynamics.py`，里面包含该 task 的 `StateNode` 子类 + `{Task}Dynamics` provider 类。env / env_cfg 文件**完全不动** |
| 类型契约 | `Protocol`（`DynamicsProvider`）—— 运行时鸭子类型 |
| State 表示 | 每个 task 用 frozen dataclass，hashable + equality 自动满足 |
| Action 表示 | `ActionEdge(name, tensor)`：text 给 VLM 看，tensor 喂 `env.step` |
| Distractor 采样 | 可插拔 `DistractorSampler` 基类；默认 `RandomDistractorSampler` 从 provider 的 `sample_state` 抽样。子类可做 hard-negative 等 |
| 渲染一致性 | 所有候选共用 GT 的相机/光照 —— 强制走 `BaseSpatialEnv._sync_and_render()` |
| 批量化 | 按候选槽位 k 外循环；每个 k 为所有 N 个 env 写入它们的第 k 个候选状态后单次 render；总共 K+1 次 render（vs per-env 串行 N×(K+1) 次） |
| VLM 形式 | A/B/C/D 单字母，复用 `MultiTurnOrchestrator` 设 `max_turns=1` |
| Gym ID | 每 task 每 mode 单独 ID：`SpatialGym-{Task}-FD-v0` |

## 文件布局

core 加 **2 个文件**，每个 opt-in task 加 **1 个文件**：

```
source/spatial_gym_core/spatial_gym/core/
  dynamics.py             # NEW: ActionEdge, FDQuery, DynamicsProvider (Protocol),
                          #      DistractorSampler, RandomDistractorSampler,
                          #      ForwardDynamicsEnv, ForwardDynamicsCfg
  vlm_dynamics_env.py     # NEW: VLMDynamicsEnv, VLMDynamicsEnvCfg

source/spatial_gym_figural/spatial_gym/figural/mental_rotation/
  mental_rotation_dynamics.py  # NEW: RotationState + MentalRotationDynamics
  __init__.py                  # EDIT: register SpatialGym-MentalRotation-FD-v0
                               #       with dynamics_entry_point kwarg
  # mental_rotation_env.py / mental_rotation_env_cfg.py — 完全不动

SpatialGym_IsaacLab/scripts/
  run_forward_dynamics.py # NEW: 入口脚本
```

新 task opt-in 的成本：**写一个 `{task}_dynamics.py`** + 在 `__init__.py` 加一次
`gym.register`。env / env_cfg 文件保持原样。core 不需要动。

## 关键接口

### `core/dynamics.py`

```python
from typing import Hashable, Protocol, runtime_checkable
from dataclasses import dataclass, field
import random

import numpy as np
import torch

from .base_env import BaseSpatialEnv

# State node 由 task 自定义。唯一约束：hashable + 支持 equality（frozen dataclass 默认满足）。
StateNode = Hashable


@dataclass(frozen=True)
class ActionEdge:
    """One state-changing action: text shown to the VLM + tensor row fed to env.step."""
    name: str                                     # e.g. "turntable 2"
    tensor: tuple[float, ...]                     # row matching env.action_space


@dataclass
class FDQuery:
    """Forward-dynamics multiple-choice query for a single env."""
    initial_image: np.ndarray
    action: ActionEdge
    candidate_images: list[np.ndarray]            # length = 1 + num_distractors
    candidate_states: list[StateNode]             # parallel to candidate_images
    correct_index: int                            # GT index after shuffle


@runtime_checkable
class DynamicsProvider(Protocol):
    """Per-task dynamics capability. One instance per env, defined in {task}_dynamics.py."""

    def get_state(self, env_idx: int) -> StateNode: ...

    def set_state(self, env_idx: int, s: StateNode) -> None:
        """Update env's state buffer at env_idx (no sim write)."""

    def commit_to_sim(self, env_indices: Sequence[int]) -> None:
        """Flush buffered states for these envs to sim. Caller renders next."""

    def edges(self) -> list[ActionEdge]: ...
    def sample_state(self, env_idx: int, rng: random.Random) -> StateNode: ...


@dataclass
class DistractorSamplerCfg:
    num_distractors: int = 3
    max_resamples: int = 20                       # dedup retry budget


class DistractorSampler:
    """Override `sample` for hard-negative / bucketed strategies."""

    def __init__(self, cfg: DistractorSamplerCfg) -> None: ...

    def sample(
        self, provider: DynamicsProvider, env_idx: int,
        s: StateNode, gt_next: StateNode, rng: random.Random,
    ) -> list[StateNode]: ...


class RandomDistractorSampler(DistractorSampler):
    """Default sampler: random states from provider.sample_state, dedup against {s, gt_next}."""


@dataclass
class ForwardDynamicsCfg:
    sampler_cfg: DistractorSamplerCfg = field(default_factory=DistractorSamplerCfg)
    sampler_cls: type[DistractorSampler] = RandomDistractorSampler

    def task_settings(self) -> dict: ...           # for orchestrator metadata


class ForwardDynamicsEnv:
    """Tensor/sim-level FD wrapper. Produces one FDQuery per env per `reset()`.

    Proxies `create_metrics() / episode_info() / cfg.task_settings()` so the
    existing `MultiTurnOrchestrator` works unchanged when it accesses
    `vlm_env.env.X`.
    """

    def __init__(
        self,
        env: BaseSpatialEnv,
        provider: DynamicsProvider,
        cfg: ForwardDynamicsCfg,
    ) -> None: ...

    def reset(self) -> list[FDQuery]: ...

    @property
    def num_envs(self) -> int: ...

    @property
    def task_name(self) -> str: ...

    def create_metrics(self) -> "ForwardDynamicsMetrics": ...
    def episode_info(self) -> dict: ...            # {"correct_index": [...], "action_name": [...]}


class ForwardDynamicsMetrics:
    """Extends BaseTaskMetrics: success-rate, per-action accuracy."""
```

### `core/vlm_dynamics_env.py`

```python
@dataclass
class VLMDynamicsEnvCfg:
    system_prompt_template: str = (
        "Given the initial scene and an action, pick the image showing the "
        "scene AFTER the action. Reply with one letter."
    )
    letters: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")


class VLMDynamicsEnv:
    """VLM-facing wrapper around any *DynamicsEnv. Single-turn multiple choice.

    Reuses MultiTurnOrchestrator with max_turns=1.
    """

    def __init__(self, dyn_env: ForwardDynamicsEnv, cfg: VLMDynamicsEnvCfg) -> None: ...

    def reset(self) -> tuple[dict, dict]: ...
    def step(self, text_actions: list[str]) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor, dict]: ...

    # MultiTurnOrchestrator 接口：num_envs, null_action, action_set, task_name, get_system_prompt
```

### Task 端契约

每个 opt-in task 写一个 `{task}_dynamics.py`：

```python
# mental_rotation/mental_rotation_dynamics.py
from dataclasses import dataclass
import random

from spatial_gym.core.dynamics import ActionEdge
from .mental_rotation_env import MentalRotationEnv


@dataclass(frozen=True)
class RotationState:
    """StateNode for mental rotation: world-frame quaternion (wxyz)."""
    quat: tuple[float, float, float, float]


class MentalRotationDynamics:
    """DynamicsProvider for MentalRotation. Reads/writes env state, enumerates action edges."""

    def __init__(self, env: MentalRotationEnv) -> None:
        self.env = env

    def get_state(self, env_idx: int) -> RotationState: ...
    def set_state(self, env_idx: int, s: RotationState) -> None: ...
    def edges(self) -> list[ActionEdge]: ...
    def sample_state(self, env_idx: int, rng: random.Random) -> RotationState: ...
```

Provider 与 env 不在同一文件。Provider 直接读写 env 内部缓冲（如
`self.env._current_quat`、`self.env._write_poses(...)`） —— 这是有意为之的紧耦合：
provider 与 env 在概念上同属一个 task，跨文件 private 访问在 Python 中是可接受的
惯例，此处不视为破坏封装，而是把 dynamics 关注点从 env 类中干净拆出。

### Gym 注册

```python
# mental_rotation/__init__.py
gym.register(
    id="SpatialGym-MentalRotation-FD-v0",
    entry_point=f"{__name__}.mental_rotation_env:MentalRotationEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mental_rotation_env_cfg:MentalRotationEnvCfg",
        "dynamics_entry_point": f"{__name__}.mental_rotation_dynamics:MentalRotationDynamics",
        "fd_cfg_entry_point": "spatial_gym.core.dynamics:ForwardDynamicsCfg",
        "vlm_cfg_entry_point": "spatial_gym.core.vlm_dynamics_env:VLMDynamicsEnvCfg",
        "random_cfg_entry_point": "spatial_gym.core.agents.random_agent:RandomAgentCfg",
        "api_cfg_entry_point": "spatial_gym.core.agents.api_agent:APIAgentCfg",
    },
)
```

入口脚本通过 `gym.spec(task_id).kwargs["dynamics_entry_point"]` 解析 provider
类，实例化后传给 `ForwardDynamicsEnv`。原 `SpatialGym-MentalRotation-v0`
继续存在，互不影响。

## 数据流

```
                ┌──────────────────────────────┐
                │   BaseSpatialEnv (tensor)    │   完全不动
                └──────────────┬───────────────┘
                               │
                               ▼
                ┌──────────────────────────────┐
                │  {Task}Env (existing class)  │   完全不动
                └──────────────┬───────────────┘
                               │  reads/writes env internals
                               │  (e.g. env._current_quat)
                               ▼
                ┌──────────────────────────────┐
                │   {Task}Dynamics provider    │   新文件
                │  (StateNode + ActionEdge     │   {task}_dynamics.py
                │   adapter for this task)     │
                └──────────────┬───────────────┘
                               │ get_state / set_state /
                               │ edges / sample_state
                               ▼
         ┌─────────────────────────────────────────────┐
         │          ForwardDynamicsEnv (wrapper)        │
         │  reset() per env i：                          │
         │    1. s_init = provider.sample_state(i)      │
         │    2. provider.set_state(i, s_init); render  │
         │    3. e = rng.choice(provider.edges())       │
         │    4. env.step(action_tensor); render        │
         │    5. s_next = provider.get_state(i)         │
         │    6. D = sampler.sample(s_init, s_next, K)  │
         │    7. for d in D: provider.set_state+render  │
         │    8. shuffle [gt, *D]; build FDQuery        │
         │  返回 list[FDQuery]，每 env 一条              │
         └────────────────────┬────────────────────────┘
                              │
                              ▼
         ┌─────────────────────────────────────────────┐
         │           VLMDynamicsEnv (wrapper)           │
         │  reset(): 把 FDQuery 格式化成 A/B/C/D + 图    │
         │  step():  解析单字母 → 输出 success Tensor    │
         └────────────────────┬────────────────────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │ MultiTurnOrchestrator│   max_turns=1
                   └──────────────────────┘
```

**渲染批量化**：不按 env 串行，而是按候选槽位外循环。每一轮：对所有 N 个 env
通过 `provider.set_state` 写好 buffer → `provider.commit_to_sim(env_indices)`
一次性 flush → `env._sync_and_render()` 一次。三类 pass：

- 1 次：initial 图（render s_init for all envs）
- 1 次：GT next 图（`env.step(action_tensor)` 自带 render）
- K 次：每个 distractor 槽位 1 次

总共 **K + 2** 次 render pass，比 per-env 串行 N×(K+2) 次快 N 倍。

## 已确定的设计点

| 问题 | 决策 |
|---|---|
| State payload 类型 | 每 task 一个 frozen dataclass，定义在 `{task}_dynamics.py`。Hashable + equality 自动获得 |
| State 语义 | 绝对世界系（与现有 `_current_quat` 一致），不强制做相对 init 的 delta |
| Distractor 数量 | 配置项 `DistractorSamplerCfg.num_distractors`，默认 3（4 选 1） |
| Distractor 去重 | 必须：基于 hash，最多重采 `max_resamples` 次，超出则报错 |
| Distractor 来源（默认） | 完全随机 state，走 `provider.sample_state`。Hard-negative 等留给子类 |
| Distractor 相机 | 强制复用 GT 相机/光照（统一走 `_sync_and_render()`） |
| 渲染策略 | 批量（按候选槽位 K+1 pass） |
| Action 选择 | Task 端显式声明：`provider.edges()` 排除 noop / done / 多步终止类 |
| Action 离散化 | Task 自己决定。MR：`(roll/tilt/turntable) × {±1, ±2, ±3}` 共 18 条 edge |
| Provider 归属 | 独立类、独立文件 `{task}_dynamics.py`；env / env_cfg 零修改 |
| Provider ↔ env 耦合 | Provider 直接读写 env 私有缓冲；同 task 内的紧耦合在 Python 中接受 |
| `BaseSpatialEnv` 是否动 | 否。通过 `Protocol` 鸭子类型识别 provider |
| VLM 选项格式 | A/B/C/D 字母，agent 单字母回复 |
| Orchestrator | 复用 `MultiTurnOrchestrator(max_turns=1)`，不写新 orchestrator |
| Gym ID | 每 task 每 mode 单独 ID：`SpatialGym-{Task}-FD-v0` |

## 可扩展性

整个模块围绕 `StateNode` / `ActionEdge` 两个 graph 原语展开。一个 task 的
provider 一旦实现，它就把这个 task 的 (state, action) 图暴露给了 core 层。任何
"在图上查询"的新任务（不限于 FD）都可以作为新的 `*DynamicsEnv` 类加进
`core/dynamics.py`，复用同一组 provider —— task 端**零修改**。

新 task 接入也对称简单：写一个 `{task}_dynamics.py`，注册一次 gym ID。

## MVP 不做

- Hard-negative distractor 策略（接口预留，无实现）
- 跨 query 的渲染缓存
- 超出"per-env 二元 success"的 metrics（之后扩 `BaseTaskMetrics`）

## 实现顺序

1. `core/dynamics.py` —— 类型、Protocol、`ForwardDynamicsEnv`、`ForwardDynamicsMetrics`、`RandomDistractorSampler`、cfg
2. `core/vlm_dynamics_env.py` —— A/B/C/D 多选 wrapper + cfg
3. `mental_rotation/mental_rotation_dynamics.py` —— `RotationState` + `MentalRotationDynamics`
4. `mental_rotation/__init__.py` —— 注册 `SpatialGym-MentalRotation-FD-v0`
5. `scripts/run_forward_dynamics.py` —— 入口脚本
6. 用 `RandomAgent` 端到端 smoke test
7. 更新 `README.md`：FD 用法 + 新 task opt-in 的 contract

## 实现 Checklist

### Phase 1 —— core 层
- [x] `core/dynamics.py`：`StateNode` 别名、`ActionEdge`、`FDQuery`
- [x] `core/dynamics.py`：`DynamicsProvider` Protocol（含 `commit_to_sim`）
- [x] `core/dynamics.py`：`DistractorSamplerCfg`、`DistractorSampler`、`RandomDistractorSampler`（hash 去重 + max_resamples）
- [x] `core/dynamics.py`：`ForwardDynamicsCfg`（含 `task_settings()`）
- [x] `core/dynamics.py`：`ForwardDynamicsEnv`（reset → list[FDQuery]，K+2 batched render，proxy create_metrics/episode_info/cfg/task_name）
- [x] `core/dynamics.py`：`ForwardDynamicsMetrics`（extends BaseTaskMetrics，加 per-action accuracy）
- [x] `core/vlm_dynamics_env.py`：`VLMDynamicsEnvCfg`（letters、system_prompt_template、letters 长度校验）
- [x] `core/vlm_dynamics_env.py`：`VLMDynamicsEnv`（reset 把 FDQuery 格式化成 obs；step 解析单字母）
- [x] `core/__init__.py`：导出新 symbol

### Phase 2 —— MentalRotation 接入
- [x] `mental_rotation_dynamics.py`：`RotationState`（frozen dataclass，wxyz tuple[float,4]，半球归一化避免 q vs −q）
- [x] `mental_rotation_dynamics.py`：`MentalRotationDynamics` 实现 `get_state / set_state / commit_to_sim / edges / sample_state`
- [x] `mental_rotation_dynamics.py`：`edges()` = 3 axis × 6 multipliers (±1,±2,±3) = 18 edges，排除 `done`
- [x] `mental_rotation/__init__.py`：注册 `SpatialGym-MentalRotation-FD-v0`，加 `dynamics_entry_point` / `fd_cfg_entry_point` / `vlm_cfg_entry_point` kwargs

### Phase 3 —— 入口与文档
- [x] `scripts/run_forward_dynamics.py`：argparse + AppLauncher + gym.spec resolve provider/cfg
- [ ] 端到端 smoke test：`python scripts/run_forward_dynamics.py --task SpatialGym-MentalRotation-FD-v0 --agent random --headless` (note: 需用户在 Isaac Lab 环境运行；syntax 已校验通过)
- [x] `README.md`：FD 用法段落 + 新 task opt-in 契约说明

### 进度追踪规则
- 完成一项 → 把 `[ ]` 改为 `[x]`
- 发现 issue / 调整 → 在该项后加 `(note: ...)`
- 全部完成后此 checklist 与 "实现顺序" 段保留作为历史记录
