# Dynamics 评估模块 — 设计文档

**日期**：2026-05-03
**状态**：草稿，待 review
**作者**：py

## 目标

在已有 SpatialGym task 之上叠加一个 **dynamics 评估模块**，用于测试 VLM 对
state transition 的理解。本轮 scope：**forward dynamics (FD)**，多选题形式。
设计上要求 **inverse dynamics (ID)** 与未来的 graph-based 查询（trajectory、
planning）能用最少的代码扩展进来。

图论抽象：**state = node, action = edge**。一个 dynamics task 就是在 SpatialGym
env 诱导出的 (node, edge) 图上的查询。

## Non-goals

- 不修改现有 task env 的行为
- 不引入新的 Manager-style 抽象，保持 Direct workflow
- 不动 GRPO / 训练循环

## 总体方案

| 关注点 | 决策 |
|---|---|
| Wrapper 形态 | **组合**：`ForwardDynamicsEnv(env)`，与 `BaseVLMEnv(env)` 同构。不是 `gym.Wrapper`，也不继承 `BaseSpatialEnv` |
| Task 接入方式 | **方案 C**：每个 opt-in task 的 env 类只新增**一个 lazy property `dynamics`**，返回该 task 自己的 `{Task}Dynamics` provider 类（与 env 同文件）。Provider 类承载所有 dynamics 逻辑 |
| 类型契约 | `Protocol`（`DynamicsProvider`）—— 运行时鸭子类型 + Protocol check，不通过则报清晰错误 |
| State 表示 | 每个 task 在自己的 env 文件里定义一个 frozen dataclass（hashable + equality 自动满足） |
| Action 表示 | `ActionEdge(name, tensor)` —— task 显式声明哪些 action 是 state-changing |
| Distractor 采样 | 可插拔 `DistractorSampler` 基类；默认 `RandomDistractorSampler`，从 task 的 `sample_state` 抽样。子类可做 hard-negative 等 |
| 渲染 | 所有候选共用 GT 的 camera/lighting —— 通过统一走 `BaseSpatialEnv._sync_and_render()` 强制保证 |
| Vectorize | **批渲染**：以候选槽位 k 为外循环，每个 k 写入所有 env 的第 k 个候选 state，单次 render。每条 query 总共 K+1 次 render |
| VLM 形式 | A/B/C/D 多选，agent 输出单字母。复用 `MultiTurnOrchestrator`，`max_turns=1` |
| Gym 注册 | 每个 task 每个 mode 单独 ID，例如 `SpatialGym-MentalRotation-FD-v0` |

## 文件布局

core 只新增 **2 个文件**，每个 opt-in task **0 个新文件**（仅在已有 env 文件里加内容、`__init__.py` 加一次 register）：

```
source/spatial_gym_core/spatial_gym/core/
  dynamics.py             # 新增：ActionEdge, FDQuery, DynamicsProvider (Protocol),
                          #       ForwardDynamicsEnv, ForwardDynamicsCfg,
                          #       DistractorSampler, RandomDistractorSampler
  vlm_dynamics_env.py     # 新增：VLMDynamicsEnv, VLMDynamicsEnvCfg
                          #       （把 FDQuery 格式化成 A/B/C/D 多选）

source/spatial_gym_figural/spatial_gym/figural/mental_rotation/
  mental_rotation_env.py  # 编辑：+ RotationState dataclass
                          #       + MentalRotationDynamics 类
                          #       + MentalRotationEnv.dynamics property（5 行）
  __init__.py             # 编辑：+ gym.register("SpatialGym-MentalRotation-FD-v0", ...)

SpatialGym_IsaacLab/scripts/
  run_forward_dynamics.py # 新增：argparse + AppLauncher + 组装 pipeline + 跑 orchestrator
```

未来任何 task opt-in：在它的 `{task}_env.py` 里加一个 `{Task}Dynamics` 类 + 一个
property，再在 `__init__.py` 加一次 register 即可。core 完全不需要改。

## 关键接口

### `core/dynamics.py`

```python
# State 由 task 自定义；唯一约束是 hashable 且支持 equality。
StateNode = Hashable                              # 类型别名

@dataclass(frozen=True)
class ActionEdge:
    """One state-changing action. tensor matches env.action_space layout."""
    name: str                                     # text shown to VLM (e.g. "turntable 2")
    tensor: tuple[float, ...]                     # row to feed env.step

@dataclass
class FDQuery:
    """One forward-dynamics multiple-choice query (per env)."""
    initial_image: np.ndarray                     # state s
    action: ActionEdge                            # action a
    candidate_images: list[np.ndarray]            # len = 1 + num_distractors
    candidate_states: list[StateNode]             # parallel to candidate_images
    correct_index: int                            # index of GT s' in candidates

@runtime_checkable
class DynamicsProvider(Protocol):
    """Per-task dynamics capability. Lives as a class beside its {Task}Env."""
    def get_state(self, env_idx: int) -> StateNode: ...
    def set_state(self, env_idx: int, s: StateNode) -> None: ...
    def action_set(self) -> list[ActionEdge]: ...
    def sample_state(self, env_idx: int, rng: random.Random) -> StateNode: ...

@runtime_checkable
class HasDynamics(Protocol):
    """An env that exposes a dynamics provider via .dynamics."""
    dynamics: DynamicsProvider

@dataclass
class DistractorSamplerCfg:
    num_distractors: int = 3
    max_resamples: int = 20                       # for dedup retry

class DistractorSampler:
    """Override `sample` for difficulty strategies (hard-negative, bucketed, ...)."""
    def __init__(self, cfg: DistractorSamplerCfg) -> None: ...
    def sample(
        self, provider: DynamicsProvider, env_idx: int,
        s: StateNode, gt_next: StateNode, rng: random.Random,
    ) -> list[StateNode]: ...

class RandomDistractorSampler(DistractorSampler):
    """Default: draws from provider.sample_state, dedup against {s, gt_next}."""

@dataclass
class ForwardDynamicsCfg:
    sampler_cfg: DistractorSamplerCfg = field(default_factory=DistractorSamplerCfg)
    sampler_cls: type[DistractorSampler] = RandomDistractorSampler

class ForwardDynamicsEnv:
    """Tensor/sim-level FD wrapper; produces one FDQuery per env per `reset()`."""
    def __init__(self, env: HasDynamics, cfg: ForwardDynamicsCfg) -> None: ...
    def reset(self) -> list[FDQuery]: ...
    @property
    def num_envs(self) -> int: ...
```

### `core/vlm_dynamics_env.py`

```python
@dataclass
class VLMDynamicsEnvCfg:
    system_prompt_template: str = (
        "Given the initial scene and an action, pick the image showing the "
        "scene AFTER the action. Reply with one letter: A, B, C, or D."
    )
    letters: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")

class VLMDynamicsEnv:
    """VLM-facing wrapper around ForwardDynamicsEnv (or any *DynamicsEnv).

    Single-turn: `step()` parses the agent's letter choice and reports per-env
    success. Reuses MultiTurnOrchestrator with max_turns=1.
    """
    def __init__(self, fd_env: ForwardDynamicsEnv, cfg: VLMDynamicsEnvCfg) -> None: ...
    def reset(self) -> tuple[dict, dict]: ...
    def step(self, text_actions: list[str]) -> tuple[dict, Tensor, Tensor, Tensor, dict]: ...
    # 满足 MultiTurnOrchestrator 接口的辅助属性/方法：
    #   .num_envs, .null_action, .action_set, .task_name, .get_system_prompt
```

### Task 端契约（每个 opt-in task 实现）

在已有的 `{task}_env.py` 里：

```python
@dataclass(frozen=True)
class RotationState:                              # task-private state
    quat: tuple[float, float, float, float]       # wxyz, hashable

class MentalRotationDynamics:
    """All dynamics-related logic for MR — single responsibility."""

    def __init__(self, env: "MentalRotationEnv") -> None:
        self.env = env

    def get_state(self, env_idx: int) -> RotationState: ...
    def set_state(self, env_idx: int, s: RotationState) -> None: ...
    def action_set(self) -> list[ActionEdge]: ...
    def sample_state(self, env_idx: int, rng: random.Random) -> RotationState: ...


class MentalRotationEnv(BaseSpatialEnv):
    # ... existing code unchanged ...

    @property
    def dynamics(self) -> MentalRotationDynamics:
        if not hasattr(self, "_dynamics"):
            self._dynamics = MentalRotationDynamics(self)
        return self._dynamics
```

env 类**仅新增 5 行**（一个 lazy property），其余所有 dynamics 逻辑都在
`{Task}Dynamics` 类里。Provider 与 env 同文件，可以直接读 `self.env._current_quat`
等，无需破坏封装。

## 数据流

```
                    ┌────────────────────────────┐
                    │   BaseSpatialEnv (tensor)  │  完全不动
                    └──────────────┬─────────────┘
                                   │
                                   ▼
         ┌─────────────────────────────────────────────┐
         │           {Task}Env (existing class)         │
         │   + .dynamics  →  {Task}Dynamics provider    │
         │     （唯一新增的 5 行）                        │
         └──────────────────────┬──────────────────────┘
                                │ provider.get_state / set_state /
                                │ action_set / sample_state
                                ▼
         ┌─────────────────────────────────────────────┐
         │          ForwardDynamicsEnv (wrapper)        │
         │  reset() per env i：                          │
         │    1. s_init = provider.sample_state(i)      │
         │    2. provider.set_state(i, s_init); render  │
         │    3. a = rng.choice(provider.action_set())  │
         │    4. env.step(action_tensor); render        │
         │    5. s_next = provider.get_state(i)         │
         │    6. D = sampler.sample(s_init, s_next, K)  │
         │    7. for d in D: provider.set_state+render  │
         │    8. shuffle [gt, *D]; build FDQuery        │
         │  返回：list[FDQuery]，每 env 一条             │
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
                   │ MultiTurnOrchestrator│  max_turns=1
                   └──────────────────────┘
```

**渲染批量化**（步骤 7）：不按 env 串行，而是按候选槽位 k ∈ {0..K} 外循环。每个 k：
对所有 N 个 env 写入它们的第 k 个候选 state，然后单次 `_sync_and_render()`。
总共 K+1 次 render pass，比 per-env 串行快 N 倍。

## 已确定的设计点

| 问题 | 决策 |
|---|---|
| State payload 类型 | 每个 task 用一个 **frozen dataclass**，inline 在 `{task}_env.py`。Hashable + equality 自动获得 |
| State 语义 | 绝对世界系（与现有 `_current_quat` 一致），不强制做相对 init 的 delta |
| Distractor 数量 | 配置项 `DistractorSamplerCfg.num_distractors`，默认 3（4 选 1） |
| Distractor 去重 | 必须：基于 hash，最多重采 `max_resamples` 次，超出则报错 |
| Distractor 来源（默认） | **完全随机** state，走 `provider.sample_state`。"1 步邻居"等 mining 留给子类 |
| Distractor 相机 | **强制复用** GT 相机/光照（统一走渲染管线，不调 task 自己的相机移动逻辑） |
| 渲染策略 | **批量**（按候选槽位 K+1 pass） |
| Action 选择 | Task 端**显式声明**可用 action：`provider.action_set()` 排除 noop / done / 多步终止类 |
| Action 离散化 | Task 自己决定。MR：`(roll/tilt/turntable) × {±1, ±2, ±3}` 共 18 条 edge |
| Provider 归属 | **方案 C**：与 env 同文件、独立类，env 用 lazy property 暴露 |
| Base 是否动 | **否**。`BaseSpatialEnv` 完全不动；通过 Protocol 鸭子类型识别 |
| VLM 选项格式 | A/B/C/D 字母，agent 单字母回复 |
| Orchestrator | **复用** `MultiTurnOrchestrator(max_turns=1)`，不写新 orchestrator |
| Gym ID | 每 task 每 mode 单独 ID：`SpatialGym-{Task}-FD-v0` |

## 未来扩展：ID 及之后

新增 `InverseDynamicsEnv`：
- `core/dynamics.py`：加 `IDQuery(initial_image, next_image, candidate_actions, correct_index)` 与 `InverseDynamicsEnv` 类
- `core/vlm_dynamics_env.py`：可选地泛化 prompt 模板，或加一个新的 format helper
- **task 端零修改** —— 同一套 `DynamicsProvider` 接口同时支撑 FD/ID

Trajectory / planning 等新查询同样作为新的 `*DynamicsEnv` 类接入，复用同一 provider。

## MVP 不做

- Hard-negative distractor 策略（接口预留，无实现）
- 跨 query 的渲染缓存
- Inverse dynamics（接口 ready，无实现）
- 超出"per-env 二元 success"的 metrics（之后扩 `BaseTaskMetrics`）

## 实现顺序

1. `core/dynamics.py` —— 类型、Protocol、`ForwardDynamicsEnv`、`RandomDistractorSampler`、cfg
2. `core/vlm_dynamics_env.py` —— A/B/C/D 多选 wrapper + cfg
3. `MentalRotationEnv` —— 加 `RotationState` + `MentalRotationDynamics` + `dynamics` property
4. `mental_rotation/__init__.py` —— 注册 `SpatialGym-MentalRotation-FD-v0`
5. `scripts/run_forward_dynamics.py` —— 入口脚本
6. 用 `RandomAgent` 端到端 smoke test
7. 更新 `README.md`：FD 用法 + 新 task opt-in 的 contract
