# 目录结构与现有代码适配

## 1. 仓库整体布局

```
SpatialGym/
├── SpatialGym_IsaacLab/                 ← 现有
│   └── source/spatial_gym_core/spatial_gym/
│       ├── __init__.py                  ← pkgutil.extend_path → 跨 sibling 共享 namespace
│       ├── protocol.py                  ← pure-Python 契约层（≤ 150 行）。包含：
│       │                                 - 常量: IMAGE_PLACEHOLDER, NOOP
│       │                                 - 类型: MessageContent / Message / Conversation
│       │                                         / VLMAgent (Protocol) / TurnRecord
│       │                                 - 工厂: build_user_content / init_conversation
│       │                                         / append_user / append_assistant
│       │                                         / make_turn_record  ← schema 唯一来源
│       │                                 不依赖 isaaclab — train 单独 import 此文件
│       └── core/                        ← Isaac Lab heavy。从 protocol 拿契约后 re-export，
│                                         所有现有 caller 0 改动
│
├── SpatialGym_RLTraining/               ← 新增（sibling extension）
│   ├── pyproject.toml
│   ├── README.md
│   ├── scripts/
│   │   └── train_grpo.py                ← 训练入口（AppLauncher → verl_runner.main）
│   ├── configs/
│   │   ├── _base/grpo_base.yaml         ← 跨 task 公共字段
│   │   └── grpo_mental_rotation.yaml    ← 每 task 一份
│   ├── source/spatial_gym_train/spatial_gym/train/
│   │   ├── __init__.py                  ← 公开 API: SpatialGymVecEnv / Rollout /
│   │   │                                  RolloutCollector / TrainRewardCfg /
│   │   │                                  compute_trajectory_reward / make_vlm_env
│   │   ├── gym_adapter.py               ← BaseVLMEnv → SpatialGymVecEnv
│   │   ├── rollout_collector.py         ← multi-turn rollout → list[Rollout] (text-level)
│   │   ├── reward.py                    ← TrainRewardCfg + compute_trajectory_reward
│   │   └── verl_runner.py               ← verl glue（唯一 import verl 的文件，stub）
│   └── tests/{conftest.py, test_gym_adapter.py, test_reward.py, test_rollout_collector.py}
│
├── docs/training/                       ← 本目录
└── outputs/train/{task}/{run_id}/       ← gitignored
```

## 2. 现有代码需要适配什么？

**短答：基本不需要。** 详细审视如下：

| 现有模块 | 是否改动 | 说明 |
|---|---|---|
| `BaseSpatialEnv` ([base_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/base_env.py)) | ❌ 不改 | 已是纯 tensor env；K×B `_variation_ids` 已对齐 GRPO group；`_reset_idx` 自动 partial-reset 已支持 |
| `BaseVLMEnv` / `BaseMultiTurnVLMEnv` ([vlm_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/vlm_env.py)) | ❌ 不改 | 接口已是 Gymnasium-style `reset/step`，`text_actions → tensor` 转换已完备 |
| `MultiTurnOrchestrator` ([orchestrator.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/orchestrator.py)) | ⚠️ class 不动 / pure helper 抽出 | orchestrator class 仅 eval 用；其 module-level pure helper（`_build_user_content` 等）+ 跨层 dataclass（`Conversation` / `Message` / `TurnRecord` 等）+ 常量（`IMAGE_PLACEHOLDER` / `NOOP`）抽到 [`spatial_gym/protocol.py`](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py)（namespace-root 纯 Python 契约层），orchestrator + train 共享 import — train **不复制**。原 `core.*` 符号点全部从 protocol re-export，**所有现有 caller 0 改动**。 |
| `VLMAgent` / `APIAgent` ([agents/](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/agents/)) | ❌ 不改 | training 不用 agent 抽象，直接走 verl rollout worker |
| Task envs（mental_rotation 等） | ❌ 不改 | 完全 task-agnostic |
| `metrics.py`, `trajectory_logging.py` | ❌ 不改 | training 用 verl 自己的 logging；eval 仍走现有 |

**唯一可能要做的事**：验证 `_reset_idx(env_ids)` 在同一 `variation_id` 下产生**相同初始状态**（GRPO 同组 rollout 应从同一 prompt 出发）。这是测试，不是改动。如果某个 task 不满足，那是 task 自身的 bug 应该单独 fix，不影响整体设计。

### 关键洞察：现有架构天然适合 RL

| 现有特性 | RL 训练对应需求 |
|---|---|
| K×B parallelism（`num_envs = K × B`） | GRPO group：K 个 unique prompt × B 个 rollout/prompt |
| `_variation_ids = env_id // B` | 同一 group 内的 B 个 env 共享 prompt |
| `BaseVLMEnv.step(text_actions) → obs, rew, term, trunc, info` | verl rollout worker 期望的 callable 接口 |
| `obs["image"]` 是 GPU tensor | vLLM `MultiModalData` 可直接消费（同进程零拷贝） |
| `info["parsed_actions"]` 已提供 | reward 可以基于 format compliance 计算 |
| `terminated` / `truncated` 区分 | trainer 区分 success terminal vs max-turn cutoff |

这就是为什么 in-process + thin adapter 是正确路线 — 90% 的工作 you've already done.

## 3. 模块职责（每个文件 ≤ 200 行）

### `gym_adapter.py` — 接口适配器
**唯一职责**：把 `BaseVLMEnv` 暴露成 verl 期望的 batched env 接口。

```python
class SpatialGymVecEnv:
    """Wrap BaseVLMEnv into a batched env API for trainers.
    Adds no logic — batches reset/step, tracks active mask, seeds system prompt.
    """
    def __init__(self, vlm_env: BaseVLMEnv) -> None: ...
    def reset(self) -> tuple[BatchedObs, dict]: ...
    def step(self, text_actions: list[str]) -> StepResult: ...
    @property
    def num_envs(self) -> int: ...
    @property
    def system_prompt(self) -> str: ...
```

**禁止依赖**：verl, openrlhf, trl, ray, `spatial_gym.core` 的 Isaac-Lab-heavy 模块（base_env / scenes 等）
**允许依赖**：`spatial_gym.protocol`（轻量契约层）+ `spatial_gym.core.vlm_env`（TYPE_CHECKING-only）

### `rollout_collector.py` — multi-turn rollout 主循环

**唯一职责**：拥有 multi-turn 循环（policy → `env.step` → 拼接 conversation → policy → …），输出 **text-level** `Rollout` dataclass 供 `verl_runner` 接管 tokenization。

```python
# 复用 spatial_gym.protocol.TurnRecord 形状（已含 turn / raw_text / parsed_action /
# reward / terminated / truncated / success）— train 不另起新类。
# turns 字段经 protocol.make_turn_record() 构造，与 orchestrator 写 trajectory log
# 的格式同源（让 analyze.py 两边通用）。

@dataclass
class Rollout:
    env_idx: int
    variation_id: int          # GRPO group id = env_idx // num_repeats
    conversation: Conversation # 完整 system + 多轮 user/assistant
    turns: list[dict]          # protocol.make_turn_record(...)
    reward: float              # compute_trajectory_reward(turns, TrainRewardCfg)
    success: bool
    turn_count: int
    info: dict = field(default_factory=dict)

VLMCallable = Callable[[list[Conversation]], list[str]]

class RolloutCollector:
    def __init__(self, env: SpatialGymVecEnv, reward_cfg: TrainRewardCfg) -> None: ...
    def collect(self, vlm: VLMCallable, max_turns: int) -> list[Rollout]: ...
```

**关键设计**：
- `vlm` 签名是 `list[Conversation] → list[str]`，抽掉 vLLM / HF / verl / Ray 的细节。collector 不知道 backend；可以是 `VLMAgent.act` 也可以是 vLLM batched-generate。
- **Token-level 字段（`prompt_ids` / `response_ids` / `response_log_probs` / `response_mask`）不在这一层**。Tokenization、KV-cache 共享、log-prob 都留在 verl 自带的 rollout worker 里 — collector 只产 text-level rollouts，`verl_runner` 的 `AgentLoopBase` 子类负责 tokenize 并组成 GRPO batch。这条边界让：
  1. collector 单测无需 HF tokenizer；
  2. 不与 verl 内部 token 处理出现两份实现 drift；
  3. 后续切 sglang / OpenRLHF 时 collector 不动。
- **Inactive env**：done 的 env 在后续 turn 由 `SpatialGymVecEnv` 用 `null_action=NOOP` 填充（caller-safe — 即使外面忘了发 null，wrapper 也会补），不进 conversation；K×B group 大小整段 rollout 内保持不变。**只有 active env 的 turn 写进 trajectories**，所以 reward.py 的 format penalty 不会把 inactive-env filler 误判为 parse failure。
- **变 variation_id**：collector 通过 `SpatialGymVecEnv.variation_id(env_idx)` 读取，wrapper 又透传给 `env.cfg.num_repeats` — 单一信息源。
- **Schema 唯一源**：每 turn 字典经 `protocol.make_turn_record()` 构造，orchestrator 和 collector 共享同一函数 — 永远不可能 drift。

### `reward.py` — trajectory-level reward shaping（与 env._get_rewards 互补）

#### 两层 switch（scalable + modular 的关键）

同一 task 通常有多种 reward 配方（sparse / dense distance / potential / ...）。设计目标：加新 reward 变体 = 加一个函数 + 注册一行，不碰 base class、不碰 wrapper、不碰 train 层。

| 层 | 拥有者 | 切换方式 | 范畴 |
|---|---|---|---|
| **Env-side registry** | task-specific（每 task） | `cfg.reward_name: str` 选 task 自己 registry 中的一项 | sim-aware atom：success / 距离 / 进度 / potential |
| **Train-side composition** | task-agnostic（`train/reward.py`） | `TrainRewardCfg` 标量权重 | trajectory-level：success bonus / format penalty / step penalty / 是否启用 env atom |

最终 scalar reward 由 collector 调用 train-side 聚合函数，对一条 rollout 内的 env atoms 和 trajectory shaping 求加权和。

#### 设计哲学

- **Scalable** — 加 reward 变体 = 加一个 pure function + registry 一行；core 接口不动
- **Modular** — env 侧只暴露 sim atom；train 侧只做 trajectory aggregation；两层不互相依赖
- **Config-driven** — reward 切换走 Hydra-style override（`env.reward_name=…` / `train.w_env=…`），不靠 swap class
- **Eval/train consistent** — eval 和 training 走同一 env-side registry；区别只在 train 层是否再加 trajectory shaping
- **Mask 即 weight=0** — "mask 中间 step reward" 不是单独的代码路径，而是 `TrainRewardCfg.w_env=0`；同一份代码切 sparse / dense / hybrid

#### 命名 / 文件约定

- 每 task 维护一个 reward registry（map: 配方名 → reward 函数）；必填 `"sparse"`（success → 1, else 0）作为兜底
- Variants ≤ 3：registry 折在 `{task}_env.py` 顶端；> 3 拆到 `{task}_rewards.py`
- Train-side 单一 dataclass `TrainRewardCfg`，每项 trajectory shaping 一个权重字段；新增 shaping = 加一个字段 + 聚合函数一行

#### `w_env` 与 `w_success` 的 double-count 注意

env-side **sparse** 配方的 reward atom 在终态出 +1.0（success 时）；trajectory-level `w_success` 也在终态加 +1.0。**两者同时开会双计**。典型配对：

| env 配方 | 推荐权重 | 终态 reward |
|---|---|---|
| sparse | `w_env=1, w_success=0` | +1 (env atom) |
| dense / distance | `w_env=1, w_success=1` | env atom + 1 (success 标志位 bonus) |
| 关闭 env atom（只走 trajectory shaping） | `w_env=0, w_success=1` | +1 (success bonus) |

#### Anti-patterns

- ❌ 在 `BaseSpatialEnv` 加 abstract `reward_registry` slot — registry 是 per-task 细节，不抬到 base
- ❌ 在 RL wrapper 内算 task-specific reward — 破坏 wrapper 的 task-agnostic 约束（[§4 依赖图](#4-依赖图强制约束)）
- ❌ Day-1 引入 multi-component composition（`reward_components: list[str]`）— YAGNI，single name + weights 已足够
- ❌ 跨 env/train 双向 import — env 不知道 train 的存在，train 通过 `env.cfg.reward_name` 读配置即可

### `verl_runner.py` — **唯一**可 import verl 的文件

**ADR**：env 对接形态走 **`AgentLoopBase` subclass**（不是 callable / 不是 Ray Actor）。
verl ≥ v0.7 把 `verl/experimental/agent_loop` 当成多轮 agentic RL 的官方入口；
subclass 拥有一条 rollout 的对话历史并把 text action yield 回 rollout worker，让
tokenisation / log-prob / KV-cache 都留在 verl 内部。Ray-Actor 留到 Phase 3 多进程。

```python
def main(cfg: dict) -> None:
    vlm_env = make_vlm_env(cfg["env"]["task_id"], ...)
    vec_env = SpatialGymVecEnv(vlm_env)
    reward_cfg = TrainRewardCfg(**cfg["train"]["reward"])
    collector = RolloutCollector(vec_env, reward_cfg)

    # AgentLoopBase 子类：在 run() 里 collector.collect(policy_fn) → tokenize → emit
    class SpatialGymAgentLoop(AgentLoopBase): ...

    trainer = RayPPOTrainer(actor=..., agent_loop=SpatialGymAgentLoop, ...)
    trainer.fit()
```

**换库时**：复制为 `openrlhf_runner.py` 改实现，其他三个文件不动。

#### Env 侧 vs RL 侧职责分工（关键）

K×B 复制 **由 Isaac Lab env 侧完成**（K 个 variation × B 个 repeat = K×B 并行 sim）。
verl 侧因此**不再做 prompt 复制**：

| 概念 | 谁负责 | 配置项 |
|---|---|---|
| K 个 unique prompt 的选择 | env 侧（task seed + variation_id） | `env.num_variations` |
| 每 prompt 复制 B 份 | env 侧（Isaac Lab 并行 sim） | `env.num_repeats` |
| 每 env slot 每 turn 生成 1 条 completion | verl 侧（vLLM rollout worker） | `rollout.n = 1`（恒定） |
| GRPO 组内 advantage 归一化 | **`verl_runner` 显式做，不靠 verl 自动分组** | 见下 |

**GRPO 分组实现**：verl 标准 GRPO 默认按 prompt 自动分组（`rollout.n` 份从同一 prompt 复制 → 一组）。
但在 `rollout.n=1` 的 agentic 设置下，verl 看到的是 K×B 条独立 rollout，自动分组失效。

正确做法：**`AgentLoopBase` 子类在 emit 前自己按 `Rollout.variation_id` groupby +
计算 `advantage = (r - μ_group) / σ_group`**，把预算好的 advantage 喂给 verl，
verl 直接用它跑 PPO clip loss，不再做组内归一化。

这条边界让 YAML 不需要 `data.train_batch_size` / `rollout.n` 这类 verl-batch 字段 —
是否在 verl_runner 里 hardcode 还是从 cfg 读，落地时再定。

## 4. 依赖图（强制约束）

```
verl_runner.py ────→ verl (external)
       │
       ├──→ gym_adapter.py ──→ spatial_gym.core (BaseVLMEnv)
       ├──→ rollout_collector.py ──→ spatial_gym.core (Conversation types)
       └──→ reward.py (pure functions)
```

强制规则：
- `gym_adapter.py` / `rollout_collector.py` / `reward.py` **不允许** import verl 或任何 RL 库
- `verl_runner.py` 是唯一接 RL 库的地方

这保证：换 RL 库时只重写 runner，三个 core 文件不动。

## 5. 文件大小指引

| 文件 | 目标行数 | 警戒线 |
|---|---|---|
| `gym_adapter.py` | < 150 | 200 |
| `rollout_collector.py` | < 250 | 300 |
| `reward.py` | < 100 | 150 |
| `verl_runner.py` | < 300 | 400 |
| `scripts/train_grpo.py` | < 80 | 120 |

超警戒线就 split，与现有 codebase 风格一致。

## 6. Anti-patterns

- ❌ 引入 framework-agnostic abstraction（`BaseTrainer` / `RunnerProtocol`）— 换库时复制 `verl_runner.py`，不写 LCD
- ❌ 把 trajectory-level / format-level reward 写进 `env._get_rewards` — env 只放 sim-aware shaping（见 §3 `reward.py` 职责边界表）
- ❌ 引入 Hydra dependency — 用现有 `isaaclab_tasks.utils.hydra.hydra_task_config`
- ❌ Day-1 引入 multi-process / Ray Actor — Phase 3 才需要，纯加法升级

> "不改 `spatial_gym_core`" / "不复用 `MultiTurnOrchestrator`" / "不改 `BaseVLMEnv` 接口" 已在 §2 表中说明。
