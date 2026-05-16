# 目录结构与现有代码适配

## 1. 仓库整体布局

```
SpatialGym/
├── SpatialGym_IsaacLab/                 ← 现有，不动
│   └── source/{spatial_gym_core, _figural, _environmental}
│
├── SpatialGym_RLTraining/               ← 新增（sibling extension）
│   ├── pyproject.toml
│   ├── README.md
│   ├── scripts/
│   │   ├── train_grpo.py                ← 训练入口
│   │   └── eval_checkpoint.py           ← 调用现有 evaluate.py 即可
│   ├── configs/
│   │   ├── _base/grpo_base.yaml
│   │   ├── grpo_mental_rotation.yaml
│   │   └── grpo_camera_reloc.yaml
│   ├── source/spatial_gym_train/spatial_gym/train/
│   │   ├── __init__.py
│   │   ├── gym_adapter.py               ← BaseVLMEnv → batched callable
│   │   ├── rollout_collector.py         ← multi-turn rollout + token log-probs
│   │   ├── reward.py                    ← reward shaping (pure functions)
│   │   ├── verl_runner.py               ← verl-specific glue（唯一 import verl 的文件）
│   │   └── utils/{conversation.py, seed.py}
│   └── tests/{test_gym_adapter.py, test_rollout_collector.py, test_reward.py}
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
| `MultiTurnOrchestrator` ([orchestrator.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/orchestrator.py)) | ❌ 不改 | 仅用于 eval；training 复制其中的 `_build_user_content` 逻辑到 `train/utils/conversation.py`，不依赖 |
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

**禁止依赖**：verl, openrlhf, trl, ray
**允许依赖**：`spatial_gym.core`

### `rollout_collector.py` — multi-turn rollout 收集
**唯一职责**：用 callable policy 在 env 上跑 rollout，输出 GRPO 训练所需的 `Rollout` dataclass。

```python
@dataclass
class Rollout:
    prompt_ids: torch.Tensor       # 初始 conversation tokenized
    response_ids: torch.Tensor     # 所有 assistant tokens
    response_log_probs: torch.Tensor
    response_mask: torch.Tensor    # 哪些 token 计入 loss
    reward: float
    turn_count: int
    success: bool
    info: dict

class RolloutCollector:
    def __init__(self, env: SpatialGymVecEnv, tokenizer) -> None: ...
    def collect(self, policy_fn, max_turns: int) -> list[Rollout]: ...
```

**关键设计**：`policy_fn` 是 callable — 抽掉 vLLM/HF/verl 的细节。这一层不知道 backend 是什么。

### `reward.py` — pure-function reward shaping
```python
def episode_success_reward(traj: list[TurnRecord]) -> float: ...
def step_penalty_reward(traj: list[TurnRecord], penalty: float = -0.01) -> float: ...
def format_compliance_reward(traj: list[TurnRecord]) -> float: ...
```
每函数无状态、可独立测。

### `verl_runner.py` — **唯一**可 import verl 的文件
```python
def main(cfg: DictConfig) -> None:
    env = SpatialGymVecEnv(make_vlm_env(cfg.env))
    collector = RolloutCollector(env, tokenizer=...)
    trainer = GRPOTrainer(env=env, collector=collector, reward_fn=..., actor_cfg=..., ...)
    trainer.fit()
```

**换库时**：复制为 `openrlhf_runner.py` 改实现，其他三个文件不动。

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

## 6. 不要做的事

- ❌ 在 `spatial_gym_core` 下加任何 training 代码
- ❌ 修改 `BaseVLMEnv` / `BaseSpatialEnv` 接口
- ❌ 引入 framework-agnostic abstraction（`BaseTrainer` / `RunnerProtocol` 之类）
- ❌ 把 reward shaping 写进 env
- ❌ 复用 `MultiTurnOrchestrator` 进 training（它绑了 `agent.act()` 同步接口）
- ❌ 引入 Hydra dependency（用现有 `isaaclab_tasks.utils.hydra.hydra_task_config`）
