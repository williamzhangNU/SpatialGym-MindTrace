# Architecture

Cross-phase 顶层决策。verl 集成实现细节 → [verl-design.md](verl-design.md)。Phase 演进 → [roadmap.md](roadmap.md)。

---

## 1. 进程模型：in-process MVP → Ray Actor 多并发

**结论**：MVP 阶段 in-process；多任务并发时升级到 Ray Actor；永远不用 HTTP service。

### 三选项 tradeoff

| 维度 | (a) in-process | (b) HTTP/gRPC service | (c) Ray Actor |
|---|---|---|---|
| 跨进程通信 | 不存在 | 自己写 protocol | `actor.step.remote(x)`，Ray 自动 |
| GPU tensor 传递 | 同进程零开销 | 序列化 → bytes → 反序列化 | Plasma shared memory（同机零拷贝） |
| 协议设计成本 | 0 | 高（schema、版本、错误码、retry） | 0 |
| 多 GPU 资源隔离 | `CUDA_VISIBLE_DEVICES` | 同 Ray | `@ray.remote(num_gpus=…)` 自动 |
| 多机训练 | 不支持 | 支持 | 支持 |
| Isaac Sim singleton 限制 | 单进程只能 1 个 | 每 service 一个 | 每 actor 一个 |
| 调试 | pdb 直达 | 困难 | 中等（actor 内 pdb 直达） |
| 已被 verl/OpenRLHF 使用 | ✓ | ✗ | ✓ |

### 推理关键 3 句

- **VLM-RL 跟传统 RL 性能特征相反**：VLM generation 5–20s，Isaac Lab step ~33ms。env 占总时间 < 1%，没有任何"为 env 性能跨进程"的理由。
- **真正的解耦是接口隔离，不是进程隔离**：`BaseVLMEnv` 已经 RL-agnostic，加一层 thin adapter 即可，零 RPC。
- **(b) 永远不优于 (c)**：HTTP 模式相对 Ray Actor 没有任何额外收益，只多了协议设计 / 序列化 / 状态管理成本。

### 单进程任务切换开销（针对多任务担忧）

Isaac Sim 是 `SimulationApp()` singleton，同进程只能 1 个 env 活跃。同进程多任务做法是 **close + 重建**：

| 操作 | 开销 | 用途 |
|---|---|---|
| `env.reset()`（同 task 换 variation） | ~10–50ms | task 内 episode 边界 |
| `env.close()` + `gym.make(<另一 task>)` | ~3–10s | 切换不同 task gym ID |
| Python 进程重启 | ~25s | 永远不需要 |

单进程 multi-task 完全可行，前提是 task 切换频率 ≥ 100 gradient step 一次（5s 摊销 = 50ms/step，可忽略）。

### 升级路径

→ 见 [roadmap.md](roadmap.md) Phase 概览。Phase 3 示例（Ray Actor 包一层，前阶段代码不动）：

```python
@ray.remote(num_gpus=1)
class IsaacEnvActor:
    def __init__(self, task_name: str):
        from isaaclab.app import AppLauncher
        self.app = AppLauncher(headless=True).app   # actor 独享一个 Isaac Sim
        self.env = make_vlm_env(task_name)
    def reset(self): return self.env.reset()
    def step(self, actions): return self.env.step(actions)
```

### GPU 资源分配参考

| 组件 | GPU 占用 |
|---|---|
| Isaac Lab Mental Rotation env | ~2–4 GB |
| Isaac Lab Camera Relocalization | ~4–8 GB |
| VLM 7B（FSDP 训练 + vLLM rollout） | ~30–40 GB |
| VLM 72B | ~140 GB（需 2× H100/H200） |

**反直觉的不对称**：env 占的 GPU 比 VLM 小 10×。单卡 80GB 同时跑 VLM 7B + env 是合理 default。

---

## 2. RL 库选型：只支持 verl

**结论**：只支持 verl，pin **v0.7.1** commit `bec9ef74`。换库时新增 `<name>_runner.py` + 复制 `verl/` 子包，**不写 abstraction layer**。

### 各库的 env 接口期望

| 库 | env 接口形态 | 适合 VLM-RL? |
|---|---|---|
| **verl** | Python callable / Ray Actor，原生 `agent_loop` 支持 multi-turn | ★★★★★ |
| OpenRLHF | Ray Actor，类似 verl 但 multimodal 滞后 | ★★★★ |
| SkyRL | Python callable，HTTP env 作为 fallback | ★★★ |
| TRL `GRPOTrainer` | `(prompt, reward_func)`，无 env loop | ★★（须 patch multi-turn） |
| rsl_rl / rl_games / skrl | 传统 vector env，假设小 policy | ☆（不适合） |

### 为什么 verl 是首选

- 2026 年 VLM-RL 事实标准（Qwen-VL / InternVL / Llama-4-VL 官方训练代码基础）
- `agent_loop.py` 原生支持 multi-turn，匹配现有 Orchestrator 模式
- GRPO + DAPO + DrGRPO 实现完善
- vLLM `MultiModalData` 接口直接支持 image input

### 为什么不写多库 adapter

- 4 个库的接口差异多到只能抹成 LCD（无法用任何高级特性）
- 真实研究需求 90% 在 verl 内可满足（换算法、换 reward、换 model）
- 写 abstraction 的代码量 > 写 4 份 runner 的代码量

**Risk**：verl main 移动快。**Mitigation**：pin commit hash，项目期间不追新。详见 [§4 verl pin 选择理由](#4-verl-pin-选择理由)。

---

## 3. 现有代码改动：基本不需要

| 现有模块 | 是否改动 | 说明 |
|---|---|---|
| `BaseSpatialEnv` ([base_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/base_env.py)) | ❌ 不改 | 已是纯 tensor env；K×B `_variation_ids` 已对齐 GRPO group；`_reset_idx` 自动 partial-reset 已支持 |
| `BaseVLMEnv` / `BaseMultiTurnVLMEnv` ([vlm_env.py](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/core/vlm_env.py)) | ❌ 不改 | 接口已是 Gymnasium-style `reset/step`，`text_actions → tensor` 转换完备 |
| `MultiTurnOrchestrator` | ⚠️ class 不动 / pure helper 抽出 | orchestrator class 仅 eval 用；其 module-level pure helper + 跨层 dataclass + 常量已抽到 [`spatial_gym/protocol.py`](../../SpatialGym_IsaacLab/source/spatial_gym_core/spatial_gym/protocol.py) — orchestrator + train 共享 import |
| `VLMAgent` / `APIAgent` | ❌ 不改 | training 不用 agent 抽象，直接走 verl rollout worker |
| Task envs（mental_rotation 等） | ❌ 不改 | 完全 task-agnostic |
| `metrics.py` / `trajectory_logging.py` | ❌ 不改 | training 走 verl scalar logger + driver-side trajectory hook（见 [verl-design.md §12](verl-design.md#12-wandb-rollout-logging)）；eval 仍走现有 |

### 关键洞察：现有架构天然适合 RL

| 现有特性 | RL 训练对应需求 |
|---|---|
| K×B parallelism（`num_envs = K × B`） | GRPO group：K 个 unique prompt × B 个 rollout/prompt |
| `_variation_ids = env_id // B` | 同一 group 内的 B 个 env 共享 prompt |
| `BaseVLMEnv.step(text_actions) → obs, rew, term, trunc, info` | verl rollout worker 期望的 callable 接口 |
| `obs["image"]` 是 GPU tensor | vLLM `MultiModalData` 可直接消费 |
| `info["parsed_actions"]` 已提供 | reward 可以基于 format compliance 计算 |
| `terminated` / `truncated` 区分 | trainer 区分 success terminal vs max-turn cutoff |

→ 90% 的工作已经做完。

---

## 4. 仓库目录布局

```
SpatialGym/
├── SpatialGym_IsaacLab/                 ← 现有
│   └── source/spatial_gym_core/spatial_gym/
│       ├── __init__.py                  ← pkgutil.extend_path → 跨 sibling 共享 namespace
│       ├── protocol.py                  ← pure-Python 契约层（≤ 150 行）：
│       │                                   - 常量: IMAGE_PLACEHOLDER, NOOP
│       │                                   - 类型: MessageContent / Message / Conversation
│       │                                           / VLMAgent (Protocol) / TurnRecord
│       │                                   - 工厂: build_user_content / init_conversation
│       │                                           / append_user / append_assistant
│       │                                           / make_turn_record
│       └── core/                        ← Isaac Lab heavy；从 protocol 拿契约后 re-export
│
├── SpatialGym_RLTraining/               ← 新 sibling extension
│   ├── pyproject.toml
│   ├── README.md
│   ├── scripts/
│   │   └── verl/                        ← 按 RL library 分子目录（未来 openrlhf/ 等并列）
│   │       ├── train_grpo.py            ← 入口（AppLauncher → verl_runner.main）
│   │       └── build_stub_dataset.py    ← K 行占位 parquet 生成器
│   ├── configs/
│   │   ├── _base/grpo_base.yaml         ← 继承 verl ppo_trainer.yaml + SpatialGym env/train
│   │   └── grpo_mental_rotation.yaml    ← per-task 覆盖（含 hydra.searchpath）
│   ├── data/                            ← gitignored；stub parquet 产物
│   ├── source/spatial_gym_train/spatial_gym/train/
│   │   ├── __init__.py                  ← 公开 API（NOT 导入 verl 子包，守 A3）
│   │   ├── gym_adapter.py               ← BaseVLMEnv → SpatialGymVecEnv  [verl-free]
│   │   ├── rollout_collector.py         ← text-level rollouts (eval 用)  [verl-free]
│   │   ├── reward.py                    ← TrainRewardCfg + composition   [verl-free]
│   │   ├── wandb_logging.py             ← scalars + turn/image table（train + eval 共用）[verl-free]
│   │   ├── hydra_decorator.py           ← @hydra_train_config + resolve_env_cfg  [verl-free]
│   │   ├── verl_runner.py               ← verl 入口：只含 main()（~50 行）
│   │   └── verl/                        ← verl 集成子包（lazy-loaded）
│   │       ├── __init__.py              ← re-export SpatialGymAgentLoopManager
│   │       ├── manager.py               ← SpatialGymAgentLoopManager + _RolloutTokens
│   │       ├── tokenization.py          ← conv_to_hf / tokenize_convo / tokenize_last_user
│   │       └── logging_hook.py          ← WandbLoggerCfg + WandbRolloutLogger（verl meta_info 适配）
│   └── tests/{conftest, test_gym_adapter, test_reward, test_rollout_collector, test_wandb_logging}.py
│
├── docs/training/                       ← 本目录
└── outputs/train/{task}/{run_id}/       ← gitignored
```

---

## 5. 模块职责

### `gym_adapter.py` — 接口适配器

**唯一职责**：把 `BaseVLMEnv` 暴露成 verl 期望的 batched env 接口。

```python
class SpatialGymVecEnv:
    """Wrap BaseVLMEnv into a batched env API. No game logic, no extra state."""
    def __init__(self, vlm_env: BaseVLMEnv) -> None: ...
    def reset(self) -> tuple[dict, dict]: ...
    def step(self, text_actions: list[str]) -> tuple[dict, Tensor, Tensor, Tensor, dict]: ...
    @property
    def num_envs(self) -> int: ...
    @property
    def system_prompt(self) -> str: ...
    @property
    def num_repeats(self) -> int: ...      # B
    @property
    def num_variations(self) -> int: ...   # K
    def variation_id(self, env_idx: int) -> int: ...   # env_idx // B
```

**禁止依赖**：verl / openrlhf / trl / ray / `spatial_gym.core` 的 Isaac-Lab-heavy 模块
**允许依赖**：`spatial_gym.protocol`（轻量契约层）+ `spatial_gym.core.vlm_env`（TYPE_CHECKING-only）

### `rollout_collector.py` — multi-turn rollout 主循环（eval/benchmark 用）

**唯一职责**：拥有 multi-turn 循环（policy → `env.step` → 拼接 conversation → policy → …），输出 text-level `Rollout`。verl 训练时**不调它** — verl runner 自己实现等价的多轮 loop with token-level bookkeeping（见 [verl-design.md §4](verl-design.md#4-多-turn-执行流程)）。

**关键设计**：
- `vlm` 签名 `list[Conversation] → list[str]` 抽掉 backend 细节
- Token-level 字段不在这层（留给 verl）
- Inactive env 由 wrapper 用 `null_action=NOOP` 填充
- `variation_id` 通过 `SpatialGymVecEnv` 读取，单一信息源
- 每 turn 字典经 `protocol.make_turn_record()` 构造，orchestrator 和 collector 共享

### `wandb_logging.py` — train + eval 共用的 rollout logger

**唯一职责**：把 `list[Rollout]` (+ 可选 per-rollout images) 推到 wandb，**不做本地落盘**（verl `trainer.rollout_data_dir` 已经写 text-only jsonl）。

- `summarize_rollouts(rollouts) → dict[str, float]` — 标量聚合（success_rate / mean_turns / format_failure_rate / success_at_first）
- `build_turn_table(rollouts, step) → wandb.Table` — per-(rollout, turn) 行；`raw_text` 截 400 字符
- `build_trajectory_table(rollouts, step, images_per_rollout) → wandb.Table` — per-rollout + first/last image；`max_per_group` 守住 ≤ K 行
- `log_rollouts(rollouts, step, images_per_rollout=, prefix=, log_tables=)` — 顶层入口；`wandb.run is None` 时静默 no-op，调用方不需要 guard

**复用点**：consume 的是 `rollout_collector.Rollout` dataclass — 训练侧 `SpatialGymAgentLoopManager` 用 `bookkeeping[i].turns` 现场构 `Rollout` 喂进来，eval 侧 `RolloutCollector.collect(...)` 输出直接喂。两侧 wandb panel 名一致只差 `prefix=` ("train" vs "val")。

**禁止依赖**：verl / openrlhf / trl / ray / Isaac。`import wandb` 延迟到函数内部，eval 侧没装 wandb 也能用其它函数。

### `reward.py` — trajectory-level reward 组合

#### 两层 switch（scalable + modular 的关键）

| 层 | 拥有者 | 切换方式 | 范畴 |
|---|---|---|---|
| **Env-side registry** | task-specific（每 task） | `cfg.reward_name: str` 选 task 自己 registry 中的一项 | sim-aware atom：success / 距离 / 进度 / potential |
| **Train-side composition** | task-agnostic（`train/reward.py`） | `TrainRewardCfg` 标量权重 | trajectory-level：success bonus / format penalty / step penalty / 启用 env atom |

#### `w_env` 与 `w_success` 的 double-count

env-side **sparse** 配方的 reward atom 在终态出 +1.0（success 时）；trajectory-level `w_success` 也在终态加 +1.0。**两者同时开会双计**。

| env 配方 | 推荐权重 | 终态 reward |
|---|---|---|
| sparse | `w_env=1, w_success=0` | +1 (env atom) |
| dense / distance | `w_env=1, w_success=1` | env atom + 1 (success 标志位 bonus) |
| 关闭 env atom | `w_env=0, w_success=1` | +1 (success bonus) |

### `verl_runner.py` + `verl/` 子包 — 唯一接 verl 的层

**权威设计**：[verl-design.md](verl-design.md)。本节只给文件级职责。

| 文件 | 职责 | 行数目标 |
|---|---|---|
| `verl_runner.py` | 只含 `main(task_id, cfg)` — build env / vec_env / reward_cfg / wandb_logger → 写 `_INJECT` → `run_ppo(cfg)` | < 80 |
| `verl/manager.py` | `SpatialGymAgentLoopManager` 类 + `_RolloutTokens` 簿记 dataclass | < 350 |
| `verl/tokenization.py` | `conv_to_hf` / `tokenize_convo` / `tokenize_last_user` | < 100 |
| `verl/logging_hook.py` | `WandbLoggerCfg` dataclass + `WandbRolloutLogger` 调用器（verl meta_info → wandb_logging） | < 80 |
| `verl/__init__.py` | re-export `SpatialGymAgentLoopManager` | < 20 |

**ADR**：env 对接形态走 **`AgentLoopManager` subclass**（不是 `AgentLoopBase`、不是 callable、不是 Ray Actor）。原因：Isaac Sim 单进程单例 + K×B batched step 与 `AgentLoopBase` 的 per-rollout coroutine 模型冲突 → 详见 [verl-design.md §1](verl-design.md#1-选型为什么不是-agentloopbase)。

**换库时**：复制 `verl/` 子包为 `openrlhf/`（或同级），加一份 `openrlhf_runner.py`，其余 verl-free 文件不动。`scripts/` 同步加 `scripts/openrlhf/`。

---

## 6. 依赖图（强制约束）

```
scripts/verl/train_grpo.py
       │
       └──→ verl_runner.main ─────────────→ verl.trainer.main_ppo.run_ppo
                  │                                   │
                  │                                   ▼
                  │                          verl/manager.py
                  │                          (SpatialGymAgentLoopManager)
                  │                                   │
                  │                                   ├──→ verl/tokenization.py
                  │                                   ├──→ gym_adapter (SpatialGymVecEnv)
                  │                                   └──→ reward (compute_trajectory_reward)
                  │
                  ├──→ gym_adapter.py ──→ spatial_gym.core (BaseVLMEnv)   [verl-free]
                  ├──→ rollout_collector.py ──→ spatial_gym.protocol     [verl-free]
                  ├──→ reward.py (pure functions)                         [verl-free]
                  └──→ hydra_decorator.py                                 [verl-free]
```

**强制规则**：
- `gym_adapter.py` / `rollout_collector.py` / `reward.py` / `hydra_decorator.py` 不允许 import verl 或任何 RL 库
- `verl_runner.py` + `verl/` 子包是唯一接 RL 库的地方
- `spatial_gym.train.__init__` **不导入** `verl_runner` 或 `verl/` 子包 — 守 A3 不变式（`import spatial_gym.train` 时 sys.modules 没有任何 verl 模块）

---

## 7. K×B 与 GRPO 分组：env 与 verl 的职责分工

K×B 复制 **由 Isaac Lab env 侧完成**（K variation × B repeat = K×B 并行 sim）。verl 侧通过 `rollout.n = B` 把 K 行 stub parquet `interleave=True` 复制成 K×B 行，**位置对齐** env 的 `variation_id = env_idx // B` 排布 — 同 variation 的 B 行天然共享同一 uid（详见 [verl-design.md §6](verl-design.md#6-grpo-分组uid--variation_id-但等价)）。

| 概念 | 谁负责 | 配置项 |
|---|---|---|
| K 个 unique prompt 的选择 | env 侧（task seed + variation_id） | `env.num_variations` |
| 每 prompt 并行 B 份 sim | env 侧（Isaac Lab 并行） | `env.num_repeats` |
| K 行 stub parquet × B = K×B uid 分组 | verl trainer（`gen_batch.repeat(n=B, interleave=True)`） | `actor_rollout_ref.rollout.n = ${env.num_repeats}` |
| GRPO 组内 `(r-μ)/σ` | verl `compute_grpo_outcome_advantage`（按 `non_tensor_batch["uid"]` groupby） | `algorithm.adv_estimator: grpo` |

→ manager 不算 advantage；只透传 input batch 的 uid。

---

## 8. 文件大小指引

| 文件 | 目标行数 | 警戒线 |
|---|---|---|
| `gym_adapter.py` | < 150 | 200 |
| `rollout_collector.py` | < 250 | 300 |
| `reward.py` | < 100 | 150 |
| `wandb_logging.py` | < 150 | 200 |
| `hydra_decorator.py` | < 150 | 200 |
| `verl_runner.py` | < 80 | 120 |
| `verl/manager.py` | < 350 | 450 |
| `verl/tokenization.py` | < 100 | 150 |
| `verl/logging_hook.py` | < 80 | 120 |
| `scripts/verl/train_grpo.py` | < 80 | 120 |
| `scripts/verl/build_stub_dataset.py` | < 60 | 100 |

超警戒线就 split。

---

## 9. Anti-patterns

| 类别 | 不要做 | 为什么 |
|---|---|---|
| 框架抽象 | `BaseTrainer` / `RunnerProtocol` / multi-library adapter | 换库时复制 runner + verl 子包，不写 LCD |
| reward 层混 | trajectory-level / format-level reward 写进 `env._get_rewards` | env 只放 sim-aware shaping |
| Hydra dep | 引入 Hydra 作为项目 dependency | 用 `isaaclab_tasks.utils.hydra.hydra_task_config` 等价能力 |
| 早期多进程 | Day-1 引入 multi-process / Ray Actor | Phase 3 才需要，纯加法升级 |
| 不动 core | 改 `BaseVLMEnv` / `BaseSpatialEnv` 接口 | 已经 RL-agnostic，没有理由改 |
| 复制契约 | 在 train 重复定义 `protocol/core` 已有的 dataclass | 直接 import 复用 |

---

## verl pin 选择理由

**`bec9ef74768dd201881cd4e54cd0385e87caae27`** = tag `v0.7.1`，2026-03-16 release。

- 带 tag 的稳定 release，不是 main HEAD
- release notes 标 FSDP + Megatron production-ready
- 自带 Qwen3-VL-8B / Qwen3-VL-30B 的 GRPO 训练脚本（FSDP + vLLM 后端）
- 含 vLLM 0.17.0 + SGLang 0.5.9 集成，匹配 [roadmap.md](roadmap.md) backend benchmark 路径

Bump 流程：见 [roadmap.md](roadmap.md) Cross-phase 维护。同步更新：
- `SpatialGym_RLTraining/README.md` § verl version pin
- `SpatialGym_RLTraining/source/spatial_gym_train/pyproject.toml` 注释

**VLM-RL 是快速演进领域** — verl main 每月都有 breaking change：
- 项目期间 pin commit hash（`pip install verl@<sha>`）
- 不追最新 main
- 项目周期 > 6 个月 → 预算 2 周做 verl 升级
