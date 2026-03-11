# SpatialGym — Isaac Lab 框架架构设计

---

## 项目概述

SpatialGym 是基于 Isaac Lab 的 VLM 空间推理 benchmark，同时支持 GRPO 等 RL 方法训练 VLM。

核心特征：
- **Figural-scale tasks**（桌面级）：mental rotation、active visual closure、mental folding 等
- **Environmental-scale tasks**（导航级）：path integration、dynamic replanning 等
- **两种模式**：Evaluation（外部 VLM 做 policy，多轮交互评估）和 Training（对接 GRPO 框架）
- **所有 env 基于 DirectRLEnv**（Direct workflow，非 Manager-based）

---

## 设计原则

### P1. Dataclass-Driven Configuration
效仿 Isaac Lab 的 `@configclass` 模式：所有配置、数据传递结构均用 dataclass 定义（env cfg、wrapper cfg、orchestrator cfg、agent cfg）。好处：类型安全、IDE 友好、与 CLI override 天然兼容、支持嵌套组合。

### P2. Hydra 风格 CLI
入口脚本采用 Isaac Lab 标准的 `argparse + AppLauncher` 模式（而非 Hydra decorator，因为 Isaac Sim 要求 AppLauncher 在所有 `omni.*` import 之前初始化）。通过 argparse dot-notation 实现 Hydra 风格嵌套 override。

### P3. VLM 交互不进入 Env 内部
env 只处理 tensor action / tensor obs。VLM 相关逻辑（text↔tensor 映射、prompt 组装）全部在 Wrapper 层。env 的 `_get_observations()` 返回包含 `"image"` key 的 dict，wrapper 从中提取图像。

---

## 架构约束

1. **K×B 并行**：K 种环境配置 × B 次重复，总并行数 = K×B。通过 `_variation_ids = env_id // B` 在 `_reset_idx()` 中分配不同场景配置。
2. **资产预声明**：所有 USD 资产在 `sim.reset()` 前完成声明和加载。
3. **Orchestrator 轻量化**：~120 行，只负责 observe → agent.act → env.step → update 循环。
4. **Debug**：`num_envs=1` + CLI override 走完整 pipeline，配合 `RandomProxyAgent` 随机 rollout 验证。

---

## A. 项目目录树

```
SpatialGym_IsaacLab/
├── pyproject.toml
├── scripts/
│   ├── evaluate.py                     # Evaluation 入口（argparse + AppLauncher）
│   ├── train.py                        # Training 入口
│   └── list_envs.py                    # 列出已注册环境
│
├── source/
│   ├── spatial_gym.core/
│   │   ├── pyproject.toml
│   │   ├── config/extension.toml
│   │   └── spatial_gym/core/
│   │       ├── __init__.py
│   │       ├── base_env.py              # BaseSpatialEnv(DirectRLEnv)
│   │       ├── base_env_cfg.py          # BaseSpatialEnvCfg(DirectRLEnvCfg)
│   │       ├── wrapper.py               # BaseVLMEnvWrapper
│   │       ├── wrapper_cfg.py           # VLMImageCfg, WrapperCfg
│   │       ├── orchestrator.py          # MultiTurnOrchestrator
│   │       ├── orchestrator_cfg.py      # OrchestratorCfg
│   │       ├── agents/
│   │       │   ├── __init__.py
│   │       │   ├── vlm_agent.py         # VLMAgent Protocol, Conversation/Message
│   │       │   ├── random_agent.py      # RandomProxyAgent
│   │       │   └── api_agent.py         # APIAgent
│   │       ├── metrics.py               # SGS score, epistemic ratio
│   │       └── utils.py                 # image encoding helpers
│   │
│   ├── spatial_gym.figural/             # T1–T5, C1, C3, C4
│   │   ├── pyproject.toml
│   │   ├── config/extension.toml
│   │   └── spatial_gym/figural/
│   │       ├── __init__.py              # import 各 task → 触发注册
│   │       ├── mental_rotation/         # 每个 task 3 文件
│   │       │   ├── __init__.py          #   Gymnasium 注册
│   │       │   ├── cfg.py               #   EnvCfg + WrapperCfg
│   │       │   └── env.py               #   Env + VLMEnvWrapper
│   │       ├── mental_folding/          # 同结构
│   │       ├── ...
│   │
│   └── spatial_gym.environmental/       # T6, T7, C2
│       ├── pyproject.toml
│       ├── config/extension.toml
│       └── spatial_gym/environmental/
│           ├── __init__.py
│           ├── novel_path_discovery/    # 同 3 文件结构
│           │   ├── __init__.py
│           │   ├── cfg.py
│           │   └── env.py
│           ├── ...
```

---

## B. Extension 职责

| Extension | 职责 |
|:---|:---|
| `spatial_gym.core` | 框架基础设施 — base env（K×B）、VLM env wrapper、orchestrator、agent 协议与实现、通用 metrics |
| `spatial_gym.figural` | 所有 figural-scale task 的 env 与 env wrapper（T1–T5, C1, C3, C4） |
| `spatial_gym.environmental` | 所有 environmental-scale task 的 env 与 env wrapper（T6, T7, C2） |

依赖方向单向：figural → core, environmental → core，彼此不耦合。新增 task 只需 3 文件 + 注册，不动 core。

---

## C. 核心接口

### C1. Conversation 数据类型

```
MessageContent  dataclass { type: "text"|"image", text?, image? }
Message         dataclass { role: "system"|"user"|"assistant", content: list[MessageContent] }
Conversation  = list[Message]
```

由 Orchestrator 维护，每个并行 env 对应一条 Conversation。Agent 接收完整 Conversation 列表，保持无状态。

### C2. BaseSpatialEnv(DirectRLEnv)

职责：管理 K×B 并行分组，定义子类必须实现的钩子。

```
BaseSpatialEnv(DirectRLEnv)
├── cfg: BaseSpatialEnvCfg
├── _variation_ids: Tensor[num_envs]      # = env_id // B
│
├── _setup_scene()                         # 子类：创建场景资产
├── _reset_idx(env_ids)                    # 子类：按 variation_id 重置
├── _pre_physics_step(actions)             # 子类
├── _get_observations() → dict             # 子类：返回含 "image" key 的 dict
├── _get_rewards() → Tensor                # 子类
├── _get_dones() → (terminated, truncated) # 子类
│
└── create_wrapper() → BaseVLMEnvWrapper   # 工厂：返回 task-specific env wrapper
```

`BaseSpatialEnvCfg(DirectRLEnvCfg)` 新增：`num_variations(K)`, `num_repeats(B)`, `camera_width`, `camera_height`, `max_episode_steps`, `debug_viz`。`__post_init__` 自动推导 `scene.num_envs = K × B`。

### C3. VLM Env Wrapper 分层

```
DirectRLEnv（tensor action / tensor obs dict with "image" key）
      ↓ 包裹
BaseVLMEnvWrapper（core：从 obs dict 提取图像，text↔tensor 映射）
      ↓ 继承
{Task}VLMEnvWrapper（task 内：action set、prompt 模板、parse/format）
      ↓ 暴露给
Orchestrator / VLM Agent
```

**BaseVLMEnvWrapper** 接口：

```
BaseVLMEnvWrapper
├── reset() → (images, prompts, info)        # 从 obs dict 提取 images
├── step(text_actions) → (images, rewards, terminated, truncated, info)
│
├── parse_action(text) → dict                # 子类实现
├── format_observation(env_idx, obs) → str   # 子类实现
├── get_system_prompt() → str                # 子类实现
└── sample_random_action(env_idx) → str      # 子类实现
```

`WrapperCfg` dataclass 含嵌套 `VLMImageCfg`（分辨率、FOV、输出格式），以及 `action_set` 和 `system_prompt_template`。子类扩展自己的 task-specific 字段。

### C4. VLMAgent Protocol

```
VLMAgent (Protocol)
└── act(conversations: list[Conversation]) → list[str]
```

两个 core 实现：
- **RandomProxyAgent**：接受 env_wrapper 引用，调 `sample_random_action()`，用于 debug
- **APIAgent**：OpenAI-compatible API 调用，并行请求，Conversation → ChatML

各自有独立的 `RandomAgentCfg` / `APIAgentCfg` dataclass。

### C5. MultiTurnOrchestrator

```
MultiTurnOrchestrator
├── __init__(cfg: OrchestratorCfg, env_wrapper: BaseVLMEnvWrapper, agent: VLMAgent)
└── run() → dict
```

`OrchestratorCfg` 只含编排相关配置：`mode("eval"|"train")`, `max_turns`, `log_dir`, `save_trajectories`。**不嵌套** WrapperCfg / AgentCfg / EnvCfg — 四者在入口脚本中独立构建后注入。

---

## D. Orchestrator 伪代码

```
function run():
    # 1. Reset
    images, prompts, info ← env_wrapper.reset()
    conversations ← 为每个 env 初始化 [system_msg, user_msg(image + prompt)]
    active[0..N-1] ← True

    # 2. Multi-turn loop
    for turn in range(max_turns):
        if no env active: break

        # Agent 决策
        text_actions ← agent.act(conversations)

        # Env step
        images, rewards, terminated, truncated, info ← env_wrapper.step(text_actions)

        # Per-env 更新
        for each active env i:
            append assistant_msg(text_actions[i]) to conversations[i]
            record (action, reward, done) to trajectory[i]

            if terminated[i] or truncated[i]:
                active[i] ← False
            else:
                append user_msg(images[i], observation_text) to conversations[i]

    # 3. Aggregate
    results ← compute_metrics(trajectories)  # SGS score, epistemic ratio, accuracy

    if mode == "train":
        results["rollout_data"] ← pack_grpo_rollout(conversations, rewards)

    return results
```

---

## E. Config 体系

### 职责边界

四类 config 完全独立，在入口脚本中分别构建后注入：

```
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  EnvCfg         │  │  WrapperCfg     │  │  AgentCfg       │  │ OrchestratorCfg │
│ (DirectRLEnvCfg)│  │                 │  │ (联合类型)       │  │                 │
├─────────────────┤  ├─────────────────┤  ├─────────────────┤  ├─────────────────┤
│ num_variations  │  │ VLMImageCfg     │  │ RandomAgentCfg  │  │ mode            │
│ num_repeats     │  │  image_w/h      │  │   seed          │  │ max_turns       │
│ max_episode_steps│ │  fov            │  │ APIAgentCfg     │  │ log_dir         │
│ debug_viz       │  │  output_format  │  │   base_url      │  │ save_trajectories│
│ [task-specific] │  │ action_set      │  │   model         │  └─────────────────┘
│                 │  │ system_prompt   │  │   temperature   │
└─────────────────┘  │ [task-specific] │  │   max_tokens    │
                     └─────────────────┘  └─────────────────┘
```

### 组装方式

入口脚本中独立构建四个 config，注入各自的消费者：

```
env_cfg      ← Gymnasium registry 默认值 + CLI override
env          ← gym.make(task_id, cfg=env_cfg)
env_wrapper  ← env.create_wrapper()       # 工厂方法，内部绑定对应 WrapperCfg
agent        ← build_agent(agent_type, agent_cfg)
orch         ← MultiTurnOrchestrator(orch_cfg, env_wrapper, agent)
results      ← orch.run()
```

### Task cfg 扩展模式

每个 task 的 `cfg.py` 定义：
- `{Task}EnvCfg(BaseSpatialEnvCfg)` — 添加 task-specific 字段（如 rotation range、grid size）
- `{Task}VLMEnvWrapperCfg(WrapperCfg)` — 指定 action_set、system_prompt_template、task-specific 参数

通过 `create_wrapper()` 工厂方法将 Env 与对应的 VLMEnvWrapper + WrapperCfg 绑定。

---

## F. Gymnasium 注册

每个 task 的 `__init__.py` 通过 `gymnasium.register()` 注册：

```
id:          "SpatialGym-{TaskName}-v0"
entry_point: "spatial_gym.{scale}.{task}.env:{TaskName}Env"
kwargs:      {"cfg": {TaskName}EnvCfg()}
```

extension 顶层 `__init__.py` import 各 task 模块 → 触发自动注册。入口脚本维护 `task_name → gym_id` 映射表，CLI `--task` 参数选择。

---

## 设计决策备注

### 三 Extension 拆分
- 依赖方向清晰，彼此不耦合
- 可独立安装（figural 不需要 environmental 的大型 indoor scene 资产）
- 11 tasks 分两组是 task 数量与管理成本的最佳平衡

### argparse 而非 Hydra
- Isaac Sim 的 AppLauncher 必须在所有 `omni.*` import 前初始化，Hydra decorator 无法满足
- Isaac Lab 官方示例均使用此模式
- argparse dot-notation 可实现等价的嵌套 override 体验

### create_wrapper() 工厂方法
- 入口脚本不需要 task-specific import
- 新增 task 时入口脚本零修改
- Env 与 VLMEnvWrapper 在 task 内部自然绑定
