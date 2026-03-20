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
效仿 Isaac Lab 的 `@configclass` 模式：所有配置、数据传递结构均用 dataclass 定义（env cfg、VLM env cfg、orchestrator cfg、agent cfg）。好处：类型安全、IDE 友好、与 CLI override 天然兼容、支持嵌套组合。

### P2. Hydra 风格 CLI
入口脚本采用 `argparse + AppLauncher`（AppLauncher 必须在 `omni.*` import 前初始化），通过 `isaaclab_tasks.utils.hydra.hydra_task_config` 装饰器实现 Hydra 风格 dot-notation override：`env.num_variations=4 agent.model=gpt-4o`。Agent cfg 通过 `gym.register()` 的 `kwargs` 中的 entry point 传入，与 env cfg entry point 并列。

### P3. VLM 交互不进入 Env 内部
env 只处理 tensor action / tensor obs。VLM 相关逻辑（text↔tensor 映射、prompt 组装）全部在 VLM Env 层。env 的 `_get_observations()` 返回包含 `"image"` key 的 dict，VLM env 从中提取图像。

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
├── assets/                              # USD/mesh 资产
│   ├── common/                          # 共享资产（ground、light 等）
│   ├── figural/                         # figural task 专用资产
│   └── environmental/                   # environmental task 专用资产
├── scripts/
│   ├── evaluate.py                     # Evaluation 入口（Hydra 风格 config）
│   ├── train.py                        # Training 入口
│   ├── analyze.py                      # 运行分析（无 Isaac Lab 依赖）
│   └── list_envs.py                    # 列出已注册环境
│
├── source/
│   ├── spatial_gym_core/
│   │   ├── pyproject.toml
│   │   ├── config/extension.toml
│   │   └── spatial_gym/core/
│   │       ├── __init__.py
│   │       ├── base_env.py              # BaseSpatialEnv(DirectRLEnv)
│   │       ├── base_env_cfg.py          # BaseSpatialSceneCfg, BaseSpatialEnvCfg
│   │       ├── vlm_env.py              # BaseVLMEnv
│   │       ├── vlm_env_cfg.py          # VLMImageCfg, VLMEnvCfg
│   │       ├── orchestrator.py          # MultiTurnOrchestrator
│   │       ├── orchestrator_cfg.py      # OrchestratorCfg
│   │       ├── agents/
│   │       │   ├── __init__.py
│   │       │   ├── vlm_agent.py         # VLMAgent Protocol, Conversation/Message
│   │       │   ├── random_agent.py      # RandomProxyAgent
│   │       │   └── api_agent.py         # APIAgent
│   │       ├── metrics.py               # Reward/success metrics
│   │       └── utils/                   # seed, visualization, rotation
│   │
│   ├── spatial_gym_figural/             # T1–T5, C1, C3, C4
│   │   ├── pyproject.toml
│   │   ├── config/extension.toml
│   │   └── spatial_gym/figural/
│   │       ├── __init__.py              # import 各 task → 触发注册
│   │       ├── mental_rotation/         # 每个 task 3 文件
│   │       │   ├── __init__.py          #   Gymnasium 注册
│   │       │   ├── mental_rotation_env_cfg.py  # SceneCfg + EnvCfg + VLMEnvCfg
│   │       │   └── mental_rotation_env.py      # Env + VLMEnv
│   │       ├── mental_folding/          # 同结构
│   │       ├── ...
│   │
│   └── spatial_gym_environmental/       # T6, T7, C2
│       ├── pyproject.toml
│       ├── config/extension.toml
│       └── spatial_gym/environmental/
│           ├── __init__.py
│           ├── novel_path_discovery/    # 同 3 文件结构
│           │   ├── __init__.py
│           │   ├── novel_path_discovery_env_cfg.py
│           │   └── novel_path_discovery_env.py
│           ├── ...
```

---

## B. Extension 职责

| Extension | 职责 |
|:---|:---|
| `spatial_gym.core` | 框架基础设施 — base env（K×B）、VLM env、orchestrator、agent 协议与实现、通用 metrics |
| `spatial_gym.figural` | 所有 figural-scale task 的 env 与 VLM env（T1–T5, C1, C3, C4） |
| `spatial_gym.environmental` | 所有 environmental-scale task 的 env 与 VLM env（T6, T7, C2） |

依赖方向单向：figural → core, environmental → core，彼此不耦合。新增 task 只需 3 文件 + gym.register() 注册，不动 core 其他代码。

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
├── _setup_scene()                         # 仅用于 late-spawn / 额外接线；场景资产在 SceneCfg 中声明
├── _reset_idx(env_ids)                    # 子类：按 variation_id 重置
├── _pre_physics_step(actions)             # 子类
├── _get_observations() → dict             # 子类：返回含 "image" key 的 dict
├── _get_rewards() → Tensor                # 子类
├── _get_dones() → (terminated, truncated) # 子类
│
└── create_vlm_env() → BaseVLMEnv          # 工厂：返回 task-specific VLM env
```

`BaseSpatialSceneCfg(InteractiveSceneCfg)` 预置 ground plane + dome light，task 继承后添加自己的资产。

`BaseSpatialEnvCfg(DirectRLEnvCfg)` 新增：`num_variations(K)`, `num_repeats(B)`, `camera_width`, `camera_height`, `max_episode_steps`, `debug_viz`。`scene` 默认为 `BaseSpatialSceneCfg`。`__post_init__` 自动推导 `scene.num_envs = K × B`。

### C3. VLM Env 分层

```
DirectRLEnv（tensor action / tensor obs dict with "image" key）
      ↓ 包裹
BaseVLMEnv（core：从 obs dict 提取图像，text↔tensor 映射）
      ↓ 继承
{Task}VLMEnv（task 内：action set、prompt 模板、parse/format）
      ↓ 暴露给
Orchestrator / VLM Agent
```

### C4. VLMAgent Protocol

```
VLMAgent (Protocol)
└── act(conversations: list[Conversation]) → list[str]
```

两个 core 实现：
- **RandomProxyAgent**：接受 vlm_env 引用，调 `sample_random_action()`，用于 debug
- **APIAgent**：OpenAI-compatible API 调用，并行请求，Conversation → ChatML

### C5. MultiTurnOrchestrator

```
MultiTurnOrchestrator
├── __init__(cfg: OrchestratorCfg, vlm_env: BaseVLMEnv, agent: VLMAgent)
└── run() → dict
```

`OrchestratorCfg` 只含编排相关配置：`mode("eval"|"train")`, `max_turns`, `log_dir`, `save_trajectories`。**不嵌套** VLMEnvCfg / AgentCfg / EnvCfg — 四者在入口脚本中独立构建后注入。

### C6. isaaclab_tasks hydra_task_config

```python
from isaaclab_tasks.utils.hydra import hydra_task_config

@hydra_task_config(args_cli.task, "agent_cfg_entry_point")
def main(env_cfg, agent_cfg):
    ...  # env.xxx → env_cfg, agent.xxx → agent_cfg
```

`hydra_task_config` 来自 `isaaclab_tasks.utils.hydra`：
- 从 gymnasium registry 解析 `env_cfg_entry_point` → 获取默认 EnvCfg
- 从 gymnasium registry 解析 `agent_cfg_entry_point`（在 `gym.register()` 的 kwargs 中注册）→ 获取默认 AgentCfg
- 应用 CLI dot-notation override（`env.xxx=val`, `agent.xxx=val`）

---

## D. Config 体系

### 组装方式（Hydra 风格）

```python
@hydra_task_config(args_cli.task, "agent_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env = gym.make(args_cli.task, cfg=env_cfg)
    vlm_env = env.unwrapped.create_vlm_env()
    agent = build_agent(agent_cfg, vlm_env)
    results = MultiTurnOrchestrator(orch_cfg, vlm_env, agent).run()
```

CLI override: `env.num_variations=4 agent.model=gpt-4o`

### Task cfg 扩展模式

每个 task 的 `{task}_env_cfg.py` 定义：
- `{Task}SceneCfg(BaseSpatialSceneCfg)` — 继承 ground + light，添加 task-specific 场景资产
- `{Task}EnvCfg(BaseSpatialEnvCfg)` — 设置 `scene: {Task}SceneCfg`，添加 task-specific 字段
- `{Task}VLMEnvCfg(VLMEnvCfg)` — 指定 action_set、system_prompt_template、task-specific 参数

通过 `create_vlm_env()` 工厂方法将 Env 与对应的 VLMEnv + VLMEnvCfg 绑定。

---

## E. Gymnasium 注册

每个 task 的 `__init__.py` 通过 `gymnasium.register()` 注册：

```
id:          "SpatialGym-{TaskName}-v0"
entry_point: "spatial_gym.{scale}.{task}.{task}_env:{TaskName}Env"
kwargs:      {
    "env_cfg_entry_point": "...{task}_env_cfg:{TaskName}EnvCfg",
    "agent_cfg_entry_point": "...agents.api_agent:APIAgentCfg",
}
```

extension 顶层 `__init__.py` import 各 task 模块 → 触发自动注册。`hydra_task_config` 通过 gym registry 的 kwargs 中的 entry point 解析默认配置。

---

## 设计决策备注

### 三 Extension 拆分
- 依赖方向清晰，彼此不耦合
- 可独立安装（figural 不需要 environmental 的大型 indoor scene 资产）

### argparse + hydra_task_config
- Isaac Sim 的 AppLauncher 必须在所有 `omni.*` import 前初始化，原生 Hydra decorator 无法满足
- `isaaclab_tasks.utils.hydra.hydra_task_config` 装饰器在调用时（post-AppLauncher）解析 config，兼容 AppLauncher 约束
- dot-notation override（`env.xxx=val`）提供等价的 Hydra 体验
- Agent cfg 通过 gym.register() kwargs 中的 entry point 注册，与 env cfg entry point 机制一致

### create_vlm_env() 工厂方法
- 入口脚本不需要 task-specific import
- 新增 task 时入口脚本零修改
- Env 与 VLMEnv 在 task 内部自然绑定
