# verl Runner 设计

> Pin：**verl v0.7.1** ([commit `bec9ef74`](https://github.com/volcengine/verl/tree/bec9ef74768dd201881cd4e54cd0385e87caae27))
> 状态：Phase 0 收官 · design 冻结（2026-05-26）
> 实装：`verl/manager.py` + `verl/logging_hook.py` + `verl/tokenization.py` + `verl_runner.py`
> 100-step curve & val-only 路径均已跑通（commits `9c8f880` / `1583655`）

---

## 总览

让 verl 的 GRPO 训练循环用我们的 Isaac Sim K×B 环境。每个训练 step，verl 拿
**K×B 条完整的 multi-turn trajectory**，按 variation 分组算 advantage，更新 actor 一次。

接口是 verl 的 **`AgentLoopManager`** 抽象 — 我们 subclass 它，往里塞一个 K×B 同步推进的 multi-turn rollout loop。

### 架构（一张图）

```
┌───────────────── driver process (Ray PPO trainer) ─────────────────┐
│                                                                    │
│  [verl] RayPPOTrainer.fit()                                        │
│   │                                                                │
│   │  for each training step:                                       │
│   │   ├─ [verl] batch = K 行占位 × repeat(B) = K×B 行（B 共 uid）  │
│   │   │                                                            │
│   │   ├─ ┌────────────────────────────────────────────────────┐    │
│   │   │  │  [ours] SpatialGymAgentLoopManager                 │    │
│   │   │  │  ─────────────────────────────────────────────      │    │
│   │   │  │   await generate_sequences(batch):                 │    │
│   │   │  │     for turn in max_turns:                          │    │
│   │   │  │        gather(vLLM.generate)  # K_active 并发       │    │
│   │   │  │        vec_env.step(actions)  # 一次 batched step   │    │
│   │   │  │        append assistant + next user msg             │    │
│   │   │  │     pack K×B AgentLoopOutput → DataProto            │    │
│   │   │  │   ← 返回整个 batch 的所有完整 trajectory             │    │
│   │   │  └────────────────────────────────────────────────────┘    │
│   │   │           │                        │                       │
│   │   │           ▼                        ▼                       │
│   │   │  [ours] SpatialGymVecEnv    [verl] AsyncLLMServerManager   │
│   │   │     (Isaac Sim 单例)               │                       │
│   │   │                                    ▼                       │
│   │   │                            [verl] vLLM replicas (Ray)      │
│   │   │                                                            │
│   │   ├─ [verl] compute_advantages   # 按 uid groupby (r-μ)/σ      │
│   │   └─ [verl] actor.update         # 一次 GRPO update            │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘

图例：[ours] = 我们写的    [verl] = verl 已提供
```

### 范围

- `generate_sequences` 一次返回整个 batch 的所有 trajectory（每条完整 multi-turn），不是每 turn 调一次
- multi-turn loop 完全在 `generate_sequences` 内部展开，对外只露 "batch in, batch out"
- manager 只管 "rollout 产出"；vLLM 起 / weight-sync / GRPO advantage 全是 verl 干的

### 关键决策

继承 verl 的 `AgentLoopManager`（**不是** `AgentLoopBase`） — 后者每 rollout 一个 coroutine，跟 Isaac Sim 单进程单例不兼容。详见 [§1](#1-选型为什么不是-agentloopbase)。

---

## 1. 选型：为什么不是 `AgentLoopBase`

verl 提供两个 multi-turn 扩展点：

- **`AgentLoopBase`** — 每个 rollout 一个 async coroutine（[agent_loop.py:521-528](#R2)），verl 内置 `asyncio.gather` over K×B rollouts。适合每个 env 独立的场景（tool use、纯文本 multi-turn）。
- **`AgentLoopManager`** — 整个 batch 的入口，我们自己管 K×B 怎么并发（[agent_loop.py:1029-1054](#R2)）。适合 env 间有共享 state、需要 batched step 的场景。

Isaac Sim 是**单进程单例** — K×B 个并行环境共享同一个 simulator，必须**一起 step**。

| | `AgentLoopBase` | **`AgentLoopManager` subclass** ✅ |
|---|---|---|
| Isaac singleton 适配 | K×B 个 coroutine 必须 barrier rendezvous 到一次 `env.step()` → per-row 并发卖点失效 | 单次 batched `vec_env.step()`，天然 lockstep |
| 进程位置 | worker 是 Ray actor，要把 Isaac 装进去得 fork worker init 加 GPU placement | manager 在 driver 实例化（[ray_trainer.py:838-843](#R6)）— Isaac 已经在的位置，零迁移 |
| 复用 verl DataProto packing | 自动 | 借用 verl 一个 worker 的方法 — 同样不抄代码 |

---

## 2. 部件位置图

| 层 | Repo / 路径 | 关键文件 | 角色 |
|---|---|---|---|
| Isaac Sim env | `SpatialGym_IsaacLab/source/spatial_gym_core/` | `base_env.py` / `vlm_env.py` / `protocol.py` | 张量 step + 图像渲染 + system prompt |
| Vec env adapter | `SpatialGym_RLTraining/.../train/` | `gym_adapter.py` | `SpatialGymVecEnv` 把 `BaseVLMEnv` 包成 batched + monotone `active_mask` |
| Reward 组合 | 同上 | `reward.py` | `TrainRewardCfg` + `compute_trajectory_reward` |
| **verl 集成入口** | 同上 | `verl_runner.py` | 只装 `main(task_id, cfg)` — 薄入口 |
| **verl 集成实现** | 同上 | `verl/manager.py` + `verl/tokenization.py` + `verl/logging_hook.py` | `SpatialGymAgentLoopManager` + `_RolloutTokens` + chat/token helpers + timing/wandb hook |
| 训练配置 | `SpatialGym_RLTraining/configs/` | `_base/grpo_base.yaml` + `grpo_mental_rotation.yaml` | 继承 verl `ppo_trainer.yaml` |
| verl（外部包） | `…/site-packages/verl/` | `experimental/agent_loop/agent_loop.py` + `trainer/ppo/{ray_trainer,core_algos}.py` | 父类 + trainer fit() 循环 + GRPO advantage |

---

## 3. 多 turn 执行流程

`generate_sequences(prompts)` 每个 training step 被 trainer 调一次，内部做：

1. `vec_env.reset()` 一次 → K×B 个 conversation 初始化（system + 第一条 user msg with goal + current image）
2. **For each turn**（直到 `max_turns` 或所有 env 终止）：
   1. 取 `active = {i | vec_env.active_mask[i]}`；若空则 break
   2. 对每个 active rollout，调 `apply_chat_template` 拿当前 prompt 的 token ids + image list
   3. **`asyncio.gather`** K_active 个 `server_manager.generate(...)` — 用 sticky `request_id` 走 verl `GlobalRequestLoadBalancer`，命中 prefix cache
   4. 每个 active 槽 decode 出 text action；inactive 槽填 `vec_env.null_action`
   5. **一次** `vec_env.step(text_actions)` — Isaac singleton 满足
   6. 对仍 active 的 rollout：append assistant msg + append next user msg（含新一张 image），同步往 per-rollout 簿记写 `(asst_ids, asst_logprobs, next_user_ids, new_images)`
3. 每个 rollout 簿记 → `AgentLoopOutput`（包含 reward = `compute_trajectory_reward(...)`）
4. `list[AgentLoopOutput]` → 借用 verl `_postprocess` → 返回 `DataProto`

### 不变式

| # | 内容 | 由谁守 |
|---|---|---|
| I1 | 每 turn **恰一次** `vec_env.step()`（K×B 同步推进）| §3 step 2.5 |
| I2 | inactive env 不发 vLLM 请求、不追加 turn record、wrapper 用 `null_action` 填充 | `SpatialGymVecEnv` + active list 双守 |
| I3 | `response_mask[k] = 1` ⇔ token k 是 assistant 生成（参与 PPO loss）；`= 0` ⇔ 注入的 user obs 或 pad | per-rollout 簿记的 `record_*` 方法 |
| I4 | turn 0 prompt 含 2 张图（goal + current），turn ≥1 user 增量含 1 张 | 簿记分两个接口记 |
| I5 | rollout `request_id` 跨 turn 不变 → prefix cache | manager 启动时建一次 |

---

## 4. DataProto 输出契约

由 verl `AgentLoopWorker._postprocess` 自动产出（[agent_loop.py:789-877](#R2)）。我们只确保喂给它的 `list[AgentLoopOutput]` 内容对。

### `batch`（TensorDict, shape `[N=K×B, ...]`）

| Key | Shape | 说明 |
|---|---|---|
| `prompts` | [N, P] | 第一 turn prompt 的 token ids，左 pad 到 `rollout.prompt_length` |
| `responses` | [N, R] | 全 turn (assistant + next_user) 串联，右 pad 到 `rollout.response_length` |
| `response_mask` | [N, R] | 1 = assistant token；0 = user obs 注入 / pad |
| `input_ids` | [N, P+R] | `prompts ⧺ responses` |
| `attention_mask` | [N, P+R] | 1 = 非 pad |
| `position_ids` | [N, 4, P+R] | mrope（Qwen-VL）；verl 用 `processor.get_rope_index` 算 |

### `non_tensor_batch`（`np.object_`, shape `[N]`）

| Key | 说明 |
|---|---|
| `uid` | **透传 input batch**（B 行连续共享，详见 [§5](#5-grpo-分组uid--variation_id-但等价)） |
| `multi_modal_inputs` | per row 一个 dict（含 `pixel_values` / `image_grid_thw` 等）|
| `__num_turns__` | per rollout 的 turn 数 |

---

## 5. GRPO 分组：uid ≠ variation_id 但等价

**常见误解**：我们 **不** explicitly 把 `variation_id` 写进 `uid`。我们靠的是 **位置对齐** — verl 和我们 env 都把 "B 个属于同 variation 的 rollout 排成连续 B 行"，结果同 variation 的 B 行**天然共享同一个 uid**，效果跟 `uid = variation_id` 一样。

具体流程：

1. **我们 env**（`SpatialGymVecEnv`）：`env_idx i` 的 `variation_id = i // B`
2. **verl trainer 在我们之前**（[ray_trainer.py:1303-1313](#R6)）：
   - 给 K 行占位 dataset 每行打一个随机 uuid
   - `gen_batch.repeat(rollout.n=B, interleave=True)` → N=K×B 行，每 **B 个连续行共享同一个 uuid**
3. **进 `generate_sequences` 时**：input batch 的 uid 排布跟我们 env 的 variation_id 完全对齐
4. **我们透传** input batch 的 uid 不覆写
5. **verl 在我们之后**（[core_algos.py:268-331](#R7)）：按 uid groupby 算 `(r-μ)/σ`

**前提**：env 的 `i // B` 排布与 verl `interleave=True` 排布完全一致 — 由 [§6 K×B 硬约定](#6-k--b--rolloutn-硬约定) + [§3 不变式 I2](#3-多-turn-执行流程) 守。

---

## 6. K × B × `rollout.n` 硬约定

```
data.train_batch_size == env.num_variations == K
rollout.n             == env.num_repeats    == B
→ env.num_envs        == K×B                # 与 verl batch 完全对齐
```

### 为什么 `rollout.n = B`（不是 1）

直觉容易想：env 已经把每个 prompt 并行 B 次了，那 `rollout.n` 设成 1 不就行了？**错。**

1. **Batch 形状对不上**。verl 在 [ray_trainer.py:1311-1313](#R6) 做 `gen_batch = batch.repeat(repeat_times=rollout.n, interleave=True)`。若 `rollout.n = 1` → `gen_batch` 只有 K 行 → manager 收到 K 行但 env 有 K×B 槽 → DataProto packing 时 N 对不上。

2. **GRPO 组退化为 size=1**。verl 给每行 stub parquet 打随机 uuid，`interleave=True` repeat 后每 `rollout.n` 个连续 row 共享同一个 uuid。若 `rollout.n = 1` → 每个 group 只有 1 个 sample → `(r-μ)/σ` 退化。

env 侧复制 + verl 侧 repeat **同时做** — 不是冗余，而是 **位置对齐** 的两端。启动时由 `verl_runner.main` 的 `assert env_cfg.num_repeats == cfg.actor_rollout_ref.rollout.n` 守住。

---

## 7. 易错点（写错会跑挂）

| # | 易错点 | 缓解 |
|---|---|---|
| 1 | `AgentLoopManager.__init__` / `create` 签名固定 4 kw | 严格匹配 parent 签名 |
| 2 | `AgentLoopOutput` **不在** `verl.experimental.agent_loop` package `__all__` | 从 `.agent_loop` 子模块 import |
| 3 | parent `__init__` 已设 `self.model_config` 为 raw DictConfig；`.tokenizer` 不能直接访问 | 加一行 `omega_conf_to_dataclass` 转换 |
| 4 | `_agent_loop_postprocess` 是 `async def`，调时必须 `await` | 用 `asyncio.gather` |
| 5 | `_agent_loop_postprocess` 要求 `raw_prompt` kwarg；缺则 `KeyError` | 传 `raw_prompt=None` |
| 6 | `_postprocess(inputs, input_non_tensor_batch=...)` 第二参自动透传 uid；手动覆写会重复 | 直接传 `prompts.non_tensor_batch` |
| 7 | tokenizer / processor **不在** `worker_group`（它是 `RayWorkerGroup`） | 走 `model_config` |
| 8 | `vec_env` 注入只能走 `_INJECT` 共享 dict | Phase 0 单 task 不冲突 |
| 9 | `position_ids` 多模态是 `[N, 4, P+R]`（mrope） | 借用 verl helper |
| 10 | `image_data=[PIL.Image]` 必须 PIL；np.uint8 要 `Image.fromarray` 转 | `tokenization.py` 内做 |
| 11 | turn 0 含 2 图，turn ≥1 含 1 图 | 簿记分两接口记 (I4) |
| 12 | stub packer 漏 `reward_loop_worker_handles = None` → `AttributeError`；设为非 None → uid 透传被短路 | 显式设 None |
| 13 | `AgentLoopOutput.multi_modal_data` 是 `Optional[dict]`；None 时 NPE | 强制设 `{"images": [...]}` |
| 14 | config FQN 读 `actor_rollout_ref.rollout.agent.agent_loop_manager_class` | 套 verl `ppo_trainer.yaml` |
| 15 | `tensor_model_parallel_size`（不是 `tensor_parallel_size`） | [rollout.py:168](#R1) |
| 16 | `norm_adv_by_std_in_grpo=true` + 二值 reward → 小 group σ→0 | 不稳再改 false |
| 17 | weight-sync 重置 KV cache → multi-turn prefix cache 丢 | Phase 1 sglang 时看 |
| 18 | `max_prompt_length=4096` + 20 turn × 多图可能截断 | 出 traceback 再调 |

---

## 8. Wandb 三层分工

### 关键不变式

| # | 内容 | 由谁守 |
|---|---|---|
| L1 | wandb 没起 → `log_rollouts` 静默 no-op | `wandb_logging.py` `wandb.run is None` 短路 |
| L2 | table 行数 ≤ `log_table_max_envs`，且 variation-diverse | `select_diverse` |
| L3 | `raw_text` 截 400 字符 | `RAW_TEXT_MAX_CHARS` 常量 |
| L4 | train 与 val panel 不串台 | `prefix` 由 `meta_info["validate"]` 推导 |
| L5 | logging logic 不写进 manager — 只留 invocation | manager 只调一个 callable |

### 调用链

```
verl_runner.main()
    │  build WandbLoggerCfg + WandbRolloutLogger
    ▼
SpatialGymAgentLoopManager._INJECT["wandb_logger"]
    │  generate_sequences end:
    │     self.wandb_logger(prompts, self._pack_rollouts(...), images)
    ▼
verl/logging_hook.py  WandbRolloutLogger.__call__       ← gating (verl-aware)
    │  reads meta_info → step / prefix / cadence
    ▼
wandb_logging.py  log_rollouts(...)                     ← formatting (verl-free)
    │  summarize_rollouts + build_turn_table + build_trajectory_table
    ▼
wandb.log(...)
```

| 层 | 文件 | 知道 |
|---|---|---|
| 调用点 | `verl/manager.py` | `_RolloutTokens` / `AgentLoopOutput` / 怎么打包 `Rollout` |
| 适配 | `verl/logging_hook.py` | verl `DataProto.meta_info` schema / cadence 语义 / step timing |
| 渲染 | `wandb_logging.py` | wandb 表格列 / 聚合公式 / `select_diverse` |

### 为什么 invocation 不能搬出 manager

verl 0.7.1 在 `generate_sequences` 返回后**没有 trainer-side callback** 能消费 rollout 富信息（per-turn / parsed_action / image）— 这些字段进了 `DataProto.batch["responses"]` 的 token id 后再 decode 已经丢了 turn 边界。

---

## 9. Eval-only

verl 原生支持 `trainer.val_only=true`（[ray_trainer.py:1263](#R6)）。

```bash
python scripts/verl/train_grpo.py --train_config grpo_mental_rotation --headless \
    trainer.val_only=true trainer.val_before_train=true
```

### K×B 对齐

`_validate()` 按 `rollout.val_kwargs.n` repeat test batch（**不是** `rollout.n`）。`grpo_base.yaml` 已 pin `val_kwargs.n: ${env.num_repeats}`。`verl_runner.main` assert `env.num_repeats == rollout.n == val_kwargs.n`。

---

## References

### verl v0.7.1 源码

Pinned commit [`bec9ef74`](https://github.com/volcengine/verl/tree/bec9ef74768dd201881cd4e54cd0385e87caae27)。本地装在 `~/miniconda3/envs/spatial_gym_rl/lib/python3.11/site-packages/verl/`。

- <a id="R1"></a>**R1** [`verl/workers/config/rollout.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/workers/config/rollout.py) L71-78 — `AgentLoopConfig.agent_loop_manager_class` 字段
- <a id="R2"></a>**R2** [`verl/experimental/agent_loop/agent_loop.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/experimental/agent_loop/agent_loop.py)
   - L177-199 `AgentLoopOutput` Pydantic schema
   - L521-528 `AgentLoopWorker.generate_sequences` per-row coroutine（bypass）
   - L569 `_agent_loop_postprocess`（借用）
   - L789-877 `_postprocess` → DataProto（借用）
   - L902-1096 `AgentLoopManager`（继承）
   - L1029-1054 parent `generate_sequences`（override）
- <a id="R3"></a>**R3** [`verl/utils/chat_template.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/utils/chat_template.py) L53 — `apply_chat_template`
- <a id="R3a"></a>**R3a** [`verl/utils/config.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/utils/config.py) L23 — `omega_conf_to_dataclass`
- <a id="R4"></a>**R4** [`verl/utils/ray_utils.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/utils/ray_utils.py) L97 — `auto_await`
- <a id="R5"></a>**R5** [`verl/trainer/ppo/ray_trainer.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/trainer/ppo/ray_trainer.py) L824-826 — FQN 解析点
- <a id="R6"></a>**R6** 同 R5 L838-843 — trainer 调点（固定 4 kw）；L1303-1313 — uid 生成 + `batch.repeat(n, interleave=True)`
- <a id="R7"></a>**R7** [`verl/trainer/ppo/core_algos.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/trainer/ppo/core_algos.py) L268-331 — `compute_grpo_outcome_advantage`
- <a id="R8"></a>**R8** [`verl/utils/dataset/rl_dataset.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/utils/dataset/rl_dataset.py) L348-369 — `RLHFDataset.__getitem__`
- <a id="R9"></a>**R9** [`verl/trainer/config/ppo_trainer.yaml`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/trainer/config/ppo_trainer.yaml) — verl base config
- <a id="R10"></a>**R10** [`verl/trainer/main_ppo.py`](https://github.com/volcengine/verl/blob/bec9ef74768dd201881cd4e54cd0385e87caae27/verl/trainer/main_ppo.py) — `run_ppo(cfg)` 入口

### verl 文档

- **Agent Loop 概念页**：<https://verl.readthedocs.io/en/latest/advance/agent_loop.html>（教程聚焦 `AgentLoopBase`；我们用 `AgentLoopManager`，**以源码为准**）
- **GRPO 算法说明**：<https://verl.readthedocs.io/en/latest/algo/grpo.html>
- **vLLM rollout 配置**：<https://verl.readthedocs.io/en/latest/perf/vllm.html>

### SpatialGym 内部文档

- [README.md](README.md) — orientation + Phase 0 step-by-step
- [architecture.md](architecture.md) — 顶层架构决策 + 目录布局 + 依赖图
- [roadmap.md](roadmap.md) — Phase 1+ + verl pin + external references
