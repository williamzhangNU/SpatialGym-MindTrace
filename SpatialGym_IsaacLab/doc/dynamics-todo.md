# Dynamics 模块 TODO

> 设计 / 用法见 [README — Forward Dynamics + Multiple Choice](../../README.md#forward-dynamics--multiple-choice-fd-mc)。
> 调试手册见 [`dynamics-debugging.md`](dynamics-debugging.md)；下文 "recipe #N" 均指该文件。

## 1. 当前 FD-MC 端到端验证

> 这三条全部通过后再开 §2 的新 task 接入。需要 Isaac Lab 环境。

- [ ] **单步 smoke**：跑 recipe #1，`avg_reward / success_rate` 是合法浮点数、`n_invalid_envs == 0`
- [ ] **多步 path**：跑 recipe #3，`path_length=3` 时 action 字符串恰含 2 个 `→`
- [ ] **System prompt 占位符替换**：跑 recipe #10，"Action vocabulary" / "Pick exactly one" / `<answer>` 三个标记都在 system prompt 出现

## 2. 接入其他 task

> 步骤见 README "To opt a new task in"。每接入一个 task：跑 recipe #1 #2 #3 #10 通过后，再写该 task 自己的边界测试（不可达状态 / 极端输入等）。
>
> **每个新 task 都必做**：
> 1. 在 task graph 上设 `action_help`（参考 MR 的 `ACTION_HELP_TEMPLATE`：task env 与 graph 共享单一常量，避免漂移）
> 2. `parse_action` 优先用 `core/utils/parse.extract_answer_tag` 解析 `<answer>` tag、失败回落 task-specific regex（base 已自动注入 `<answer>` 输出说明，task 模板不必重写）
> 3. 若 task 含"非法动作"概念（不可达 / 物理冲突），见 §3

待接入：

- [ ] **PerspectiveTaking** — state = `(agent_az_idx, agent_el_idx, target_az_idx, target_el_idx)`；edges = 视点位移
- [ ] **ActiveClosure** — state = `(current_view, submitted_label_idx)`；edges = 视图切换 / label 提交
- [ ] **SpatialRelation** — state = target placement tuple；edges = 物体放置动作
- [ ] **CameraRelocalization** — state = camera SE(3)；edges = 离散位姿动作
- [ ] **NovelPathDiscovery** — state = agent SE(2) + visited mask；edges = 导航动作

## 3. Task-side 约定（"非法动作"task 必须支持）

> MR 不需要这两条（rotation 总合法、状态总会变）；其他 task 一旦有"不可达 / 物理冲突"概念就必须支持。FD wrapper 已经在等下面两个信号；env 不暴露则退化成"全部成功"。

- [ ] **`info["action_failed"]: Tensor[bool]` per env** —— `_pre_physics_step` / `_get_dones` 通过 `self._step_info["action_failed"] = ...` 暴露上一步是否无效。失败**不**触发 `terminated / truncated`（episode 仍在跑），状态没推进即可。FD `_rollout_random_paths` 已 OR 进 `ever_invalid` → `valid=False` → metric 中剔除。
- [ ] **失败时不更新渲染 buffer** —— `action_failed=True` 时 `_get_observations` / 相机渲染**不**应返回新图，否则 candidate 渲染会出现"换汤不换药"的图、干扰 MCQ。当前是约定，未来可在 `BaseSpatialEnv` 自动 short-circuit。

## 4. 后续扩展（可选）

- [ ] `inverse_mc.py` —— 给 initial + final 反推 action（同样基于 `BaseTaskGraph`）
- [ ] `forward_freeform.py` —— 让 VLM 直接生成下一帧描述 / caption，绕开 MC
