# State API 重构 TODO

> 把 `_pre_physics_step` 里"算下一步 state + 写 sim"的样板抽到 `BaseSpatialEnv`。每个 task env 只需要填 `step_states(actions) → info_dict`。set / commit / get 三件套保持现有语义，新增 `step_states`。
> 关联：[dynamics/README.md](dynamics/README.md)、[base_env.py](../source/spatial_gym_core/spatial_gym/core/base_env.py)、[dynamics/base.py](../source/spatial_gym_core/spatial_gym/core/dynamics/base.py)

## 设计决议（A–D）

| 决议 | 选项 | 理由 |
|---|---|---|
| **A** | `step_states(actions: Tensor) → dict \| None`，**不**传 states | hot path 里调 `get_states()` 会把 batched GPU tensor 转 `list[StateNode]`（per-env `.item()`），违反 isaaclab batched 原则。`get_states` 只在 FD rollout 末尾用一次，是低频 export API。 |
| **B** | `step_states` 返回 info dict，base 自动 `_step_info.update(info)` | 副作用（`action_failed` 等）走结构化通道，task 不再各自手写 `self._step_info["..."] = ...`。 |
| **C** | latched flags（`_done_requested` 等）留 env buffer | 不是 reset 后可移植的物理 state；StateNode 只表"当前可见的位姿/可见性"。 |
| **D** | 内部仍为 batched tensor；`StateNode` 同时提供 default `to_tensors` 和 `from_tensors`（均基于 `@dataclass` fields + dtype 推断；后者用 `{field_name: tensor}` dict-form 与前者对称） | 保留 GPU 向量化；`set_states`/`get_states` 的拆装样板下沉到 dataclass；简单 task（scalar / numeric-tuple 字段）零 override，复杂 task（canonicalization / None slot）按需 override。 |

## 不要破坏的边界

- **`commit_states` 不含 render** —— 只做 sim 写入；render/sync 留 lifecycle
- **`step_states` / `commit_states` / `_render_warmup` / `_sync_and_render` 全部必须 batched** —— 禁止 `for i in range(N)` 走 Python；用 mask / `torch.where` / `gather` / 全局 `sim.render()` 等。现状 base 的两个 render helper 已经 batched，子类不要回退。
- **`set_states` 仍是 buffer-only** —— 不写 sim
- **副作用走 return dict** —— 不要在 `step_states` 内部直接写 `self._step_info`，除非是 task-specific 不易序列化的副作用（如 SR 的 `_feedback`）
- **不开 `_pre_apply` / `_post_apply` 这类额外 hook** —— latched flag 更新等动作处理本身就是 `step_states` 的职责，base 只保留 `step_states` 一个 override 点

## Core 改动（一次到位）

- [x] `base_env.py` 加 `step_states(actions) → dict | None` 抽象（默认 `NotImplementedError`）
- [x] `base_env.py` 用 Lifecycle model 重写 `_pre_physics_step` 默认实现；class docstring 加 Lifecycle 段
- [x] `base_env.py` 加 `_as_tensor(x, dtype=torch.long) → Tensor` helper
- [x] `dynamics/base.py`：`StateNode` 从 `= Hashable` alias 升级为 `ABC`，**both** `to_tensors(states, device) → dict[str, Tensor]` 和 `from_tensors(buffers, ids) → list[StateNode]` 提供基于 `dataclass fields` + dtype 推断的 default impl；task subclass 通常零 override
- [x] FD smoke (recipe #1) 跑通确认 base 没破坏 dynamics 路径

## 每 task 迁移清单（每个都要做这 4 步）

1. **StateNode 子类**：通常零 override —— 继承 `to_tensors` / `from_tensors` 默认实现。只在字段需要归一化（如 MR 的 hemisphere）/ 嵌套 / `None` 处理时 override 对应方法。
2. **重写 `set_states` / `get_states`**：调用 `to_tensors` / `from_tensors`（dict-form：env 构造 `{field_name: self._<buffer>}` 视图传入）
3. **新增 `step_states`**：把当前 `_pre_physics_step` 里"算 state + 写 buffer"的代码搬过来；删掉子类自己的 `_pre_physics_step`（继承 base 默认）。如果还有 NON-state bookkeeping（如 latched done 标记），保留自定义 `_pre_physics_step` 并 `super().__init_subclass__` 风格地组合
4. **Smoke 验证**：random agent 单 episode 跑通；FD recipe #1 + #3 + #10 通过

### 任务列表

- [x] **MentalRotation** — 起手 task，state 最简单（quat-only）。`step_states` 用 `quat_mul` / `quat_from_angle_axis` batched 算 delta。`_done_requested` 留 env buffer。**待 smoke 验证**。
- [x] **PerspectiveTaking** — state = `(agent_az_idx, agent_el_idx)`；out-of-range el → `info["action_failed"]`。`PerspectiveState` 零 override（默认 dataclass-fields 推断够用），env I/O 走 dict-form。`_reset_idx` 两次写相机改用 `commit_states(env_ids_t)`。**待 smoke 验证**。
- [x] **ActiveClosure** — state = `(current_view, reveal_count)`；reveal 越界 → `action_failed`。`ViewState` 零 override。`_cache_instancers` 多缓存 `_num_voxels_t` / `_reveal_step_t`，`step_states` 用 `torch.where + clamp` 全 batched 算下一 reveal pointer。Visibility 更新仍归 `commit_states`，`_reset_idx` 改用 `commit_states(ids)`。**待 smoke 验证**。
- [x] **CameraRelocalization** — state = `(pos_ix, pos_iy, yaw_idx)`；`apply_forward_tensor` 已经是 batched 实现，直接搬入 `step_states`。`PoseState` 零 override（buffer view 拆 `_pos_idx[:, 0]` / `[:, 1]`）。blocked move → `action_failed`。`_reset_idx` 两 pass 写相机改用 `commit_states(env_ids_t)`。**待 smoke 验证**。
- [ ] **SpatialRelation** — 暂留：env 主体即将重写（per-target tuple state + ragged `None` slot + 字符串 feedback 跟新 API 契合度不好）。等重写后直接按新 API 一次到位，不走"先实现旧 API 再迁移"的弯路。当前 `step_states` / dict-form I/O 改动作为参考实现保留。
- [x] **NovelPathDiscovery** — 暂留 skeleton（env 主体未实现）。等主体补完时直接按新 API 一次到位，不走"先实现旧 API 再迁移"的弯路。

## Reset 路径（顺便清理）

各 task 的 `_reset_idx` 里手写 `self._write_poses(...)` / `self._write_camera_poses(...)` 等也是同一坨 sim 写入代码，可以替成 `self.commit_states(env_ids)`。两阶段渲染（goal-then-init）的模式保留，只是写入接口统一。

## 验证矩阵

每个 task 迁移完成的标准：

| 检查项 | 命令 / 期望 |
|---|---|
| Random agent 跑通 | `python scripts/evaluate.py --task SpatialGym-{Task}-v0 --agent random --headless env.num_variations=2 env.num_repeats=2` 一个 episode 不报错；打印合法 `avg_reward` / `success_rate` |
| 行为不变 | 同 seed 下 trajectory 跟 main 分支一致（可选：抓 episode 末态对比） |
| FD-MC smoke | recipe #1：`avg_reward` 合法、`n_invalid_envs == 0` |
| FD-MC path | recipe #3：`path_length=3` action 字符串含 2 个 `→` |
| FD-MC prompt | recipe #10：3 个标记 (`Action vocabulary` / `Pick exactly one` / `<answer>`) 都在 |

## Physics-task future-proof（不在本次实施，但 API 要兼容）

当前所有 task 都是 kinematic：`step_states` 直接 mutate state buffer、`commit_states` 把 buffer 推到 sim。未来若加 physics task（接触、PD 控制、自然演化），**不需要改 base 骨架**，只需重新解释两个 hook 的语义：

| Hook | Kinematic task | Physics task |
|---|---|---|
| `step_states(actions)` | 算新 state，写 batched buffer | 把 actions 转 control input (joint targets / torques)，写到 articulation |
| `commit_states()` | buffer → sim (`_write_poses` 等) | 可能 noop 或 `scene.write_data_to_sim()` |
| `_post_physics_step` (DirectRLEnv hook) | 不用 | 读 sim 真值同步回 buffer，使 `get_states` 反映演化后状态 |

**FD 对此完全透明**：FD 通过 `env.step(actions)` 触发 lifecycle，从来不直接调 `step_states`。这就是 [forward_mc/sim.py:121](../source/spatial_gym_core/spatial_gym/core/dynamics/forward_mc/sim.py#L121) 现在的做法，重构不改。

## 不在本次范围

- 把 `step_states` 暴露给 graph 层做 "no-sim oracle"（FD 推 state 不靠 sim.step）— 列为后续 [dynamics/README.md §4](dynamics/README.md#4-后续扩展可选) 的潜在扩展，本次只保证 lifecycle 路径
