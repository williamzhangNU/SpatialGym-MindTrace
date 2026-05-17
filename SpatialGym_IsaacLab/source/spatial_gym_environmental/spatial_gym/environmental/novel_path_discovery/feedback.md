# `novel_path_discovery_env.py` — 专项审计 feedback

> 审查范围：仅 `novel_path_discovery_env.py`（624 行，HEAD）。
> 对照对象：
> - `tracker_implementation_notes.md` §1（locked 原则）/ §2（框架契约）/ §3（CR PR review lesson）/ §4.1–§4.7（locked 实施细节）/ §5（复用 plan）/ §6.1（file layout）
> - `camera_relocalization/camera_relocalization_env.py`（434 行；post-sync template）
> - `figural/mental_rotation/mental_rotation_env.py`（327 行；学长亲写最权威 template）
> 审查方式：先逐节对照 plan 的 lock 项，再跟 CR/MR 模板做 pattern diff，最后单独评估「是否抽 file」问题。

## 0. 一句话结论

- **功能正确性 PASS** — §4.1–§4.7 所有 lock 在代码里都有对应实现，且语义正确。
- **结构上不建议拆 file** — 详 §A，CR/MR 都同结构；NPD 多出的 ~190 行全是 task-inherent 的 sequence + K-pass demo 复杂度，没有 §1.2 trigger。
- 主要 issue 是 **docstring/注释还停留在 K_MAX=5、ACTION_SPACE=10 的旧版**（B-2 / B-3），不影响行为，但读起来误导。剩下是几个 mirror CR 的小项 + `_extract_images` D2H 还能再 batch（M-1）。

---

## §A. “要不要抽 file / 抽方法” 的判断

### A.1 跟 CR/MR template 比对（plan 的硬约束）

| File | 行数 | Env class? | VLMEnv class? | 模块级 helper? |
|---|---|---|---|---|
| `mental_rotation_env.py` | 327 | ✅ inline | ✅ inline (line 259+) | 多处 |
| `camera_relocalization_env.py` | 434 | ✅ inline | ✅ inline (line 357+) | 0 |
| `novel_path_discovery_env.py` | **624** | ✅ inline | ✅ inline (line 501+) | `_sample_pair_for_tier`、`_parse_sequence` |

`tracker_implementation_notes.md §1.2` 明文：

> 不是硬上限：file 行数本身不是 KPI；不要为凑数 pre-emptively 拆 file，也不要"我先 monolith 写完再拆"。
> 判断 trigger：(1) 两个明显不同 responsibility / (2) 跨 task 复用 / (3) 独立 testable 的算法 → 拆 utils。
> Anti-trigger：单纯"行数多"但全是 lifecycle / 同 responsibility → **不**拆。

NPD 的 624 行全部是 **single task 的 env+vlm lifecycle**（一个 responsibility），不命中任何 trigger。

### A.2 逐块体检：可以抽吗？

| 块 | 行 | CR 同位置怎么放 | 结论 |
|---|---|---|---|
| `_sample_pair_for_tier` (module-level) | 50–65 | CR 把它放 `navigation_utils.py::sample_pair_for_tier`（task-private util file） | **可考虑跟 CR 对齐** —— 见 N-2，但这是 naming 一致性问题，不是“非抽不可” |
| `NovelPathDiscoveryEnv.__init__` | 87–153 | CR `__init__` 65–123（59 行） NPD 67 行 | 同结构；保留 |
| `episode_info` / factories | 155–179 | CR 完全同 pattern | 保留 |
| `step_states` | 183–248（66 行） | CR `step_states` 单 column 19 行；NPD 因为是 K_MAX 列 loop 必然更长 | 保留 — sequence-loop 是 NPD 独有 |
| `_get_observations / _get_dones / _get_rewards` | 253–277 | 同 pattern | 保留 |
| `_reset_idx`（含 K-pass 渲染） | 281–370（90 行） | CR `_reset_idx` 86 行（2-pass 渲染） | 同结构；保留 |
| `_preload_variations` / `_write_camera_poses` | 374–434 | 跟 CR 几乎逐行对齐 | 保留 |
| `get_states` / `set_states` / `commit_states` | 443–464 | CR 完全同 pattern | 保留 |
| `_parse_sequence` (module-level) | 472–498 | CR 把 parse 直接 inline 在 `VLMEnv.parse_action` 里（10 行） | 保留 — NPD parser 27 行+多状态分支，写成 module-level 纯函数比 inline 更可读 |
| `NovelPathDiscoveryVLMEnv` | 501–624 | CR 117 行 / NPD 124 行 | 同体量；保留 |

→ **没有任何一块达到 §1.2 抽 utils 的 trigger**。即使是最长的 `_reset_idx`，也只有 90 行单一 responsibility（per-env episode setup），和 CR 的 86 行 reset 是同一类。

### A.3 demo keyframe 渲染段是不是该拎成 `_render_demo_keyframes()`？

考虑过把 `_reset_idx:348-370` 的 K-pass loop 拆成 `def _render_demo_keyframes(self, env_ids, keyframe_lists)` 私有方法。

- 优点：`_reset_idx` 主线缩到 ~60 行，可读性 +1。
- 缺点：需要传 4–5 个 `self.` buffer view 到 helper 里，参数列表会比 inline 还啰嗦；并且 CR 的 “2-pass 渲染（goal/init）” 也是直接写在 `_reset_idx` 里没拆 helper。
- 结论：**不拆，跟 CR pattern 对齐**。如果你之后要给 reset path 写单元测试再说（那时拆 helper 才有 testability 收益）。

---

## §B. 对照 plan 逐节兑现状态

### B.1 §4.1 step + turn budget — ✅ PASS

- `cfg.episode_length_s = cfg.max_episode_steps * cfg.decimation * cfg.sim.dt` 在 `__init__:92` 同步——跟 CR `__init__:71` 完全对齐
- `_reset_idx:319-322` 写 `_max_step[i] = ⌈0.85 × L_demo⌉.clamp(min=1)` ✅
- `_get_dones:273` 用 `self._step_count >= self._max_step` 触发 truncate ✅
- `_max_step` per-env tensor 而不是 cfg-level scalar，符合 §4.1 “per-pair 不固定” lock

### B.2 §4.2 goal-cell entry semantics — ✅ PASS

- `step_states:221-225` 用 `apply_forward_tensor(check_goal=True, goal_pos=self._goal_pos_idx)` ✅
- `goal_entered`、`walked_cells` 4-tuple 全部用上 ✅
- 跟 blocked-revert 的非对称语义在 `apply_forward_tensor` 里（§4.2 lock）—— env 端代码上读起来正确

### B.3 §4.3 sequence encoding — ✅ PASS（但 docstring 漂移见 B-3）

- `step_states:194-195` 用 `actions[:, 0::2]` / `actions[:, 1::2]` 切 column，跟 §4.3 lock 的 `[act_0, mult_0, act_1, mult_1, ...]` flat layout 对齐 ✅
- `step_states:206 for k in range(K_MAX)` + `active.any()` 短路 ✅（§4.3 “active 短路” lock）
- 多 column 间累积 `blocked / new_goal_this_turn / walked_total` 正确 ✅
- `_parse_sequence:481-498` 完整覆盖 spec 的 5 类 fail：empty / >K_MAX / 非法 token / mult on 非 move_forward / mult<1 ✅
- `parse_action:520-543` 第 0 列走 `action`、其余走 `extras` 的 base API 约束满足 ✅

### B.4 §4.5 max_turns — ✅ PASS（spec 落点在 cfg / orchestrator，env 端 0 改）

- env 端不限 turn ✅（`_get_dones` 只看 step_count + goal_entered，没 turn cap）
- `task_settings()` 的 `expected_orchestrator_max_turns: 25` 是审计点，不在本 file ✅

### B.5 §4.6 demo keyframe lifecycle — ✅ PASS

- `_demo_images: (N, K_MAX_KEYFRAMES, H, W, 3) uint8` buffer ✅（line 135-138）
- `_demo_K_count: (N,) long` per-env 真实 K ✅（line 139）
- `_reset_idx:348-364` K-pass render：每 pass 找出 `K_count > k` 的 active env、写 pos/yaw、`commit_states` + `_sync_and_render`、再把 rgb 写进 `_demo_images[active_t, k]` ✅
- `_reset_idx:366-370` 最后一 pass 把所有 env 设回 Start state（= `inits_t`，即 demo_path[0]）✅
- `_reset_idx:334-338` `K_count > K_MAX_KEYFRAMES → RuntimeError`（§4.6 防御 lock）✅

### B.6 §4.7 obs tensor — ✅ PASS

- `_get_observations:253-264` `(N, K_MAX_KEYFRAMES + 1, H, W, 3) uint8` ✅
- 用 `to_uint8_rgb(obs["image"])` 转 base 的 float current → uint8（§2.2 reuse mandate）✅
- VLM 的 `_extract_images:545-563` 做 step-dependent slice（turn 0 → first K demo frames，turn ≥1 → 单张 current）✅

### B.7 §1.6 / §1.4 / §3 — ✅ PASS（少量小漂移见 N-x）

- `make_act_idx(ACTIONS)` 自动表 ✅（在 `constants.py`，不是这个 file）
- 没有手算 ACT 索引常量 ✅
- ASCII section divider（`# -- Step hooks --`、`# ---`） ✅
- 没有全角 box-drawing 字符 ✅
- `PoseState` 默认 `to_tensors / from_tensors` 复用 ✅（line 443-459）
- `_done_requested` style latched flag → NPD 用 `_goal_entered`（line 130 + 244）✅

### B.8 §2.1 / §2.2 框架契约 — ✅ PASS

- 没 override `_pre_physics_step` ✅（base lifecycle）
- `commit_states(env_ids)` buffer→sim、不含 render ✅
- `set_states / get_states` 走 `PoseState.to_tensors / from_tensors` 默认 impl ✅
- `parse_action` 失败返回 `{"action": None}` ✅（line 533）
- `parse_action` 用 `extract_answer_tag(text) or text` 优先 `<answer>...</answer>` ✅（line 479）
- `get_system_prompt` `super().get_system_prompt().format(step=cfg.move_step)` ✅（line 565-567）
- `_extract_images` 用 `to_uint8_rgb` 间接（已经在 `_get_observations` 转完）✅

---

## §C. 实际 findings（按优先级）

### HIGH — 0 项

没有改了之后能修 bug 的项。runtime 行为对得上 spec lock。

### MEDIUM

#### M-1. `_extract_images` turn-0 路径 per-frame `.cpu().numpy()` 没 batch

- **位置**：line 557-562
  ```python
  for i in range(self.num_envs):
      if ep_lens[i] == 0:
          k = int(k_counts[i])
          out.append([batch[i, j].cpu().numpy() for j in range(k)])
      else:
          out.append([batch[i, -1].cpu().numpy()])
  ```
- **问题**：turn 0 时 `K=20 envs=16` → 320 次单独 D2H sync。GPU→CPU sync 每次都触发同步点，对 reset 启动时间有可观影响。
- **修法**：每 env 一次 D2H 整段 `(k, H, W, 3)` 子张量：
  ```python
  if ep_lens[i] == 0:
      k = int(k_counts[i])
      sliced = batch[i, :k].cpu().numpy()  # 一次 D2H
      out.append(list(sliced))
  else:
      out.append([batch[i, -1].cpu().numpy()])
  ```
- **为什么是 MEDIUM**：function 是 reset-after-init 的 hot path，但 turn ≥1 路径不受影响；改完只 reset 启动那一下变快。功能正确不阻塞。

#### M-2. `sample_random_action` chain 长度上限 = 3，K_MAX=25 boundary 永不被 random smoke 覆盖

- **位置**：line 616 `n = rng.choice([1, 1, 1, 2, 2, 3])`
- **问题**：random agent 永远不出 4-token 以上的 chain，runtime path 上的 sequence 边界（4 ≤ K ≤ K_MAX 的 column-loop 短路、长 chain 内 partial-goal 等）只能靠单测 cover。
- **修法（建议）**：保留偏短 chain 但偶尔出长的：
  ```python
  n = rng.choices([1, 2, 3, 4, 5], weights=[0.5, 0.2, 0.1, 0.1, 0.1])[0]
  ```
  既不会把 step budget 烧光，又能让 G2 random smoke 真正命中长 chain 边界。
- **为什么是 MEDIUM**：当前实现并不错，只是 smoke coverage 留了盲区，更像是 Phase E 准入项。

### NIT / 文档漂移

#### N-1. class docstring + cfg 注释还是 K_MAX=5 / ACTION_SPACE=10 时代的写法

> 这是这个 file 里**最值得 sweep 的一项**，因为读 docstring 的人会被误导。

| 位置 | 现在写的 | 实际 | 修法 |
|---|---|---|---|
| `NovelPathDiscoveryEnv` docstring line 81-82 | `Actions ``(N, 10)`` — five ``[action_idx, multiplier]`` pairs flat: ``[act_0, mult_0, act_1, mult_1, ..., act_4, mult_4]`` (NOOP-padded).` | `K_MAX=25`, `ACTION_SPACE=50`，row layout `[act_0, mult_0, ..., act_24, mult_24]` | 改成 `Actions ``(N, ACTION_SPACE)`` — ``K_MAX`` ``[action_idx, multiplier]`` pairs flat`，并加一句指 `constants.py::K_MAX/ACTION_SPACE` |
| `NovelPathDiscoveryEnv` docstring line 71-74 | "up to ``K_MAX`` per turn" | ✅ K_MAX 是引用，OK | — |

(同样的旧值 `(N, 10)` / `K_max=5` 还散落在 `tracker_implementation_notes.md` 几处 checklist，不属于这个 file，不在本次 scope。)

#### N-2. `_sample_pair_for_tier` 命名跟 CR `sample_pair_for_tier` 不一致（仅前缀）

- CR 在 `camera_relocalization/navigation_utils.py` 用 `sample_pair_for_tier`（公共 helper），NPD 在本 file 模块级用 `_sample_pair_for_tier`（私有）
- 两处实现是真有差异（CR 用的 pair schema 跟 NPD 略不同），所以 §5.3 “NPD 写自己的”是对的；但 naming 前缀不对齐就是 §1.4 “Naming” 的潜在 drift
- **修法**：`_sample_pair_for_tier` → `sample_pair_for_tier`（drop underscore），跟 CR 命名对齐。0 行为变化、0 import 变化（function 是 module-private 的，没 export）
- **为什么不抽到 shared 层**：CR/NPD 的 pair schema 不一样（CR 没有 `tier` 字段那种程度的差异），勉强抽到 `environmental/utils/` 反而需要加 schema 适配参数，违反 §1.1 “不要以防万一的抽象”

#### N-3. `step_states:193` `device = self.device` 的局部别名可以删

- **位置**：line 192-193
  ```python
  N = self.num_envs
  device = self.device
  ```
- 后面 `torch.zeros(N, dtype=..., device=device)` 用了三次 `device`。inline 也行，4 个字符的局部别名属于个人偏好。CR 同位置直接写 `self.device`。
- **优先级**：极低，纯一致性。**不改也行。**

#### N-4. `sample_random_action` docstring 跟 chain weights 不一致

- **位置**：line 609-614
  ```python
  """Sample a 1- to 3-action sequence (weighted 50% / 33% / 17%)."""
  ```
- 这是真实计算后的值（`[1,1,1,2,2,3]` → 3/6 / 2/6 / 1/6），写法精确。但跟 M-2 建议改 weight 那一刻就过期了。
- **建议**：跟 M-2 一起改 docstring（或干脆别写百分比，写 “bias toward short chains”）。

#### N-5. 注释里几处“K-pass demo render”说“mirror CR render-twice”是过度引述

- **位置**：line 345-347 注释
  ```python
  # K-pass demo render: at pass k each env with K_count > k renders its
  # k-th keyframe. ``_sync_and_render`` renders all envs in batch, so
  # idle envs are simply not written into ``_demo_images`` this pass.
  ```
- 当前注释已经写得挺好；之前版本曾经引 CR 的 “2-pass” 现在这版本删了 ✅。**这一项已是 PASS，写在这里仅作 audit log 备查。**

#### N-6. 私有 buffer 跨 obj 访问 (`self.env._demo_K_count`、`self.env._L_demo` 等)

- **位置**：line 555 / 572 / 594 / 597
- VLMEnv 直接读 env 的私有 buffer（带下划线前缀）。CR `CameraRelocalizationVLMEnv` 同 pattern（虽然 CR 不读 K，所以不那么明显）
- 这是 Python 惯用法，跟 “container/contained class 互信”一致；不算 bug，但可以暴露 `@property` 让 VLMEnv 通过 public API 读，未来 buffer 改名时 backward-compat 更稳
- **优先级**：低，不阻塞；如果做也是 Phase F 跟 CR 一起改

---

## §D. 体检通过的项目（明确 PASS，仅备查）

- `__init__:103-106` mixed `dataset_type` → `RuntimeError` ✅（§5 lighting consistency）
- `__init__:111-113` `configure_lighting(prim_prefix="NovelPathDiscovery")` ✅（§3 prim prefix）
- `__init__:142` `_demo_labels: list[list[str]]` Python list（短字符串，不该上 tensor）✅
- `__init__:148` 单一 `_grid_step` 在 `_preload_variations` 里 invariant-check ✅
- `_preload_variations:387-401` `var_id==0` 记 step + 后续 var 不一致 raise；`len(unique_entries) != cfg.num_variations` 改成 explicit RuntimeError（不是裸 assert）✅（之前版本是 bare assert，现在已修）
- `_get_dones:276` `self._step_info["success"] = terminated.clone()` 防 DirectRLEnv 自动 reset 时 alias 清零 ✅（§9 audit lesson 留下来的 fix）
- `step_states` 完全 batched，column loop 是 K_MAX=25 这个低频小循环，符合 §1.1 “Python loop 仅低频路径” ✅
- `step_states:210` `active = ~is_noop & ~blocked & ~new_goal_this_turn & ~self._goal_entered` 完整短路 ✅
- `step_states:233` `delta = is_left.long() - is_right.long() + 2 * is_back.long()` mod 4 ✅（turn_back = +2 ≡ -2 mod 4）
- `step_states:235` `walked_total += is_turn.long()` 让 turn 也算 1 step（§5 counting rule）✅
- `parse_action:543` 返回 dict 长度 = `2*K_MAX - 1 = 49`（base API 要求 `extras` 长度 = `action_space - 1`）✅
- `_extract_images:554-555` `episode_length_buf.cpu().tolist()` + `_demo_K_count.cpu().tolist()` 改成单次 D2H（不再 per-env `.item()` chatter）✅（之前版本被 audit 抓过，已修）
- `format_observation:586-589` 同时正确处理 `info.get("action_failed")` 和 `info.get("extras", {}).get("walked_cells")` 的 dict-or-None 形状 ✅
- `format_observation:573-583` turn 0 demo 文本同时带 `IMAGE_PLACEHOLDER` 占位符 + label，跟 base `_text_to_tensor` 的 placeholder 替换对齐 ✅
- `get_fail_prompt:601-607` 仅描述 grammar、保留 CURRENT view 占位符 ✅

---

## §E. 修复 checklist（建议合一个 commit）

按优先级排，预计总 effort < 30 min：

1. **N-1** docstring `(N, 10)` / `five [...]` → `(N, ACTION_SPACE)` / `K_MAX [...]`，加 `constants.py` reference（最值得做）
2. **M-1** `_extract_images` turn-0 改 batch D2H（reset 启动小幅加速）
3. **M-2** `sample_random_action` chain 长度上限拉到 5 + weights 调整（让 random smoke 真正 cover 长 chain）
4. **N-2** `_sample_pair_for_tier` → `sample_pair_for_tier`（CR naming 对齐，drop underscore）
5. **N-4** docstring 跟 M-2 同步改

不建议做（都属于 §1.2 的 anti-trigger）：

- ❌ 把 `_parse_sequence` 抽到独立 `parsing.py`（CR/MR 都 inline；27 行的 module-level 纯函数已经够干净）
- ❌ 把 `NovelPathDiscoveryVLMEnv` 抽到独立文件（CR/MR 都 inline 在同一 `*_env.py`）
- ❌ 把 `_reset_idx` 的 K-pass demo 渲染抽 helper（CR 的 2-pass 渲染也 inline 在 `_reset_idx` 里）
- ❌ 把 `_sample_pair_for_tier` 移到 `environmental/utils/`（pair schema 跟 CR 不同，会引入 §1.1 “以防万一抽象” 反例）

---

## §F. Verdict

**`novel_path_discovery_env.py` 实现 PASS**：所有 §4.x lock + §1 / §2 / §3 hard rules 都对得上，跟 CR/MR template 同结构、无功能 bug。剩下的都是 doc-string 与 perf 的 nice-to-have，按 §E 顺手 sweep 即可，不阻塞 Phase E smoke。

---

# Phase C / Phase D — 全相关文件审计

> 审查时间：相对当前 workspace HEAD。  
> **Phase C 范围**（tracker §10.1 steps 10–16 / §6.1）：NPD task 目录下 6 个 runtime Python + `environmental/__init__.py` 注册 + 对 shared `environmental/constants.py`、`utils/navigation.py`、`utils/scene.py` 的消费契约。  
> **Phase D 范围**：`assets/utils/generators/environmental/novel_path_discovery/` 下 4 个交付物 + 与 `precompute_state_graph.py` / CR phase-1 的前置关系。  
> **测试**：`tests_jingwen/novel_path_discovery/test_npd_parse.py` +（间接）`tests_jingwen/test_apply_forward_parity.py`（`check_goal=True` 路径）。  
> **对照**：`tracker_implementation_notes.md` §4.x / §5 / §6.1、`tracker_phaseCD_verification.md`。

## G0. 文件清单与 verdict 一览

| 路径 | 角色 | Verdict |
|------|------|---------|
| `novel_path_discovery/__init__.py` | gym.register | ✅ PASS |
| `novel_path_discovery/constants.py` | ACTIONS / K_MAX / ACTION_SPACE / KEYFRAMES / regex | ✅ PASS |
| `novel_path_discovery/novel_path_discovery_env_cfg.py` | Scene/Env/VLM cfg + task_settings + `<answer>` in template | ✅ PASS |
| `novel_path_discovery/novel_path_discovery_env.py` | Env + VLMEnv + parse | ✅ PASS（见上文 §A–§F；docstring/perf 小项） |
| `novel_path_discovery/novel_path_discovery_metrics.py` | score 公式 + extras source-of-truth | ✅ PASS |
| `novel_path_discovery/demo_utils.py` | keyframe + format_executed | ✅ PASS |
| `environmental/__init__.py` | 触发 NPD + CR register | ✅ PASS |
| `environmental/constants.py` | PoseState / FORWARD_* / ACTION_HELP | ✅ PASS（与 preprocess 的 `2` 硬编码有文档约定） |
| `environmental/utils/navigation.py` | `apply_forward_tensor(..., check_goal=)` | ✅ PASS（NPD 依赖路径已合入） |
| `environmental/utils/scene.py` | `load_variation` → `pairs` | ✅ PASS |
| `.../novel_path_discovery/precompute_npd_demo.py` | Phase-2 demo + tier | ✅ PASS |
| `.../novel_path_discovery/generate_npd_manifest.py` | manifest + `--min-d*` | ✅ PASS |
| `.../novel_path_discovery/run_preprocess.sh` | 编排 | ⚠️ MEDIUM（见 G5） |
| `.../novel_path_discovery/README.md` | 运维文档 | ✅ PASS（tier 13/15.5 与代码一致） |
| `tests_jingwen/novel_path_discovery/test_npd_parse.py` | 单测 | ⚠️ **HIGH**（见 G6 — standalone 在当前 stub 下会崩） |

**总评**：Phase C/D **实现层面 PASS**；最大缺口在 **单测 harness 与 parser 锚点**、以及 **tracker_phaseCD_verification / 部分 tracker 旧 checklist 与实现对齐**（文档层，不阻 runtime）。

---

## G1. Phase C — 逐文件要点

### `__init__.py`

- `SpatialGym-NovelPathDiscovery-v0` + `env_cfg` / `random` / `api` entry points 与 CR 同 pattern ✅  
- 无多余 re-export ✅  

### `constants.py`

- §1.6：`ACTIONS` 四元、无 `done`；`ACT_IDX = make_act_idx` ✅  
- `ACTION_RE` + `fullmatch` 语义与 §4.3 / CR 一致 ✅  
- `TOKEN_SEP_RE` ASCII + 全角逗号 ✅  
- `K_MAX=25`、`ACTION_SPACE=50` 与 §8 Q6 / §4.3 closed 表一致 ✅  
- `K_MAX_KEYFRAMES=22` 与 worst-case `L_demo+1` 推导一致 ✅  
- `KEYFRAME_FORWARD_CAP=3` 与 preprocess `MAX_CONSECUTIVE_FORWARDS` 对齐 ✅  
- `TURN_PENALTY_ALPHA=0.05` 与 metrics 一致 ✅  

### `novel_path_discovery_env_cfg.py`

- `action_space = ACTION_SPACE`、`max_episode_steps=25`、双路径 truncation 注释清晰 ✅  
- tier 注释 **13/15.5** 与 `precompute_npd_demo._TIER_T1/T2` 一致 ✅（优于仍写 12.5/15.5 的 repo 外 `doc/tasks/README.md`）  
- `task_settings()` 含 `k_max_actions_per_turn`、`k_max_keyframes`、`expected_orchestrator_max_turns: 25` — 满足 §4.5 audit trail ✅  
- `system_prompt_template` 内含 `<answer>...</answer>` 且允许多 action chain — 与 `with_answer_tag` 短路一致，避免 base 默认 “exactly one action” 冲突 ✅  

### `novel_path_discovery_metrics.py`

- 公式 `success × min(L_opt/used_steps,1) × 1/(1+α·max(turns-1,0))` 与 `tracker_diff_metrics.md §A''` 一致 ✅  
- `turn_count` / `step_count` 从 `traj[-1]["extras"]` 读，fallback `real_turns` — Opus H1 fix ✅  
- `action_sequence` 用 `extract_answer_tag(raw_text) or raw_text` — 与 orchestrator 落盘字段对齐 ✅  
- `super().compute` 起步 ✅  

### `demo_utils.py`

- `extract_keyframes` 与 preprocess 的 cap=3、Start/(Goal state) 标签语义与 `tracker_interaction.md §4c` 一致 ✅  
- 末尾 `assert len(keyframes) > 1` 带清晰 invariant 文案 ✅  
- `format_executed` 三种终止（blocked / partial-goal / dropped-after-goal）与 env `walked_cells` + `action_failed` 契约一致 ✅  
- `_YAW_DIFF_TO_TURN`：`yaw_diff` 为 0 时 `.get(..., "turn_left")` — 规范路径不应出现 0 diff；若 preprocess 产出非法相邻同 yaw 同 pos 会误标为 `turn_left`（**极低概率**，依赖 preprocess 不变量）→ 记 **LOW**，可不修  

### `environmental/__init__.py`

- `from . import novel_path_discovery` 触发 register，与 CR 对称 ✅  

### Shared 层（NPD 消费）

- `environmental/constants.py`：`FORWARD_STEP_CELLS=2` 与 preprocess 硬编码互指注释完整 ✅  
- `scene.py`：`load_variation` 解析 `meta["pairs"]` → `WalkableData.pairs`，NPD `_sample_pair_for_tier` 消费 `tier` 字段 — dataflow ✅  
- `navigation.py`：`check_goal=True` 分支与 NPD `step_states` 一致 ✅  

---

## G2. Phase D — 逐文件要点

### `precompute_npd_demo.py`

- Prefilter：`state_iou ≤ 0.35`、`L_opt ∈ [6,12]` ✅  
- Waypoint k=1、长度比 `[1.5, 1.75]·L_opt`、shape / grid_iou / fov_iou 约束与 `tracker_demo_gen.md` §v2 一致 ✅  
- `d_score = L_demo * (2 - fov_iou)`、tier **13 / 15.5** ✅  
- BFS 顺序与注释 “bit-identical to compare_methods” 可追溯 ✅  
- `md5` 定种 shuffle、不用 Python `hash` ✅  
- `_write_pairs` compact `pairs` 行利于 `grep`/`jq` ✅  

### `generate_npd_manifest.py`

- 与 CR generator 形状一致：相对路径、`difficulty_counts`、`visibility` 条件字段 ✅  
- `--min-d1/d2/d3` 过滤 ✅（`tracker_phaseCD_verification.md` A10 仍标 ⚠ smoke，属 Phase E 范畴）  

### `run_preprocess.sh`

- `set -euo pipefail`、conda `spatial_gym`、`WORKERS` 环境变量 ✅  
- **MEDIUM**：phase-2 某 dataset 失败后仍执行 `[2/2]` manifest；最终 exit 1 但可能留下“半新半旧” manifest。建议 fail-fast 或在 header 注明“失败时勿用 manifest 做 benchmark”。  

### `README.md`

- Prereq、pipeline 命令、tier 13/15.5、schema 表与实现一致 ✅  
- “Expected stats” 段落为经验值 — 与全量 corpus 数字可能略有偏差，**LOW**（文档性质）  

---

## G3. 测试与 audit credibility

### G6. `test_npd_parse.py` — **HIGH：当前 standalone 运行会失败**

在本环境执行：

`python3 tests_jingwen/novel_path_discovery/test_npd_parse.py`

在 `_setup_stubs()` 把 `spatial_gym.core` 替换成**扁平** `ModuleType` 后，加载 `novel_path_discovery_metrics.py` 时执行：

`from spatial_gym.core.utils.answer_tag import extract_answer_tag`

会报 **`ModuleNotFoundError: No module named 'spatial_gym.core.utils'`**（因为 stub 的 `core` 不是带 `utils` 子包的 package）。

- **影响**：README 写的 “standalone `python test_npd_parse.py`” 在干净环境**不成立**；Phase C “24/24 pass” 的可复现性打折。  
- **建议修法**（择一）：在 `_setup_stubs` 里补最小 stub：`spatial_gym.core.utils`、`spatial_gym.core.utils.answer_tag`，挂上 `extract_answer_tag`（可转发真实实现或 noop+仅测试用到的行为）；或文档要求先 `pip install -e` 且**不**覆盖 `spatial_gym.core` 为扁平 stub。  

### G7. Parser 测试仍是 reference re-impl

- `_parse_sequence_reference` 仍跳过 production 的 `extract_answer_tag(text) or text`（`scope = text`），与 `novel_path_discovery_env._parse_sequence` 不完全同路径 ✅ 已在 `env.py` 专项里记 MEDIUM。  
- 建议加 A14–A16：`<answer>...</answer>`、junk prefix、多 tag（与 `extract_answer_tag` 语义一致）。  

### G8. `test_apply_forward_parity.py`

- Phase C 依赖 `apply_forward_tensor(..., check_goal=True)`；须保证 CI/本地仍 **19/19**（本 audit 未在容器内全跑 parity，**记为 Phase E gate**）。  

---

## G4. 跨文件 / tracker 一致性（非代码）

| 项 | 状态 |
|----|------|
| `tracker_phaseCD_verification.md` D1 仍写 `K≤5` | ⚠ 与 `K_MAX=25` 不一致，应改为 “≤K_MAX（25）” 或脚注指 §8 Q6 |
| `tracker_implementation_notes.md` §10.1 checklist 旧 `(N,10)` / `K_max=5` | ⚠ 与 §4.3 closed 表冲突；应 sweep 旧 bullet |
| `tracker_implementation_notes.md` §5.3 一行写 `L_demo × (1 + (1 − FOV_iou))` | ⚠ 与 `precompute_npd_demo._d_score` 的 `× (2 − fov_iou)` 不一致；属 **tracker 笔误**，应改 tracker 而非改代码 |
| `doc/tasks/README.md` NPD tier 12.5/15.5 | ⚠ 与实现 13/15.5 漂移（若仍如此） |

---

## G5. Phase C/D 总 Verdict

- **Runtime + preprocess + manifest**：**PASS**，与 locked §4.x / §6.3 / demo gen 一致。  
- **须尽快修**：`test_npd_parse.py` 的 **stub 与 `metrics` import 冲突**（G6），否则 “standalone 单测” 不可信。  
- **建议 Phase E 前 sweep**：`run_preprocess.sh` fail-fast（G2）、parser `<answer>` 用例 + 可选 production parser 锚点（G7）、`tracker_phaseCD_verification` / 旧 checklist / §5.3 公式笔误（G4）、`novel_path_discovery_env.py` docstring（上文 §E）。  

以上构成 **Phase C/D 相关全部已审文件** 的结论；若你还要把 `doc/`、`tracker_*.md` 全文也算进 “相关”，则主要是 **文档对齐** 工作，不改变 Phase C/D 代码 PASS 的结论。
