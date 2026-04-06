# Camera Relocalization — 算法与伪代码

## 超参数

```
GRID_STEP    = 0.25m          # 网格格子大小
WALL_MARGIN  = 0.1m           # 墙壁内缩距离
OBS_MARGIN   = 0.15m          # 障碍物膨胀距离
CAMERA_H     = 1.6m           # 相机高度
H_FOV        = 90°            # 水平视场角
V_FOV        = 90°            # 垂直视场角
H_RAYS       = 30             # 水平射线数
V_RAYS       = 30             # 垂直射线数
MAX_RANGE    = 30             # 射线最大步数（格子单位）
SKIP_NEAR    = 1              # 近距离盲区（格子）
MOVE_STEP    = 0.5m           # 每步前进距离 = 2 个格子
MIN_DEPTH    = 2              # 位置最小前方深度
MAX_PATH_LEN = 30             # BFS 路径最大步数（超过则跳过该 pair）
ALPHA        = 0.5            # 衰减系数（路径比例衰减）
```

---

## 阶段 1：可行走网格计算

```
输入：场景数据（房间多边形 polygons[], 障碍物 obstacles[], 门位置 doors[]）
输出：walkable_cells, adjacency, height_map, room_cells

1. 提取房间多边形 polygons[] 和障碍物 obstacles[]（含高度 z_top）
2. 将每个多边形向内收缩 WALL_MARGIN → shrunk_polygons[]

3. 遍历网格:
   for 每个格子 (ix, iy), 世界坐标 (wx, wy) = (ix × GRID_STEP, iy × GRID_STEP):
     if (wx, wy) 在任意 shrunk_polygon 内 AND 在任意原始 polygon 内:
       cell_rooms[(ix, iy)] = 包含该点的原始 polygon 索引列表

4. 记录 room_cells_pre = cell_rooms 的所有 key（收缩后多边形内的全部格子）

5. 构建 height_map 并移除障碍物格子:
   for 每个格子 (ix, iy) in cell_rooms:
     for 每个障碍物 obs:
       if (wx, wy) 在 obs 的膨胀 AABB 内（obs.AABB 四边各扩 OBS_MARGIN）:
         blocked.add((ix, iy))
         height_map[(ix, iy)] = max(height_map[(ix, iy)], obs.z_top)
   从 cell_rooms 中删除所有 blocked 格子

6. 添加门桥接格子:
   for 每个门位置 (dx, dy):
     找到门连接的 2 个房间
     在门周围 3×3 范围内，将非 walkable 但有 walkable 邻居的格子加入 cell_rooms

7. room_cells = room_cells_pre ∪ cell_rooms.keys()  # 包含门桥接格子

8. 计算 4 方向邻接:
   for 每个 walkable 格子 (ix, iy):
     for d in [东, 北, 西, 南]:
       邻居 (nx, ny) = (ix, iy) + direction[d]
       adjacency[(ix, iy)][d] = 1  if 邻居是 walkable 且共享至少一个 room_id

9. BFS 计算连通分量，按大小降序排列
```

---

## 阶段 2：3D 视野 (FOV) 可见性计算

```
输入：位置 (ix, iy), 朝向 yaw, room_cells, height_map
输出：W = dict{ (cx, cy) → weight }

function weighted_visible_cells(ix, iy, yaw):
  center_angle = yaw × 90°
  ray_counts = {}   # 每个格子被多少条射线到达
  ray_dists = {}    # 每个格子到相机的最近距离

  for i = 0 to H_RAYS-1:
    h_angle = center_angle - H_FOV/2 + H_FOV × i / (H_RAYS - 1)
    for j = 0 to V_RAYS-1:
      v_angle = -V_FOV/2 + V_FOV × j / (V_RAYS - 1)

      # 射线方向（单位向量）
      rdx = cos(h_angle) × cos(v_angle)
      rdy = sin(h_angle) × cos(v_angle)
      rdz = sin(v_angle)

      # 逐步前进
      for s = 1 to MAX_RANGE:
        rx = ix + rdx × s                         # 格子单位
        ry = iy + rdy × s                         # 格子单位
        rz = CAMERA_H + rdz × s × GRID_STEP       # 米

        cell = (round(rx), round(ry))

        if rz ≤ 0:                                 # 撞到地面
          标记 cell 可见（如果 s > SKIP_NEAR 且 cell ∈ room_cells）
          break

        if cell ∉ room_cells:                      # 超出房间边界（墙）
          break

        if height_map[cell] > 0 AND rz ≤ height_map[cell]:  # 撞到障碍物
          标记 cell 可见（如果 s > SKIP_NEAR）
          break

        标记 cell 可见（如果 s > SKIP_NEAR）          # 射线穿过

  # 标记可见 = 累加 ray_counts[cell]，记录最近距离 ray_dists[cell]

  # 计算权重
  total_rays = H_RAYS × V_RAYS
  for 每个可见 cell:
    W[cell] = (ray_counts[cell] / total_rays) / max(ray_dists[cell], 1.0)

  return W
```

---

## 阶段 2a：最佳朝向 & 全向 Vis

```
function best_yaw(ix, iy):
  scores = []
  for yaw = 0, 1, 2, 3:
    W = weighted_visible_cells(ix, iy, yaw)
    scores[yaw] = Σ W.values()
  return argmax(scores)                # 选 FOV score 最大的朝向

function omni_vis(ix, iy):
  return Σ scores[yaw] for yaw = 0..3  # 全向可见性（用于筛选 goal 位置）
```

---

## 阶段 3：Difficulty Score 预计算

```
输入：walkable_cells.json
输出：difficulty_scores.json

# ──── Step 1: 枚举有效状态 ────

cells_per_move = MOVE_STEP / GRID_STEP = 2
main_component = BFS 最大连通分量

# 奇偶约束：只保留 (ix % 2, iy % 2) 相同的位置（2-cell 移动只能到达同奇偶位置）
positions = 最大奇偶分组 of main_component

# 前方深度过滤：至少一个朝向有 ≥ MIN_DEPTH 个连续 walkable 格子
open_positions = { pos ∈ positions : max_yaw(open_depth(pos, yaw)) ≥ MIN_DEPTH }

# 所有状态 = 位置 × 4 朝向
all_states = { (ix, iy, yaw) : (ix,iy) ∈ open_positions, yaw ∈ {0,1,2,3} }
N = |all_states|

# ──── Step 2: 预计算可见性 ────

for 每个 state s ∈ all_states:
  W_cache[s] = weighted_visible_cells(s.ix, s.iy, s.yaw)

# 转为 numpy 矩阵加速后续计算
W_matrix = (N × N_cells) float32 矩阵    # N_cells = 所有可见格子的并集
W_sums = W_matrix 每行之和               # 每个 state 的 FOV score

# ──── Step 3: 筛选 goal ────

# 全向 vis 筛选（位置级别）
for 每个位置 pos ∈ open_positions:
  omni_vis[pos] = Σ W_sums[state] for state 的位置 == pos （4 个朝向之和）

valid_goal_positions = { pos : omni_vis[pos] ≥ threshold }
valid_goals = { state ∈ all_states : state.position ∈ valid_goal_positions }

# ──── Step 4: 预计算 N×N relevance 矩阵 ────

# 一次性算完所有 (goal, state) pair 的 relevance
rel_matrix = (N × N) float32 矩阵
for 每个 goal_idx gi = 0 to N-1:
  overlap = min(W_matrix, W_matrix[gi]).sum(axis=1)   # (N,) 向量
  rel_matrix[gi] = overlap / W_sums                    # rel_matrix[gi][si] = state si 对 goal gi 的 relevance

# ──── Step 5: 计算 D score ────

for 每个 goal ∈ valid_goals:

  # 5a. 有界反向 BFS（max_depth=MAX_PATH_LEN，一次覆盖所有可达的 init）
  dist_map, parent_map = reverse_bfs(goal, max_depth=MAX_PATH_LEN)

  # 5b. 查表获取 relevance（O(1)）
  rel_lookup = rel_matrix[goal_idx]

  # 5c. 遍历 BFS 到达的每个 state，得到一个算一个
  for 每个 init ∈ dist_map, init ≠ goal:

    # 重建路径（capped BFS 保证 L ≤ MAX_PATH_LEN，无需额外检查）
    path = [init, parent[init], parent[parent[init]], ..., goal]
    L = len(path) - 1                                  # 路径步数

    # Coverage（需沿路径逐步累积，无法预算）
    cumulative = 零向量
    for i = 0 to len(path)-1:
      cumulative = max(cumulative, W_matrix[path[i]])   # 累积最大值
      cov[i] = Σ min(cumulative, W_goal) / Σ W_goal    # 累积覆盖率

    # Relevance（直接查表）
    rel[i] = rel_lookup[path[i]]

    # 路径比例衰减加权 AUC
    N_steps = len(path)
    for i = 0 to N_steps-1:
      weights[i] = ALPHA ^ (i / max(N_steps - 1, 1))   # 首步=1.0, 末步=ALPHA

    Acov = Σ(cov[i] × weights[i]) / Σ weights[i]
    Arel = Σ(rel[i] × weights[i]) / Σ weights[i]

    # 最终 D score
    D = L × (1 - Acov) × (1 - Arel)

    存储 { goal, init, D, L, num_turns }
```

---

## 阶段 3 补充：反向 BFS

```
function reverse_bfs(goal_ix, goal_iy, goal_yaw, max_depth=MAX_PATH_LEN):
  # 从 goal 出发，找所有 ≤ max_depth 步内能到达 goal 的 state
  # state = (ix, iy, yaw)

  dist_map = { goal: 0 }
  parent_map = {}
  queue = [goal]

  while queue 非空:
    (ix, iy, yaw) = queue.pop()
    if dist_map[(ix, iy, yaw)] ≥ max_depth: continue   # 不再展开
    predecessors = []

    # 反向 move_forward：谁走一步到了 (ix, iy, yaw)?
    # 前驱在 yaw 方向后退 2 格：(ix - 2×dx[yaw], iy - 2×dy[yaw], yaw)
    # 需要中间格子和前驱格子都通过正向邻接检查
    px, py = ix - 2×dx[yaw], iy - 2×dy[yaw]
    mid = (ix - dx[yaw], iy - dy[yaw])
    if adjacency[(px,py)][yaw方向] == 1 AND adjacency[mid][yaw方向] == 1:
      predecessors.append((px, py, yaw))

    # 反向旋转
    predecessors.append((ix, iy, (yaw-1) % 4))    # 反向 turn_left
    predecessors.append((ix, iy, (yaw+1) % 4))    # 反向 turn_right
    predecessors.append((ix, iy, (yaw+2) % 4))    # 反向 turnaround

    for pred in predecessors:
      if pred ∉ dist_map:
        dist_map[pred] = dist_map[(ix,iy,yaw)] + 1
        parent_map[pred] = (ix, iy, yaw)           # 正向路径的下一步
        queue.append(pred)

  return dist_map, parent_map
```

---

## 阶段 4：运行时采样

```
function sample_task(difficulty_level):
  d_min, d_max = difficulty_ranges[difficulty_level]

  # 从预计算的 pairs 中筛选
  matching = { pair : d_min ≤ pair.D ≤ d_max }

  if matching 为空:
    # Fallback：选最接近 (d_min + d_max) / 2 的 100 个 pair
    matching = 最接近的 100 个

  pair = random_choice(matching)

  goal = (pair.goal_ix, pair.goal_iy, pair.goal_yaw)
  init = (pair.init_ix, pair.init_iy, pair.init_yaw)

  # 渲染
  设置相机到 goal 位置 → 渲染 → goal_image
  设置相机到 init 位置 → 渲染 → init_image

  return goal_image, init_image, goal, init
```

---

## 复杂度分析

```
设 N = 有效状态数, C = 可见格子数, L = 平均路径长度, G = 有效 goal 数

阶段 1 — 网格计算:
  多边形内点判定:   O(grid_cells × n_polygons)
  障碍物碰撞:       O(grid_cells × n_obstacles)
  总计:             O(grid_size² × (n_polygons + n_obstacles))

阶段 2 — 射线投射:
  每个 state:       O(H_RAYS × V_RAYS × MAX_RANGE) = O(900 × 30) = O(27000)
  所有 state:       O(N × 27000)
  N ≈ 500 时:       ~5 秒

阶段 3 — D score 预计算:
  每个 goal:
    Capped BFS:     O(N') 其中 N' = MAX_PATH_LEN 步内可达的状态数 ≤ N
    Relevance 预算: O(N × C)         ← numpy 向量化，对所有 state 一次算完
    Coverage 遍历:  O(N' × L × C)    ← 瓶颈（cumulative 需沿路径逐步计算）
  所有 goal:        O(G × (N×C + N'×L×C))
  N ≈ 1000 时:      ~2 分钟

阶段 4 — 运行时:
  采样:             O(|pairs|) 筛选，O(1) 随机选
  渲染:             2 次 IsaacSim render pass
```

## 性能优化

```
原始实现 → 优化后，以 kujiale_0003（1012 states）为例：

1. W_cache dict → numpy 矩阵 (N×C float32)
   - dict 遍历 → numpy 向量化 min/max/sum
   - 加速: ~6x

2. N×N Relevance 矩阵预算
   - 一次性算完所有 (goal, state) pair 的 relevance
   - rel_matrix[gi] = min(W_matrix, W_matrix[gi]).sum(axis=1) / W_sums
   - D score 计算中直接查表 O(1)
   - 加速: ~1.6x

3. Capped BFS (max_depth=30)
   - BFS 不超过 max_depth 就不再展开
   - 减少 BFS 探索量（1012 → ~339 可达状态）
   - 同时减少需要计算的 pair 数量（144万 → 87万）
   - 加速: ~1.8x

总加速: ~17x（42min → 1.8min）

剩余瓶颈: Phase2 的 coverage 逐步累积计算 O(N' × L × C)
  - 每个 pair 必须沿路径顺序做 cumulative max，无法预算或并行化
  - 在 Python+numpy 层面已无进一步优化空间
  - 进一步加速需要 Cython/C 扩展（收益有限，不建议）

注：尝试过但无效的优化：
- np.maximum.accumulate：路径短(T≈15)向量长(C≈1866)，中间矩阵分配开销大于循环节省
- Manhattan 距离预过滤：capped BFS 已经处理了距离限制
- 非 cumulative coverage：可以极快但改变了 D score 的语义
```

## Test Subset 实际运行时间

```
场景                      States  Pairs      Phase1  RelMatrix  Phase2    Total
──────────────────────────────────────────────────────────────────────────────
IA-kujiale_0003            1012   871,260     9.1s     0.9s     89.6s   107.9s
IA-kujiale_0035             484   215,110     4.1s     0.1s     16.6s    23.0s
IS-living_7209              324   104,652     2.8s     0.0s      5.2s     9.2s
IS-living_6421              480   229,902     5.3s     0.1s     16.0s    23.7s
IS-bed_12277                384   147,072     4.4s     0.1s      8.7s    14.7s
IS-bed_10038                196    38,220     1.2s     0.0s      2.2s     3.9s
SM-house_047                140    19,460     1.0s     0.0s      1.0s     2.3s
SM-house_099                164    26,732     1.4s     0.0s      1.3s     3.1s
SM-room_120                 536   286,760     5.1s     0.1s     19.1s    27.1s
──────────────────────────────────────────────────────────────────────────────
TOTAL (9 scenes)                1,939,168                               214.9s = 3.6min

Phase1   = 3D 射线投射 (30×30=900 rays per state)
RelMatrix = N×N relevance 矩阵预算
Phase2   = Capped BFS + D score 计算（coverage 逐步累积）

全量数据集估算（353 scenes, 基于 test subset benchmark 拟合 t ≈ 0.0001×N² + 0.005×N）:
  InteriorAgent (25 scenes, ~400 states/scene):         ~8 min
  InternScenes-bedroom (36 scenes, ~300 states/scene):  ~6 min
  InternScenes-diningroom (45 scenes, ~250 states/scene): ~6 min
  InternScenes-livingroom (39 scenes, ~400 states/scene): ~12 min
  SceneSmith-house (29 scenes, ~150 states/scene):      ~1.5 min
  SceneSmith-room (179 scenes, ~450 states/scene):      ~67 min
  ─────────────────────────────────────────────────────────────
  总计: ~1.7 hr 顺序, ~25 min 4路并行
  (sage3d 不含：只有 occupancy map，无 object 数据)
```

---

## D Score 直觉解释

```
D = L × (1 - Acov) × (1 - Arel)

┌─────────┬────────┬────────┬──────┬────────────────────────────────────┐
│ 路径长度 │  Acov  │  Arel  │  D   │ 含义                               │
├─────────┼────────┼────────┼──────┼────────────────────────────────────┤
│    3    │  0.9   │  0.8   │ 0.06 │ 短路径，一路都能看到 goal → 极简单   │
│   10    │  0.7   │  0.5   │ 1.5  │ 中等路径，一半视野重叠 → 简单        │
│   10    │  0.3   │  0.2   │ 5.6  │ 中等路径，较少重叠 → 中等难度        │
│   20    │  0.1   │  0.1   │ 16.2 │ 长路径，几乎盲走 → 困难              │
│   20    │  0.0   │  0.0   │ 20.0 │ 长路径，完全无重叠 → 最难            │
└─────────┴────────┴────────┴──────┴────────────────────────────────────┘

难度等级:
  D1（简单）:  D ∈ [0, 5)
  D2（中等）:  D ∈ [5, 10)
  D3（困难）:  D ∈ [10, 50)
```
