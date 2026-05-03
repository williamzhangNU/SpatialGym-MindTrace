# Asset 验证计划（对应 TODO.md 第 1 节）

按这份文件从上到下走，**每跑一条命令，就核对紧跟在它下面的检查点**。

> §1.1（HF 包下载验证）和 §1.3（HF 上传前 checklist）**这次先跳过**——前者依赖 HF 网络拉取，后者只在「准备 push 新归档」时才需要。等真要做的时候再回来看 TODO.md。

---

## 0. 大前提（开跑前先看一眼）

### 环境

- 命令默认在 `SpatialGym_IsaacLab/` 目录下跑。
- 一律用 **`spatial_gym` conda 环境**：`conda activate spatial_gym`。
- **不要**在 Isaac Sim 自带的环境里跑生成 / 检查脚本——`usd-core` 和 Isaac Sim 的 USD 库会冲突。

### 临时输出目录

所有 smoke 测试的输出**统一放在项目内**的临时目录，**不要**用 `/tmp/`（系统重启会丢、也不便于和团队对照）：

```bash
TMP_DIR=SpatialGym_IsaacLab/tmp/asset_verification
mkdir -p "$TMP_DIR"
```

后面所有命令都默认用这个 `$TMP_DIR`。**记得在 shell session 开头 export 一次**，或者每次都重新 `TMP_DIR=...`。

> `.gitignore` 当前没有显式排除 `tmp/`，做完验证后可以直接 `rm -rf "$TMP_DIR"`，或者把 `**/tmp/` 加进 `.gitignore`（建议后者）。

### 出错时排查顺序

1. `inspect_usd.py` 报错 → 先看 bbox / up_axis 哪一项 fail；
2. manifest 字段缺失 → 回到对应生成器 `assets/utils/generators/<task>.py`，看输出 dict 是不是少写了 key；
3. camera_reloc 预处理失败 → 先看 `walkable_grid.png` 的连通分量（全黑 / 全白多半是 grid step 或场景几何有问题）。

---

## §1.2 生成器烟雾测试

目标：4 个生成器（clevr / random_blocks / spatial_relation / voxelize）能跑、输出对、可复现。

### 本节注意事项（先看）

- `voxelize` 的输入必须是已经通过 `inspect_usd.py` 的 USD；输入坏了输出一定也坏。
- `inspect_usd.py` 抱怨 bbox 没居中 → 多半是生成器没把物体原点对齐到底面中心，详见 `.claude/asset_generation_spec.md`（v2 约定：local origin 在底面中心、z=0 放置）。
- 多 difficulty 分桶规则（公式见 `assets/utils/generators/common.py::even_difficulties`）：文件数 = `floor(n / |d|)`，余数全给第一个 difficulty。例：`-d 1 2 3 -n 10` → `4 / 3 / 3`。

### 准备工作

```bash
conda activate spatial_gym
cd SpatialGym_IsaacLab
TMP_DIR=tmp/asset_verification
mkdir -p "$TMP_DIR"
```

### 1) clevr — 多 difficulty 分桶

```bash
python assets/utils/generate_asset.py clevr \
    -o "$TMP_DIR/clevr_smoke" -n 10 -d 1 2 3 --manifest --seed 0
```

跑完检查：

- [x] `$TMP_DIR/clevr_smoke/` 下有 USD 文件，并且按 difficulty 分桶后总数 = 10
- [x] **分桶规则**：`-d 1 2 3 -n 10` → `4 / 3 / 3`
- [x] 目录下有 `manifest.json`，`objects` 字段非空

### 2) random_blocks

```bash
python assets/utils/generate_asset.py random_blocks \
    -o "$TMP_DIR/rb_smoke" -n 10 -d 1 --manifest --seed 0
```

跑完检查：

- [x] `$TMP_DIR/rb_smoke/` 有 10 个 USD（单 difficulty 不分桶）
- [x] 有 `manifest.json` 且 `objects` 非空

### 3) spatial_relation

```bash
python assets/utils/generate_asset.py spatial_relation \
    -o "$TMP_DIR/sr_smoke" -n 10 --seed 0
```

跑完检查：

- [x] `$TMP_DIR/sr_smoke/` 有 10 个 USD
- [x] 有 `manifest.json`，每条 entry 含 `target_objects` / `background_objects`，target 那条还含 `goal_cell`

### 4) voxelize（单文件）

```bash
ONE_USD=$(ls assets/data/figural/random_shapes/*.usd | head -1)
python assets/utils/generate_asset.py voxelize \
    --input "$ONE_USD" --output "$TMP_DIR/voxel.usd" --resolution 32
python tests/inspect_usd.py "$TMP_DIR/voxel.usd" --check-voxel
```

跑完检查：

- [x] `$TMP_DIR/voxel.usd` 存在
- [x] `inspect_usd.py --check-voxel` 输出全是 `[OK]`：`/Root/VoxelInstancer` 是 PointInstancer，点云中心在原点附近、坐标都在 `[-0.5, 0.5]` 内；`/Root` 上的 customData 含 `num_voxels` 和 `cube_size`

### 5) voxelize（批量）

```bash
python assets/utils/generate_asset.py voxelize \
    --input assets/data/figural/objaverse++/ \
    --output "$TMP_DIR/objaverse_voxels/" --workers 4
python tests/inspect_usd.py "$TMP_DIR/objaverse_voxels/" --check-voxel --workers 4
```

跑完检查：

- [x] `$TMP_DIR/objaverse_voxels/` 中 USD 数量与输入目录中 `*.usd` 数量一致
- [x] `inspect_usd.py --check-voxel` 全部 `[OK]`，没有 fail

### 6) 复现性（同 seed 跑两次必须完全一样）

```bash
python assets/utils/generate_asset.py clevr -o "$TMP_DIR/clevr_a" -n 4 -d 1 --seed 42
python assets/utils/generate_asset.py clevr -o "$TMP_DIR/clevr_b" -n 4 -d 1 --seed 42
diff -r "$TMP_DIR/clevr_a" "$TMP_DIR/clevr_b" && echo "REPRO OK"
```

跑完检查：

- [x] 终端最后打印 `REPRO OK`（说明 `diff -r` 没有任何输出，两次结果完全相同）

### 7) 几何 sanity（前面 1–3 步生成的目录都过一遍）

```bash
python tests/inspect_usd.py "$TMP_DIR/clevr_smoke/" --workers 4
python tests/inspect_usd.py "$TMP_DIR/rb_smoke/"    --workers 4
python tests/inspect_usd.py "$TMP_DIR/sr_smoke/"    --workers 4
```

跑完检查：

- [ ] 三个目录全部 `[OK]`，没有任何 fail
  - 检查项含义：Z 轴朝上、单位是米、bbox 居中在原点附近、没有内嵌灯光 / 相机 / 物理 RigidBody API

---

## §1.4 Camera Relocalization 预处理 + manifest

目标：对导航场景跑预处理，生成 per-scene 中间结果（walkable / difficulty / visibility）和顶层 manifest。

### 本节注意事项（先看）

- 这一节的相对路径是基于 `SpatialGym_IsaacLab/assets/utils/generators/environmental/camera_relocalization/` 的。先 `cd` 过去再跑。
- 内存吃紧时，先 `--scene-workers 2` 跑一个 scene 验证管线，再开大并行。
- 缺 `visibility.json` 的 scene，runtime 的 `fov_iou` 会 fallback 成 0；正式 evaluation 之前要确认它存在。
- **混合数据集**的顶层 `manifest.json` 仅供参考，**runtime 必须用单数据集 manifest**（env 检测到 `dataset_type` 不一致会 raise）。
- `run_preprocess.sh` 内部会 `conda activate spatial_gym`——别在 Isaac Sim shell 里跑。
- 生成的 `manifest*.json` 是 data artifact，**不要 commit** 到 repo；只 commit 脚本和 schema。
- 这一节直接复用 `assets/data/environmental/camera_relocalization/test_subset/` 下已有数据，**不写到** `tmp/`。

### 0) 切目录 + 准备数据

```bash
conda activate spatial_gym
cd SpatialGym_IsaacLab/assets/utils/generators/environmental/camera_relocalization/
DATA=../../../../data/environmental/camera_relocalization/test_subset
ls "$DATA" | head    # 如果还没下载就先 bash ../../../../download.sh camera_relocalization
```

检查：

- [ ] `$DATA` 下能看到若干 scene 子目录（说明 test_subset 已经下载过了）

### 1) 跑预处理 + 生成 manifest（脚本一次做两件事）

```bash
./run_preprocess.sh "$DATA" --scene-workers 4
```

跑完检查（**先挑一个 scene 子目录看，假设叫 `<SCENE>`**）：

- [ ] `$DATA/<SCENE>/walkable_cells.json` 存在
- [ ] `$DATA/<SCENE>/difficulty_scores.json` 存在
- [ ] `$DATA/<SCENE>/visibility.json` 存在
- [ ] `$DATA/<SCENE>/walkable_grid.png` 存在（打开看一眼，应该是有连通区域的灰度图，不是全黑也不是全白）
- [ ] 顶层有 `manifest.json` 和 `manifest_interioragent.json` / `manifest_internscenes-gen.json` / `manifest_scenesmith.json` 四份

### 2) 加 `--force` 重跑一遍（验证强制覆盖逻辑）

```bash
./run_preprocess.sh "$DATA" --dataset-type internscenes-gen --force
```

跑完检查：

- [ ] 即使输出已经存在，也会被重新生成（`--force` 起作用）
- [ ] `manifest_internscenes-gen.json` 的 mtime 被更新

### 3) Python 检查每个 manifest 的字段是否齐全

```bash
python - <<'PY'
import json, glob, os
DATA = "../../../../data/environmental/camera_relocalization/test_subset"
need = {"id", "usd", "dataset_type", "walkable_cells",
        "difficulty_scores", "difficulty_counts"}
for p in sorted(glob.glob(os.path.join(DATA, "manifest_*.json"))):
    m = json.load(open(p))
    entries = m["entries"] if "entries" in m else m
    e = entries[0]
    missing = need - set(e)
    print(p, "OK" if not missing else f"MISSING {missing}")
PY
```

跑完检查：

- [ ] 每个 `manifest_*.json` 都打印 `OK`，没有 `MISSING ...`

### 4) 抽查一个 scene 的 `difficulty_scores.json`

```bash
python - <<'PY'
import json, glob, os
DATA = "../../../../data/environmental/camera_relocalization/test_subset"
scene = sorted([d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d)])[0]
ds = json.load(open(os.path.join(scene, "difficulty_scores.json")))
tiers = sorted({p["tier"] for p in ds["pairs"]})
print("scene:", scene)
print("tiers seen:", tiers)
print("num pairs:", len(ds["pairs"]))
PY
```

跑完检查：

- [ ] `tiers seen` 是 `{1, 2, 3}` 的子集（不会出现 0 或 4）
- [ ] `num pairs` > 0（说明这个 scene 至少有满足 `DIFFICULTY_CONSTRAINTS` 的 pair）

### 5) 抽查 `walkable_cells.json` 和 `visibility.json` 结构

```bash
python - <<'PY'
import json, glob, os
DATA = "../../../../data/environmental/camera_relocalization/test_subset"
scene = sorted([d for d in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(d)])[0]

wc = json.load(open(os.path.join(scene, "walkable_cells.json")))
print("components:", len(wc["components"]))
print("room_cells subset of cells:", set(map(tuple, wc["room_cells"])).issubset(set(map(tuple, wc["cells"]))))
print("step:", wc["step"])

vis = json.load(open(os.path.join(scene, "visibility.json")))
n = len(vis["states"])
print("n_states:", n, "W_sums len:", len(vis["W_sums"]))
ok = all(int(k.split(",")[0]) < int(k.split(",")[1]) for k in vis["overlap"])
print("overlap keys all i<j:", ok)
PY
```

跑完检查：

- [ ] `components` ≥ 1
- [ ] `room_cells subset of cells: True`
- [ ] `step` 等于 `--grid-step` 传进去的值（默认值的话和 `batch_precompute.py` 默认一致）
- [ ] `n_states == W_sums len`
- [ ] `overlap keys all i<j: True`

### 6) 跑一次 `--min-d*` 过滤

```bash
python generate_camera_reloc_manifest.py \
    --data-dir "$DATA" --dataset-type interioragent \
    --min-d1 5 --min-d2 5 --min-d3 5 \
    -o "$DATA/manifest_interioragent_filtered.json"

python -c "
import json
a = json.load(open('$DATA/manifest_interioragent.json'))
b = json.load(open('$DATA/manifest_interioragent_filtered.json'))
fa = a['entries'] if 'entries' in a else a
fb = b['entries'] if 'entries' in b else b
print(f'before={len(fa)} after={len(fb)}')
"
```

跑完检查：

- [ ] 生成了 `manifest_interioragent_filtered.json`
- [ ] 终端打印的 `after ≤ before`（过滤起作用了）

---

## 收尾

走完所有 checkbox 后：

- 同步把 `TODO.md` 中 §1.2 / §1.4 对应的行勾掉。
- 清理临时目录：`rm -rf SpatialGym_IsaacLab/tmp/asset_verification`（或保留一段时间方便复查，但记得别 commit）。
