# Assets — 资源 hygiene

资源下载、生成、上传与 camera-relocalization 预处理的 checklist。

> 默认 cwd = `SpatialGym_IsaacLab/`。下面凡是写 "outside Isaac Sim env" 的步骤，**不要**用 `spatial_gym` env（`usd-core` / `pxr` 与 `isaaclab` 的 USD 版本冲突），用一个独立的 Python env。

---

## 1. Download — 验证 pre-built figural pack

从 `spatial_gym` env 跑（或经 `bash setup_isaac.sh assets` 间接调用）：

```bash
bash SpatialGym_IsaacLab/assets/download.sh
```

HuggingFace 预编 pack 已 ship `manifest.json`，本地不需要再生成。**看哪里**：`assets/data/figural/` 下的目录结构 + 脚本 stdout。

**期望**：
- [ ] `assets/data/figural/manifest.json` 存在且非空
- [ ] 每个 archive 子目录都存在（`random_shapes_usd/`、`select_objects/`、……）
- [ ] 每个子目录的 USD 数量 = 脚本打印的 count（没有 `0` 行）
- [ ] 逐子目录抽 1 个：`python tests/inspect_usd.py assets/data/figural/<subdir>/` 报告 plausible bbox + Z 上轴（batch 模式直接给 pass/fail 总览）
- [ ] 用 `usdview` 或 Isaac Sim 打开任一 USD —— 能看到几何

---

## 2. Asset generation — sanity 命令

**outside Isaac Sim env**（usd-core 冲突）。

| 类型 | 输出 | Smoke 命令 |
|---|---|---|
| `clevr` | `assets/data/clevr_objects/` | `python assets/utils/generate_asset.py clevr -o assets/data/clevr_objects -n 10 -d 1 2 3 --manifest` |
| `random_blocks` | `assets/data/random_shapes/` | `python assets/utils/generate_asset.py random_blocks -o assets/data/random_shapes -n 10 -d 1 --manifest` |
| `spatial_relation` | `assets/data/spatial_relation/` | `python assets/utils/generate_asset.py spatial_relation -o assets/data/spatial_relation -n 10` |
| `voxelize` (单文件) | `voxel.usd` | `python assets/utils/generate_asset.py voxelize --input assets/data/figural/random_shapes/<name>.usd --output voxel.usd --resolution 32` |
| `voxelize` (批量) | `voxels/` | `python assets/utils/generate_asset.py voxelize --input assets/data/figural/objaverse++/ --output assets/data/figural/objaverse++_voxels/ --workers 4` |

`voxelize` 的输入来自 §1 下载的 HF pack（`random_shapes/`、`objaverse++/`）；单文件用任一 `*.usd`，批量喂整个子目录。

**期望（对每个 generator）**：
- [ ] 输出 USD 能在 `usdview` 中打开，无报错
- [ ] 含 `manifest.json` 的，其中 `objects` 与 task-specific 字段齐全
- [ ] `--seed` 重跑可复现（USD 字节级一致）
- [ ] `-d` 列多 difficulty 时，`clevr` / `random_blocks` 的每 difficulty 文件数 = `floor(n / |d|)`（余数加给第一个；见 `assets/utils/generators/common.py::even_difficulties`）
- [ ] Voxel USD：`python tests/inspect_usd.py <usd-or-dir> --check-voxel` 全部 `[OK]`（支持单文件 / 整目录并行）

---

## 3. HuggingFace 上传 checklist

推 / 更新 `spatialgym/assets` 之前：

- [ ] Archive 含一份合法 `manifest.json`，与 USD 同目录
- [ ] `inspect_usd.py` 跑整个子目录全 PASS（Z-up、SI metres、`/Root` Xform、bbox 中心在原点、size 在范围内、不带 light / camera / rigid body）
- [ ] 所有 archive 都已自带 manifest 后：删 `assets/download.sh` 里的 `generate_manifest`（lines 18 / 35–40），并删除 `assets/utils/generate_manifest.py`

### `random_blocks` difficulty 设计（mental rotation）

block 数本身是弱信号 —— spatial-cognition 文献里 **紧凑度（compactness）** 与 **对称性** 才是主导：chain 状给 landmark "arms" 锚定朝向；compact / mirror-symmetric 把旋转线索抹掉。当前 frontier expansion 是 unbiased ⇒ d=3 (8 块) 经常比 d=1 (4 块 compact) 还简单。

- [ ] 按 distance-to-centroid 偏置 frontier 选择；逐 difficulty 拉升 compactness
- [ ] 拒绝旋转对称（24-rotation orbit 退化）样本，让每个样本有唯一 ground truth

---

## 4. Camera Relocalization — preprocess + manifest

**outside Isaac Sim env**（用 `usd-core` / `pxr`）。

```bash
cd SpatialGym_IsaacLab/assets/utils/generators/environmental/camera_relocalization/
./run_preprocess.sh /path/to/test_subset --scene-workers 4
./run_preprocess.sh /path/to/test_subset --dataset-type internscenes-gen --force
```

**看哪里**：
- 每 scene 的 `walkable_cells.json` / `visibility.json` / `fov_cells.json` / `pair_candidates.json` / `camera_relocalization/pairs.json` / `walkable_grid.png`
- 数据目录顶层的 `manifest.json` 与 `manifest_{interioragent,internscenes-gen,scenesmith}.json`

**期望**：
- [ ] 上述 per-scene 输出全部存在
- [ ] 每个 manifest entry 含 `id` / `usd` / `dataset_type` / `walkable_cells` / `pairs` / `difficulty_counts={d1, d2, d3}`；`visibility` 可选；**所有路径相对 manifest 目录**
- [ ] `<scene>/camera_relocalization/pairs.json::pairs[*].tier ∈ {1, 2, 3}`，被 `constants.DIFFICULTY_CONSTRAINTS` 的 `(d_range, len_range)` 联合 filter 通过；不匹配任何 tier 的 pair 被 drop
- [ ] `walkable_cells.json::components` 有 ≥ 1 个连通分量；`room_cells ⊆ cells`；`step == --grid-step`
- [ ] `visibility.json::states` 与 `W_sums` 长度都 = `n_states`；`overlap` key 形如 `"i,j"` 且 `i < j`
- [ ] 混合数据集的顶层 `manifest.json` 仅供 informational —— runtime 必须用 per-dataset manifest（env 在混合 `dataset_type` 下抛错）
- [ ] `--min-d1 / --min-d2 / --min-d3` 能 drop 该 tier pair 不够的 scene；`--force` 在输出已存在时仍重跑
