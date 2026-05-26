# Package versions — train stack pin

权威版本表。改动 train 栈任一包前先读这页 + 跑 [§验证](#验证) 全表。

## 当前 pin（2026-05-26）

| 包 | 版本 | 来源 | 备注 |
|---|---|---|---|
| python | 3.11 | conda env `spatial_gym` | Isaac Sim 5.1 / verl / flash-attn 都有 cp311 wheel |
| torch | **2.8.0+cu128** | `download.pytorch.org/whl/cu128` | 见 [§为什么是 2.8](#为什么是-280-而不是-2710) |
| torchvision | 0.23.0+cu128 | 同上 | vllm 0.11 pin |
| torchaudio | 2.8.0+cu128 | 同上 | vllm 0.11 pin |
| vllm | **0.11.0** | PyPI | 见 [§为什么是 0.11](#为什么是-vllm-0110-而不是-0140) |
| verl | 0.7.1 (commit `bec9ef74`) | git URL | [pyproject pin](../../SpatialGym_RLTraining/source/spatial_gym_train/pyproject.toml) |
| flash-attn | **2.8.3** (`+cu12torch2.8cxx11abiTRUE`) | GitHub release wheel | 见 [§flash-attn 装法](#flash-attn-装法) |
| flashinfer-python | 0.5.3 | PyPI（vllm 传递依赖） | vllm rollout 用 |
| transformers | 4.57.6 | PyPI（vllm 传递依赖） | |
| isaacsim | 5.1.0.0 | PyPI `pypi.nvidia.com` | torch pin 是 2.7.0，已知容忍 2.8（详见下） |

## 为什么是 2.8.0 而不是 2.7.0

Isaac Sim 5.1 自己 pin `torch==2.7.0`，但运行时只要 ABI 兼容就 OK；之前历史装的是 torch 2.9.1 同样跑得通。改 2.8 是因为：

- vllm 0.11 硬 pin `torch==2.8.0`，0.14 硬 pin `torch==2.9.1`
- flash-attn 2.x 最新一版（v2.8.3，2025-08 发布）只到 `torch2.8` wheel，**没有任何** `torch2.9` 的 cp311 wheel
- 不想从源码编 flash-attn（需要 conda 装 cuda-toolkit + ~30 min ninja build）

链条收缩：torch 2.8 → vllm 0.11 → flash-attn 2.8.3 torch2.8 prebuilt wheel，全部官方 wheel，无源码编译。

## 为什么是 vllm 0.11.0 而不是 0.14.0

verl 0.7.1 的 `extra == "vllm"` 允许范围是 `>=0.8.5, <=0.12.0`（[verl METADATA](https://github.com/volcengine/verl/blob/bec9ef74/setup.py)）。先前装的 0.14.0 实际已超 verl pin 上限，只是 pip 没有报硬错。

vllm 与 torch 的对应：

| vllm | torch pin |
|---|---|
| 0.10.2 / 0.11.0 | torch 2.8.0 |
| 0.11.1 / 0.12.0 | torch 2.9.0 |
| 0.14.0 | torch 2.9.1 |

要用 flash-attn 2 prebuilt wheel（最高 torch 2.8）→ 选 0.10.2 或 0.11.0；取 0.11.0 是 verl 允许范围内的最新版。

## flash-attn 装法

PyPI 上的 `flash-attn` 默认从源码编（需要 nvcc）。用 prebuilt wheel：

```bash
WHEEL='flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
curl -L -o "/tmp/${WHEEL}" \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${WHEEL/+/%2B}"
conda activate spatial_gym
pip install --no-deps "/tmp/${WHEEL}"
```

`--no-deps` 防止 pip 把 torch / setuptools 拉成新版本污染上述 pin。

ABI flag `cxx11abiTRUE` 必须与 torch wheel 一致：`python -c "import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI)"` 应输出 `True`。

## 验证

每次改动 torch / vllm / flash-attn 后跑下面一组，必须全过：

```bash
conda activate spatial_gym

# 1. 版本盘点（核对上表）
python -c "
import torch, flash_attn, vllm, verl, transformers
print('torch       :', torch.__version__)
print('flash_attn  :', flash_attn.__version__)
print('vllm        :', vllm.__version__)
print('verl        :', verl.__version__)
print('transformers:', transformers.__version__)
print('cuda        :', torch.cuda.is_available(), torch.cuda.get_device_name(0))
"

# 2. flash-attn forward + 与 SDPA 数值对齐（fp16 容差）
python -c "
import torch, torch.nn.functional as F
from flash_attn import flash_attn_func
q = torch.randn(2, 16, 8, 64, dtype=torch.float16, device='cuda')
k = torch.randn(2, 16, 8, 64, dtype=torch.float16, device='cuda')
v = torch.randn(2, 16, 8, 64, dtype=torch.float16, device='cuda')
fa  = flash_attn_func(q, k, v)
sdpa = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)
diff = (fa - sdpa).abs().max().item()
assert diff < 1e-2, f'fa vs sdpa diff {diff}'
print('fa2 OK  | shape', tuple(fa.shape), '| max|fa-sdpa| =', diff)
"

# 3. spatial_gym.train 仍能 import（包括 verl_runner / SpatialGymAgentLoopManager）
python -c "
from spatial_gym.train.verl_runner import main, SpatialGymAgentLoopManager
print('verl_runner + manager: OK')
"

# 4. 30 unit tests
cd SpatialGym_RLTraining && pytest tests/ -q

# 5. Hydra compose + K×B 不变式（A4 / P5）
python -c "
from spatial_gym.train.hydra_decorator import hydra_train_config
@hydra_train_config(config_name='grpo_mental_rotation')
def f(cfg):
    assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size == 1
    assert cfg.actor_rollout_ref.rollout.n == cfg.env.num_repeats
    assert cfg.actor_rollout_ref.rollout.val_kwargs.n == cfg.env.num_repeats
    assert cfg.algorithm.adv_estimator == 'grpo'
    assert cfg.actor_rollout_ref.rollout.agent.agent_loop_manager_class.endswith('SpatialGymAgentLoopManager')
    print('hydra + K×B: OK')
f()
"
```

## 变更记录

### 2026-05-26 — torch 2.9.1 / vllm 0.14.0 → torch 2.8.0 / vllm 0.11.0 + flash-attn 2.8.3

**触发**：跑 [README D2.5-run](README.md#d--verl-集成d20d25-code-已完成) 时缺 flash-attn。

**前状态**：torch 2.9.1+cu128, vllm 0.14.0, 无 flash-attn。

**约束链**（见上文 [§为什么](#为什么是-280-而不是-2710)）：
- flash-attn v2.8.3（最新 2.x，2025-08）官方 cp311 wheel 最高到 `torch2.8`，无 `torch2.9`
- 社区 prebuilt（mjun0812）有 torch2.9 但只有 cp313t（free-threaded），无 cp311
- 源码编需要 nvcc + ~30 min ninja，且要装 `conda install -c nvidia cuda-toolkit`
- 选 prebuilt 路线 → torch 2.8 → vllm 0.11（verl 0.7.1 pin `<=0.12.0` 内最新支持 torch 2.8 的版本）

**执行**：
```bash
pip install "torch==2.8.0" "torchvision==0.23.0" "torchaudio==2.8.0" "vllm==0.11.0" \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple

pip install --no-deps '/tmp/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
```

**验证结果**（[§验证](#验证) 全表跑过）：
- 版本盘点：torch 2.8.0+cu128 / flash_attn 2.8.3 / vllm 0.11.0 / verl 0.7.1 / transformers 4.57.6 ✅
- flash-attn forward + SDPA agreement：max diff = 0.0（fp16 fully aligned）✅
- spatial_gym.train + verl_runner import：✅
- pytest tests/：30 passed ✅
- Hydra compose + K×B：✅

**已知非致命警告**：`pip` 报 `isaacsim-core requires torch==2.7.0`（Isaac Sim 5.1 hard pin），同前 torch 2.9.1 时一致——历史已知 Isaac Sim 容忍 cu128 上 torch 2.7→2.9 的小步偏离，2.8 同理。如 Isaac Sim 真出问题再考虑切回 2.7（同时放弃 vllm/verl/flash-attn）。

**回滚**（仅在必须回到 torch 2.9.1 时）：
```bash
pip uninstall -y flash-attn vllm
pip install "torch==2.9.1" "torchvision==0.24.1" "torchaudio==2.9.1" "vllm==0.14.0" \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple
# 此时无 flash-attn 可用；改 configs/_base/grpo_base.yaml: attn_implementation: sdpa（已是默认）
```
