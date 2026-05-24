# SpatialGym RL Training

Sibling extension to `SpatialGym_IsaacLab/`. Adds GRPO + verl-based training on top of
the existing `BaseVLMEnv` interface.

See [`docs/training/`](../docs/training) for full design notes.

## Layout

Mirrors the per-extension layout under `SpatialGym_IsaacLab/source/` — each
extension owns its `pyproject.toml` next to its `spatial_gym/<subpkg>/` source.

```
SpatialGym_RLTraining/
├── source/spatial_gym_train/
│   ├── pyproject.toml
│   └── spatial_gym/train/
│       ├── gym_adapter.py         # BaseVLMEnv → batched vec-env (verl-free)
│       ├── rollout_collector.py   # multi-turn rollout loop (verl-free)
│       ├── reward.py              # trajectory-level reward shaping (verl-free)
│       ├── hydra_decorator.py     # @hydra_train_config + resolve_env_cfg
│       ├── verl_runner.py         # verl entry — main()
│       └── verl/                  # verl integration subpackage (manager + tokenization)
├── configs/
│   ├── _base/grpo_base.yaml
│   └── grpo_mental_rotation.yaml
├── scripts/verl/
│   ├── train_grpo.py
│   └── build_stub_dataset.py
└── tests/                         # pytest, Isaac-Lab-free unit tests
```

## Install

All deps are declared in [`source/spatial_gym_train/pyproject.toml`](source/spatial_gym_train/pyproject.toml) — install via extras:

```bash
# Lightweight glue only
pip install -e SpatialGym_RLTraining/source/spatial_gym_train

# + Hydra config + vllm rollout engine
pip install -e "SpatialGym_RLTraining/source/spatial_gym_train[train]"

# + Pinned verl (v0.7.1, commit bec9ef74)
pip install -e "SpatialGym_RLTraining/source/spatial_gym_train[verl]"

# Smoke-check the package imports without Isaac Lab
python -c "import spatial_gym.train; print(spatial_gym.train.SpatialGymVecEnv)"
```

## Run

```bash
# Generate K-row stub parquet (first time only):
python SpatialGym_RLTraining/scripts/verl/build_stub_dataset.py --K 4 --out SpatialGym_RLTraining/data/stub_K4.parquet

# Train (per-task config; task_id is in the YAML):
python SpatialGym_RLTraining/scripts/verl/train_grpo.py \
    --train_config grpo_mental_rotation \
    --headless \
    trainer.total_training_steps=5
```

## Test

```bash
pytest SpatialGym_RLTraining/tests/ -v
```
