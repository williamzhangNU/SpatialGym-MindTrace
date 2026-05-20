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
│   ├── pyproject.toml        # this extension's build/install metadata
│   └── spatial_gym/train/
│       ├── gym_adapter.py        # BaseVLMEnv → batched vec-env (no verl dep)
│       ├── rollout_collector.py  # multi-turn rollout loop (no verl dep)
│       ├── reward.py             # trajectory-level reward shaping (pure functions)
│       ├── verl_runner.py        # the ONLY file allowed to import verl
│       └── utils/                # conversation_builder re-export, seed helpers
├── configs/
│   ├── _base/grpo_base.yaml
│   └── grpo_mental_rotation.yaml
├── scripts/
│   ├── train_grpo.py         # entry script (AppLauncher → verl_runner.main)
│   └── eval_checkpoint.py    # thin wrapper over existing evaluate.py
└── tests/                    # pytest, Isaac-Lab-free unit tests
```

## Install

All deps are declared in [`source/spatial_gym_train/pyproject.toml`](source/spatial_gym_train/pyproject.toml) — install via extras:

```bash
# Lightweight glue only (numpy + torch + this package)
pip install -e SpatialGym_RLTraining/source/spatial_gym_train

# + Hydra config + vllm rollout engine
pip install -e "SpatialGym_RLTraining/source/spatial_gym_train[train]"

# + Pinned verl (see docs/training/03-references.md "Honest Disclaimer").
# Combine flags as needed: [train,verl,dev]
pip install -e "SpatialGym_RLTraining/source/spatial_gym_train[verl]"

# Smoke-check the package imports without Isaac Lab
python -c "import spatial_gym.train; print(spatial_gym.train.SpatialGymVecEnv)"
```

## Run

```bash
python SpatialGym_RLTraining/scripts/train_grpo.py \
    --config SpatialGym_RLTraining/configs/grpo_mental_rotation.yaml \
    trainer.max_steps=5
```

## Test

```bash
# Unit tests (no Isaac Lab launch required)
pytest SpatialGym_RLTraining/tests/ -v
```

## verl version pin

The project pins verl at `bec9ef74768dd201881cd4e54cd0385e87caae27` (tag `v0.7.1`,
released 2026-03-16). To bump, update both this README and the pin in
`docs/training/03-references.md`.
