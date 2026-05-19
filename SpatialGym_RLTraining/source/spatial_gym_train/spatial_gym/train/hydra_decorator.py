"""Hydra ↔ Isaac Lab bridge for training entry points.

- :func:`hydra_train_config` — decorator: ``configs/{name}.yaml`` →
  ``DictConfig`` → wrapped func. Algorithm-agnostic (GRPO / PPO / DPO / ...).
- :func:`resolve_env_cfg` — runner-side helper: materialize a task's
  ``@configclass`` ``EnvCfg`` from the gym registry with yaml ``env:`` + CLI
  ``env.*=`` overrides applied.

Adding a new algorithm = new yaml + new runner; this file is untouched. Every
CLI ``key=value`` flag is forwarded as a Hydra-native dotlist override.

Zero Isaac Lab imports: ``_instantiate_entry_point`` is a 10-line stand-in for
``isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry`` covering the only
form SpatialGym uses (``"module:Class"`` strings).
"""

from __future__ import annotations

import functools
import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf


def _find_configs_dir() -> Path:
    """Locate ``configs/`` by walking up from this file.

    Anchored by the extension-layout convention: the repo root is the only
    ancestor that contains BOTH ``configs/`` and ``source/``. Robust to file
    moves within the package — unlike counting ``parents[N]``.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs").is_dir() and (parent / "source").is_dir():
            return parent / "configs"
    raise RuntimeError(
        f"configs/ not found above {here} — expected an ancestor directory "
        "containing both 'configs/' and 'source/' (SpatialGym_RLTraining layout)."
    )


CONFIG_DIR = _find_configs_dir()


def hydra_train_config(config_name: str) -> Callable:
    """Decorator: compose ``configs/{config_name}.yaml`` → ``DictConfig`` → wrapped func.

    Args:
        config_name: Hydra config name under :data:`CONFIG_DIR` (no ``.yaml``).
            ``defaults:`` chains and preset inheritance work as usual.

    Returns:
        Decorator that calls ``func(cfg, *args, **kwargs)`` where ``cfg`` is a
        :class:`omegaconf.DictConfig` with all CLI ``key=value`` overrides
        applied.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            overrides = [a for a in sys.argv[1:] if "=" in a]
            with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
                cfg = compose(config_name=config_name, overrides=overrides)
            return func(cfg, *args, **kwargs)

        return wrapper

    return decorator


def _instantiate_entry_point(task_id: str, key: str) -> Any:
    """Resolve & pop a gym-registered ``"module:Class"`` entry point, then instantiate.

    Self-contained stand-in for ``isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry``
    Pops the key from ``spec.kwargs`` so ``gym.make(task_id)`` doesn't pass it to the Env constructor.

    Args:
        task_id: Gym id (e.g. ``"SpatialGym-MentalRotation-v0"``); must already
            be registered (i.e. the task's package imported).
        key: Name of the kwarg holding the entry point (e.g.
            ``"env_cfg_entry_point"``).

    Returns:
        Instance produced by calling the resolved class with no args.

    Raises:
        ValueError: If the kwarg is missing or not in ``"module:ClassName"`` form.
    """
    entry = gym.spec(task_id).kwargs.pop(key, None)
    if not isinstance(entry, str) or ":" not in entry:
        raise ValueError(
            f"task {task_id!r}: {key!r} must be a 'module:ClassName' string, got {entry!r}"
        )
    module_name, attr_name = entry.rsplit(":", 1)
    return getattr(importlib.import_module(module_name), attr_name)()


def resolve_env_cfg(task_id: str, cfg_env: DictConfig) -> Any:
    """Materialize the task's ``EnvCfg`` dataclass from gym registry + overrides.

    Args:
        task_id: Gym id (e.g. ``"SpatialGym-MentalRotation-v0"``).
        cfg_env: The ``env:`` sub-tree of the composed train cfg. Already
            includes CLI ``env.*=`` overrides (Hydra merges them natively).

    Returns:
        The task's ``@configclass`` ``EnvCfg`` instance, ready for
        ``gym.make(task_id, cfg=env_cfg)``.
    """
    env_cfg = _instantiate_entry_point(task_id, "env_cfg_entry_point")
    overrides = OmegaConf.to_container(cfg_env, resolve=True) or {}
    if overrides:
        env_cfg.from_dict(overrides)
    return env_cfg


__all__ = ["CONFIG_DIR", "hydra_train_config", "resolve_env_cfg"]
