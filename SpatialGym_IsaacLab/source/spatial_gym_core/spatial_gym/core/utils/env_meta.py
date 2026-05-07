"""Env metadata helpers — small one-liners for env wrappers."""

from __future__ import annotations


def resolve_task_name(env: object) -> str:
    """Best-effort task id: gym ``spec.id`` → nested ``task_name`` → class name.

    Used by VLM wrappers that proxy a ``BaseSpatialEnv`` (or a layered
    ``BaseDynamicsEnv`` that itself wraps one). Replaces three duplicated
    inline copies; behavior matches the most-complete prior version.
    """
    spec = getattr(env, "spec", None)
    if spec is not None and getattr(spec, "id", None):
        return spec.id
    nested = getattr(env, "task_name", None)
    if nested:
        return nested
    return env.__class__.__name__
