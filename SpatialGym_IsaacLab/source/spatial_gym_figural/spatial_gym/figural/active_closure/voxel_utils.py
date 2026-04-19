"""Voxel visibility utilities for the Active Closure task.

Hides voxels by swapping ``protoIndices`` to a null prototype (empty Mesh).
Fabric syncs ``protoIndices`` reliably; ``invisibleIds`` does not.
"""

from __future__ import annotations

import numpy as np
import torch
from pxr import Gf, Usd, UsdGeom, Vt

# Prototype indices — must match the order in export_point_instancer / ensure_null_prototype.
PROTO_VISIBLE = 0
PROTO_NULL = 1


def find_point_instancer(stage: Usd.Stage, root_path: str) -> str:
    """Find the first PointInstancer prim under *root_path*."""
    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim.IsValid():
        return ""
    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdGeom.PointInstancer):
            return str(prim.GetPath())
    return ""


def compensate_instancer_env_offset(
    stage: Usd.Stage, instancer_path: str, env_origin: tuple[float, float, float],
) -> None:
    """Subtract env_origin from PointInstancer positions to fix double-transform.

    PointInstancer computes world positions from its stored ``positions`` attr
    plus the parent Xform. In cloned envs the env Xform is baked into both,
    so we subtract env_origin from stored positions to compensate.
    """
    prim = stage.GetPrimAtPath(instancer_path)
    if not prim.IsValid():
        return
    instancer = UsdGeom.PointInstancer(prim)
    positions = instancer.GetPositionsAttr().Get()
    if not positions:
        return
    ox, oy, oz = env_origin
    adjusted = Vt.Vec3fArray([
        Gf.Vec3f(p[0] - ox, p[1] - oy, p[2] - oz) for p in positions
    ])
    instancer.GetPositionsAttr().Set(adjusted)


def validate_null_prototype(stage: Usd.Stage, instancer_path: str) -> None:
    """Assert the PointInstancer has >= 2 prototypes (visible cube + null)."""
    instancer = UsdGeom.PointInstancer(stage.GetPrimAtPath(instancer_path))
    targets = instancer.GetPrototypesRel().GetTargets()
    if len(targets) < 2:
        raise RuntimeError(
            f"PointInstancer at {instancer_path} has {len(targets)} prototype(s), "
            "expected >= 2. Re-run voxelize_usd.py to generate the null prototype."
        )


def apply_visibility(
    stage: Usd.Stage, instancer_path: str, visible_mask: torch.Tensor,
) -> None:
    """Apply visibility mask via ``protoIndices`` swap."""
    instancer = UsdGeom.PointInstancer(stage.GetPrimAtPath(instancer_path))
    indices = np.where(visible_mask.numpy(), PROTO_VISIBLE, PROTO_NULL).astype(np.int32)
    instancer.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))


def randomize_visibility(
    num_voxels: int, removal_rate: float, generator: torch.Generator,
) -> torch.Tensor:
    """Create a random visibility mask hiding *removal_rate* fraction of voxels."""
    n_hidden = int(num_voxels * removal_rate)
    perm = torch.randperm(num_voxels, generator=generator)
    mask = torch.ones(num_voxels, dtype=torch.bool)
    mask[perm[:n_hidden]] = False
    return mask


def reveal_voxels(
    visible_mask: torch.Tensor,
    num_voxels: int,
    reveal_fraction: float,
    generator: torch.Generator,
) -> None:
    """Reveal a fraction of currently hidden voxels (in-place)."""
    hidden_indices = torch.where(~visible_mask)[0]
    if len(hidden_indices) == 0:
        return
    n_reveal = max(1, int(num_voxels * reveal_fraction))
    n_reveal = min(n_reveal, len(hidden_indices))
    perm = torch.randperm(len(hidden_indices), generator=generator)
    visible_mask[hidden_indices[perm[:n_reveal]]] = True
