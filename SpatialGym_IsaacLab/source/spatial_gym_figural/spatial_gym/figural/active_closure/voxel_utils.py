"""Voxel visibility utilities for the Active Closure task."""

from __future__ import annotations

import torch
from pxr import Usd, UsdGeom


def find_point_instancer(stage, root_path: str) -> str:
    """Find the first PointInstancer prim under root_path."""
    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim.IsValid():
        return ""
    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdGeom.PointInstancer):
            return str(prim.GetPath())
    return ""


def write_invisible_ids(stage, instancer_path: str, visible_mask: torch.Tensor) -> None:
    """Write invisibleIds to a PointInstancer prim."""
    prim = stage.GetPrimAtPath(instancer_path)
    if not prim.IsValid():
        return
    instancer = UsdGeom.PointInstancer(prim)
    invisible = torch.where(~visible_mask)[0].tolist()
    instancer.GetInvisibleIdsAttr().Set(invisible)


def randomize_visibility(
    num_voxels: int, removal_rate: float, generator: torch.Generator,
) -> torch.Tensor:
    """Create a random visibility mask hiding removal_rate fraction of voxels."""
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
