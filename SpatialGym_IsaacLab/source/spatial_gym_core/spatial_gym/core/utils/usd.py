"""USD helpers — workarounds for Isaac Lab spawner gaps."""

from __future__ import annotations

from collections.abc import Callable

from pxr import Usd

import isaaclab.sim as sim_utils
from isaaclab.sim.schemas import define_rigid_body_properties
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.sim.utils import clone, create_prim, get_current_stage
from isaaclab.utils import configclass


def ensure_rigid_body_api(
    prim_path_expr: str,
    rigid_props: RigidBodyPropertiesCfg | None = None,
) -> None:
    """Apply ``RigidBodyAPI`` to matching prims and set properties.

    Workaround: ``spawn_from_usd`` only calls ``modify_`` (skips prims without
    the API). This calls ``define_`` which applies the schema first.
    """
    if rigid_props is None:
        rigid_props = RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)

    for path in sim_utils.find_matching_prim_paths(prim_path_expr):
        define_rigid_body_properties(str(path), rigid_props)


@clone
def _spawn_xform(
    prim_path: str,
    cfg: SpawnerCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Create a bare ``Xform`` prim (no geometry) at ``prim_path``."""
    stage = get_current_stage()
    if not stage.GetPrimAtPath(prim_path).IsValid():
        create_prim(prim_path, prim_type="Xform",
                    translation=translation, orientation=orientation, stage=stage)
    return stage.GetPrimAtPath(prim_path)


@configclass
class XformCfg(SpawnerCfg):
    """Spawn a bare ``Xform`` prim — required by ``@clone`` to resolve nested regex paths."""

    func: Callable = _spawn_xform
