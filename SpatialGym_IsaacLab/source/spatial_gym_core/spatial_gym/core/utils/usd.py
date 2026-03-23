"""USD helpers — workarounds for Isaac Lab spawner gaps."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sim.schemas import define_rigid_body_properties
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg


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
