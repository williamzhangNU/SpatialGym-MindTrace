import os
import random
import numpy as np

from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import SingleXFormPrim

import omni.usd
from pxr import Usd, UsdGeom


# ---------------- 本地随机加载目录 ----------------
_DOWNLOADED_DIR = '/home/user/isaacsim/SpatialGym/objaverse++/downloaded_glbs'


def _pick_random_local_asset(seed=None):
    """从 objaverse++/downloaded_glbs 随机选一个资产文件路径。

    优先选择 USD（.usd/.usda/.usdc）；若没有 USD，则选择 GLB（.glb）。
    注意：若你的 Isaac Sim 不支持直接引用 glb，请先把 glb 转成 usd 再放入该目录。

    Args:
        seed: 可选。若传入 int，则用该种子初始化随机数，选取结果可复现。
    """
    if not os.path.isdir(_DOWNLOADED_DIR):
        raise FileNotFoundError(f"未找到目录: {_DOWNLOADED_DIR}")

    candidates = []
    for fn in os.listdir(_DOWNLOADED_DIR):
        if fn.lower().endswith((".usd", ".usda", ".usdc", ".glb")):
            candidates.append(os.path.join(_DOWNLOADED_DIR, fn))

    if not candidates:
        raise FileNotFoundError(f"{_DOWNLOADED_DIR} 下未找到可加载的资产文件。")

    rng = random.Random(seed) if seed is not None else random
    usd_files = [p for p in candidates if p.lower().endswith((".usd", ".usda", ".usdc"))]
    if usd_files:
        return rng.choice(usd_files)
    
    return rng.choice([p for p in candidates if p.lower().endswith(".glb")])


def _compute_uniform_scale_for_bbox(prim_path: str) -> float:
    """计算等比例缩放系数，使包围盒落在 [-1,1]^3 内。"""
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise RuntimeError(f"未找到 prim: {prim_path}")

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        ["default"],
    )
    bbox = bbox_cache.ComputeWorldBound(prim)
    box = bbox.GetBox()
    min_pt = box.GetMin()
    max_pt = box.GetMax()

    size = max_pt - min_pt
    max_extent = max(abs(size[0]), abs(size[1]), abs(size[2]))

    if max_extent <= 0:
        # 退化情况，给一个默认尺度
        return 1.0

    # 目标是最大边长 <= 2（[-1,1] 区间长度）
    scale = 2.0 / float(max_extent)
    return float(scale)


def create_one_objaverse_object(
    world,
    usd_path=None,
    prim_path="/World/ObjaverseObject_0",
    name="objaverse_object_0",
    base_height=1.0,
    scale=None,
    seed=None,
):
    """
    在场景中加载一个 Objaverse++ 物体，并返回可被旋转的 prim 列表。

    行为说明：
    - 如果传入了有效的 usd_path，则直接加载该 USD（向后兼容）。
    - 如果 usd_path 为 None 或无效，则从 `objaverse++/downloaded_glbs` 目录随机选择一个本地资产
      （优先 USD，其次 GLB）并加载到场景中，然后自动等比例缩放到包围盒落在 [-1,1]^3。

    Args:
        world: World 对象
        usd_path: 可选，本地 USD 文件路径（.usd / .usda / .usdc）。
                  若为 None，则从 objaverse++/downloaded_glbs 随机选择本地资产加载。
        prim_path: 该物体在 stage 上的 prim 路径，默认 "/World/ObjaverseObject_0"
        name: 物体在 scene 中的短名称，需在场景中唯一
        base_height: 物体底面高度（z），默认 1.0
        scale: 可选，(sx, sy, sz) 额外本地缩放；None 表示不再额外缩放
        seed: 可选，int。随机选取物体时使用该种子，相同 seed 得到相同物体，便于复现。

    Returns:
        list[SingleXFormPrim]: 可直接传给 rotation_utils.rotate_objects()。
    """

    # --------- 情况 1：显式提供 usd_path，保持向后兼容 ---------
    if usd_path is not None and os.path.isfile(usd_path):
        add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)

        position = np.array([0.0, 0.0, base_height], dtype=np.float64)
        reset_xform = scale is not None
        kwargs = dict(
            prim_path=prim_path,
            name=name,
            position=position,
            reset_xform_properties=reset_xform,
        )
        if scale is not None:
            kwargs["scale"] = np.array(scale, dtype=np.float64)

        xform = SingleXFormPrim(**kwargs)
        world.scene.add(xform)
        return [xform]

    # --------- 情况 2：从 objaverse++/downloaded_glbs 随机选择本地物体 ---------
    asset_path = _pick_random_local_asset(seed=seed)
    print(f"  已随机加载 1 个 Objaverse++ 物体（seed={seed}，可复现）: {asset_path}")
    add_reference_to_stage(usd_path=asset_path, prim_path=prim_path)

    # 计算等比例缩放，使包围盒落在 [-1,1]^3
    uniform_scale = _compute_uniform_scale_for_bbox(prim_path)
    if scale is not None:
        # 如果用户再传入额外 scale，则两者相乘
        final_scale = np.array(scale, dtype=np.float64) * uniform_scale
    else:
        final_scale = np.array(
            [uniform_scale, uniform_scale, uniform_scale],
            dtype=np.float64,
        )

    position = np.array([0.0, 0.0, base_height], dtype=np.float64)
    xform = SingleXFormPrim(
        prim_path=prim_path,
        name=name,
        position=position,
        reset_xform_properties=True,
        scale=final_scale,
    )
    world.scene.add(xform)

    return [xform], asset_path
