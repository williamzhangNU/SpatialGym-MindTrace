import os
import numpy as np
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import SingleXFormPrim


def create_one_objaverse_object(
    world,
    usd_path,
    prim_path="/World/ObjaverseObject_0",
    name="objaverse_object_0",
    base_height=1.0,
    scale=None,
):
    """
    在场景中加载一个外部 USD 物体（例如来自 Objaverse++ 的模型），并返回可被旋转的 prim 列表。

    Args:
        world: World 对象
        usd_path: 本地 USD 文件路径（需为 .usd / .usda / .usdc）
        prim_path: 该物体在 stage 上的 prim 路径，默认 "/World/ObjaverseObject_0"
        name: 物体在 scene 中的短名称，需在场景中唯一
        base_height: 物体底面高度（z），默认 1.0
        scale: 可选，(sx, sy, sz) 本地缩放；None 表示不修改缩放

    Returns:
        list: 包含一个 SingleXFormPrim 的列表，与 create_4_L / create_random_shape 返回格式一致，
              可直接传给 rotation_utils.rotate_objects()。
    """
    if not os.path.isfile(usd_path):
        raise FileNotFoundError(
            f"Objaverse++ USD 文件不存在: {usd_path}\n"
            "请从 Objaverse++/Hugging Face 下载模型并转换为 USD，或使用本地 USD 路径。"
        )

    add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)

    position = np.array([0.0, 0.0, base_height], dtype=np.float64)
    # 有缩放时重置 xform，确保 translate/orient/scale 顺序正确、缩放生效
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
