import numpy as np
import omni.usd
from isaacsim.core.api.objects import VisualCuboid
from isaacsim.core.api.materials.preview_surface import PreviewSurface
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.string import find_unique_string_name

try:
    from isaacsim.core.api.objects import VisualSphere
except ImportError:
    VisualSphere = None
try:
    from isaacsim.core.api.objects import VisualCylinder
except ImportError:
    VisualCylinder = None

from .clevr_config import SIZE_TO_RADIUS, color_name_to_np

BASE_PRIM = "/World/CLEVR"
OBJECT_NAME_PREFIX = "clevr_obj"

# 材质外观：metal=高光/金属感，rubber=哑光
MATERIAL_ROUGHNESS_METALLIC = {
    "metal": (0.2, 1.0),
    "rubber": (0.8, 0.0),
}


def _make_prim_path(i):
    return f"{BASE_PRIM}_{i}"


def _ensure_prim_path_free(prim_path):
    """若路径已存在则从 stage 删除，避免 VisualSphere/VisualCuboid 将已有 prim 误解析为错误类型。"""
    stage = omni.usd.get_context().get_stage()
    if stage and is_prim_path_valid(prim_path):
        stage.RemovePrim(prim_path)


def _color_isaac(color_0_255):
    """Isaac Sim PreviewSurface 使用 0–1 颜色，传入 (3,) 0–255 转为 0–1。"""
    return np.asarray(color_0_255, dtype=np.float64) / 255.0


def _make_visual_material(material_name, color_01, index):
    """按 CLEVR 材质生成 PreviewSurface：metal 高光，rubber 哑光。"""
    roughness, metallic = MATERIAL_ROUGHNESS_METALLIC.get(
        material_name, MATERIAL_ROUGHNESS_METALLIC["rubber"]
    )
    mat_path = find_unique_string_name(
        initial_name="/World/Looks/clevr_mat",
        is_unique_fn=lambda x: not is_prim_path_valid(x),
    )
    return PreviewSurface(
        prim_path=mat_path,
        color=color_01,
        roughness=roughness,
        metallic=metallic,
    )


def create_clevr_objects_in_world(world, scene_struct):
    """
    根据 scene_struct["objects"] 在 world 中创建物体，并加入 world.scene。
    形状随机（cube/sphere/cylinder），材质随机（metal/rubber 影响粗糙度与金属度），颜色随机。
    物体中心 z = base_height + half_h，底面贴地时 base_height=0。
    返回: (list of prim 对象, scene_struct)。
    """
    objects_spec = scene_struct["objects"]
    base_height = scene_struct.get("base_height", 0.0)
    print(f"  VisualSphere 可用: {VisualSphere is not None}, VisualCylinder 可用: {VisualCylinder is not None}")
    created = []
    for i, obj in enumerate(objects_spec):
        shape = obj["shape"]
        size_name = obj["size"]
        color_name = obj["color"]
        material_name = obj.get("material", "rubber")
        x, y, z = obj["3d_coords"]
        r = SIZE_TO_RADIUS[size_name]
        pos = np.array([x, y, z], dtype=np.float64)
        color = color_name_to_np(color_name)
        prim_path = _make_prim_path(i)
        name = f"{OBJECT_NAME_PREFIX}_{i}"
        _ensure_prim_path_free(prim_path)
        color_01 = _color_isaac(color)
        visual_material = _make_visual_material(material_name, color_01, i)

        if shape == "cube":
            side = 2.0 * r
            prim = world.scene.add(
                VisualCuboid(
                    prim_path=prim_path,
                    name=name,
                    position=pos,
                    size=side,
                    visual_material=visual_material,
                )
            )
            created.append(prim)
        elif shape == "sphere":
            if VisualSphere is not None:
                prim = world.scene.add(
                    VisualSphere(
                        prim_path=prim_path,
                        name=name,
                        position=pos,
                        radius=r,
                        visual_material=visual_material,
                    )
                )
                created.append(prim)
            else:
                side = 2.0 * r * 0.8
                prim = world.scene.add(
                    VisualCuboid(
                        prim_path=prim_path,
                        name=name,
                        position=pos,
                        size=side,
                        visual_material=visual_material,
                    )
                )
                created.append(prim)
        elif shape == "cylinder":
            if VisualCylinder is not None:
                prim = world.scene.add(
                    VisualCylinder(
                        prim_path=prim_path,
                        name=name,
                        position=pos,
                        radius=r,
                        height=2.0 * r,
                        visual_material=visual_material,
                    )
                )
                created.append(prim)
            else:
                side = 2.0 * r * 0.8
                prim = world.scene.add(
                    VisualCuboid(
                        prim_path=prim_path,
                        name=name,
                        position=pos,
                        size=side,
                        visual_material=visual_material,
                    )
                )
                created.append(prim)
        else:
            raise ValueError(f"未知形状: {shape}")
    return created, scene_struct


def remove_clevr_objects(world, created_list):
    """从 scene 移除并从 stage 删除 prim，避免下一场景复用路径时类型冲突。"""
    stage = omni.usd.get_context().get_stage()
    for prim in created_list:
        try:
            world.scene.remove(prim)
        except Exception:
            pass
        if stage is not None and hasattr(prim, "prim_path"):
            path = prim.prim_path
            if path and is_prim_path_valid(path):
                stage.RemovePrim(path)
