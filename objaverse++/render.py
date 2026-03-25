"""
渲染 objaverse++/downloaded_glbs 中的物体，每个物体只渲染一张图。
尺寸、光照等参考 Mental_Rotation/mental_rotation.py，保存到 objaverse++/render_images。
"""
import os
import sys
import argparse
import numpy as np
import carb.settings
from isaacsim import SimulationApp
import json


def _parse_args():
    parser = argparse.ArgumentParser(description="渲染 Objaverse++ 物体为单张图片")
    parser.add_argument(
        "--glb-dir",
        default=None,
        help="存放 .glb/.usd 的目录，默认 objaverse++/downloaded_glbs",
    )
    parser.add_argument(
        "--out_dir",
        default='/home/user/isaacsim/SpatialGym/objaverse++/render_images',
        help="输出图片目录，默认 objaverse++/render_images",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="无头模式运行（默认开启）",
    )
    parser.add_argument(
        "--no-headless",
        dest="headless",
        action="store_false",
        help="打开 GUI",
    )
    return parser.parse_args()


ARGS = _parse_args()
simulation_app = SimulationApp({"headless": ARGS.headless})

import omni.replicator.core as rep
import omni.usd
from pxr import Usd, UsdGeom
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats
from isaacsim.core.prims import SingleXFormPrim
from PIL import Image

# GLB/glTF 默认 Y-up，Isaac Sim 为 Z-up。绕 X 轴 -90° 使物体“立正”
_Y_UP_TO_Z_UP_EULER = np.array([[0, 0, 0]], dtype=np.float64)
_Y_UP_TO_Z_UP_QUAT = euler_angles_to_quats(_Y_UP_TO_Z_UP_EULER, degrees=True)
if _Y_UP_TO_Z_UP_QUAT.ndim > 1:
    _Y_UP_TO_Z_UP_QUAT = _Y_UP_TO_Z_UP_QUAT[0]
# 再绕 Z 轴 180°，使物体面向相机（相机在 (4,4,4)）
_FACE_CAMERA_EULER = np.array([[0, 0, 180]], dtype=np.float64)
_FACE_CAMERA_QUAT = euler_angles_to_quats(_FACE_CAMERA_EULER, degrees=True)
if _FACE_CAMERA_QUAT.ndim > 1:
    _FACE_CAMERA_QUAT = _FACE_CAMERA_QUAT[0]


def _quat_multiply(q1, q2):
    """四元数乘法 q1 * q2，顺序 (w,x,y,z)。"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


# 先立正 (Y→Z)，再转向相机：最终朝向 = face_camera * upright
_DEFAULT_ORIENTATION = _quat_multiply(_FACE_CAMERA_QUAT, _Y_UP_TO_Z_UP_QUAT)

# 路径
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
GLB_DIR = os.path.abspath(ARGS.glb_dir or os.path.join(script_dir, "downloaded_glbs"))
OUT_DIR = os.path.abspath(ARGS.out_dir or os.path.join(script_dir, "render_images"))
os.makedirs(OUT_DIR, exist_ok=True)
NORMALIZED_META_DIR = os.path.join(script_dir, "normalized_meta_")
os.makedirs(NORMALIZED_META_DIR, exist_ok=True)

# 添加 SpatialGym 到 path，以便 from Mental_Rotation.create_objects 能找到包
spatial_gym_dir = parent_dir  # SpatialGym
if spatial_gym_dir not in sys.path:
    sys.path.insert(0, spatial_gym_dir)

BASE_HEIGHT = 0.0
PRIM_PATH = "/World/ObjaverseObject_0"

def _add_overlay_ground_plane_no_grid():
    """在默认地面上方加一层无网格的简单平面，用来遮住网格线。"""
    size = 30.0
    z = 0.01  # 稍微抬高，避免和默认地面 Z-fighting
    # 近似 Isaac 默认地面的蓝色
    color = (0.25, 0.35, 0.7)

    plane = rep.create.plane(
        position=(0.0, 0.0, z),
        scale=(size, size, 1.0),
    )
    mat = rep.create.material_omnipbr(
        diffuse=color,
    )
    with plane:
        rep.modify.material(mat)


def _wait_for_stage_loaded(max_iters: int = 2000):
    """阻塞等待当前 stage 里所有资源加载完成，避免 bbox / 渲染拿到旧资产或空场景。"""
    ctx = omni.usd.get_context()
    for _ in range(max_iters):
        _, _, pending = ctx.get_stage_loading_status()
        if pending == 0:
            return
        # 驱动一次 Kit 更新，让加载过程推进
        simulation_app.update()
    print("[warn] Stage 仍有资源未加载完成（已达到最大等待步数）")


def _compute_bbox_scale_and_center(prim_path: str) -> tuple:
    """计算等比例缩放系数及包围盒中心。缩放使包围盒落在 [-1,1]^3 内。
    返回 (scale, center)，center 为 (min+max)/2 的 numpy 数组。"""
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise RuntimeError(f"未找到 prim: {prim_path}")
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    bbox = bbox_cache.ComputeWorldBound(prim)
    box = bbox.GetBox()
    min_pt = box.GetMin()
    max_pt = box.GetMax()
    min_np = np.array([min_pt[0], min_pt[1], min_pt[2]], dtype=np.float64)
    max_np = np.array([max_pt[0], max_pt[1], max_pt[2]], dtype=np.float64)
    size = max_np - min_np
    max_extent = float(np.max(np.abs(size)))
    if max_extent <= 0:
        scale = 1.0
    else:
        scale = 2.0 / max_extent
    center = (min_np + max_np) * 0.5
    return scale, center


def _quat_rotate_vector(q, v):
    """用四元数 q (w,x,y,z) 旋转向量 v (3,)。"""
    w, x, y, z = q
    vx, vy, vz = v[0], v[1], v[2]
    return np.array([
        (1 - 2*y*y - 2*z*z)*vx + (2*x*y - 2*w*z)*vy + (2*x*z + 2*w*y)*vz,
        (2*x*y + 2*w*z)*vx + (1 - 2*x*x - 2*z*z)*vy + (2*y*z - 2*w*x)*vz,
        (2*x*z - 2*w*y)*vx + (2*y*z + 2*w*x)*vy + (1 - 2*x*x - 2*y*y)*vz,
    ], dtype=np.float64)


def _load_selected_ids() -> set:
    """从 select_object_results.json 读取 pass=true 的 image_id 集合。"""
    json_path = os.path.join(script_dir, "select_object_results.json")
    if not os.path.isfile(json_path):
        print(f"[warn] 未找到 {json_path}，将渲染全部资产")
        return None  # None 表示不过滤
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    selected = {entry["image_id"] for entry in data.get("results", []) if entry.get("pass")}
    print(f"  select_object_results.json: 共 {data.get('total', '?')} 条，pass=true {len(selected)} 条")
    return selected


def _list_assets(dir_path, selected_ids=None):
    """列出目录下符合筛选条件的 .glb / .usd / .usda / .usdc 文件路径。
    selected_ids 为 None 时不过滤；否则只返回 stem 在集合中的文件。"""
    if not os.path.isdir(dir_path):
        return []
    out = []
    for fn in os.listdir(dir_path):
        low = fn.lower()
        if not low.endswith((".glb", ".usd", ".usda", ".usdc")):
            continue
        stem = os.path.splitext(fn)[0]
        if selected_ids is not None and stem not in selected_ids:
            continue
        out.append(os.path.join(dir_path, fn))
    return sorted(out)


def _load_one_object(world, asset_path):
    """加载一个资产到场景并返回 xform。按 bbox 等比例缩放，并平移到统一位置 (0, 0, BASE_HEIGHT) 为几何中心。"""
    add_reference_to_stage(usd_path=asset_path, prim_path=PRIM_PATH)
    # 等待新引用的资产真正加载完成，避免 bbox 读到上一个资产的数据
    _wait_for_stage_loaded()
    uniform_scale, bbox_center = _compute_bbox_scale_and_center(PRIM_PATH)
    scale = np.array([uniform_scale, uniform_scale, uniform_scale], dtype=np.float64)
    print(scale)
    # 缩放后几何中心在局部空间为 scale * bbox_center，再经朝向旋转到世界空间
    scaled_center = scale * bbox_center
    rotated_center = _quat_rotate_vector(_DEFAULT_ORIENTATION, scaled_center)
    # 使物体几何中心落在 (0, 0, BASE_HEIGHT)
    target_center = np.array([0.0, 0.0, BASE_HEIGHT], dtype=np.float64)
    position = target_center - rotated_center

    # 保存 meta 信息到 normalized_meta（与 render_convert.py 格式一致）
    stem = os.path.splitext(os.path.basename(asset_path))[0]
    meta_json = os.path.join(NORMALIZED_META_DIR, f"{stem}.json")
    if not os.path.isfile(meta_json):
        meta = {
            "source_asset": asset_path,
            "scale": float(uniform_scale),
            "position": [float(position[0]), float(position[1]), float(position[2])],
            "orientation_wxyz": [float(v) for v in _DEFAULT_ORIENTATION],
        }
        with open(meta_json, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    xform = SingleXFormPrim(
        prim_path=PRIM_PATH,
        name=f"objaverse_object_{asset_path.split('/')[-1].split('.')[0]}",
        position=position,
        orientation=_DEFAULT_ORIENTATION,
        reset_xform_properties=True,
        scale=scale,
    )
    world.scene.add(xform)
    return xform


def _remove_object(world, xform):
    """从场景和 stage 移除物体。"""
    try:
        world.scene.remove(xform)
    except Exception:
        pass
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(PRIM_PATH)
    if prim:
        stage.RemovePrim(PRIM_PATH)


def main():
    selected_ids = _load_selected_ids()
    assets = _list_assets(GLB_DIR, selected_ids)
    if not assets:
        print(f"未在 {GLB_DIR} 中找到 .glb/.usd 文件，退出。")
        simulation_app.close()
        return

    print(f"创建世界...")
    my_world = World(stage_units_in_meters=1.0)
    # 先添加默认地面，再用一层无网格平面遮住默认网格
    my_world.scene.add_default_ground_plane()
    _add_overlay_ground_plane_no_grid()
    my_world.reset()

    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)

    # 3 个视角：同高度绕物体 120° 分布，看向 (0, 0, base_height)
    look_at = (0.0, 0.0, BASE_HEIGHT)
    # 视角 0: (4,4,4)；视角 1:  azimuth +120°；视角 2: azimuth +240°
    r_xy = 4 * (2 ** 0.5)  # 水平半径，与 (4,4,4) 一致
    z_cam = 4.0
    _az = [np.pi / 4, np.pi / 4 + 2 * np.pi / 3, np.pi / 4 + 4 * np.pi / 3]
    CAM_POSITIONS = [
        (float(r_xy * np.cos(a)), float(r_xy * np.sin(a)), z_cam) for a in _az
    ]
    NUM_VIEWS = len(CAM_POSITIONS)
    cams = [rep.create.camera(position=pos, look_at=look_at) for pos in CAM_POSITIONS]
    rps = [rep.create.render_product(cam, (768, 768)) for cam in cams]
    rgb_annots = [rep.AnnotatorRegistry.get_annotator("rgb") for _ in range(NUM_VIEWS)]
    for i, ann in enumerate(rgb_annots):
        ann.attach(rps[i])

    # 光源与 mental_rotation 一致
    rep.create.light(position=(4, 4, 4), intensity=500, color=(1.0, 1.0, 1.0))
    rep.create.light(position=(-3, 2, 3), intensity=200, color=(1, 1, 1.0))
    rep.create.light(position=(-2, -2, 2), intensity=200, color=(1, 1, 1))
    rep.create.light(position=(0, 0, 5), intensity=100, color=(1.0, 1.0, 1.0))
    rep.create.light(position=(3, -2, 3), intensity=200, color=(1.0, 1, 1))

    rep.orchestrator.preview()
    # 在 SimulationApp 启动后再导入，避免 isaacsim.core 未就绪
    if spatial_gym_dir not in sys.path:
        sys.path.insert(0, spatial_gym_dir)
    from Mental_Rotation.create_objects import create_xyz_axes
    x_axis, y_axis, z_axis = create_xyz_axes(
        my_world, axis_length=2.0, axis_radius=0.05, base_height=BASE_HEIGHT, origin=look_at
    )
    for i, asset_path in enumerate(assets):
        stem = os.path.splitext(os.path.basename(asset_path))[0]
        print(f"[{i+1}/{len(assets)}] {os.path.basename(asset_path)}")
        id_path = os.path.join(OUT_DIR, stem)
        if os.path.exists(id_path):
            if os.path.exists(os.path.join(id_path, "view0.png")) and os.path.exists(os.path.join(id_path, "view1.png")) and os.path.exists(os.path.join(id_path, "view2.png")):
                print(f"  已存在: {id_path}")
                continue

        try:
            xform = _load_one_object(my_world, asset_path)
        except Exception as e:
            print(f"  加载失败: {e}")
            continue

        # 再次确保与该资产相关的加载任务全部完成（大资产可能仍在 streaming）
        _wait_for_stage_loaded()

        wait_steps = 200
        for _ in range(wait_steps):
            my_world.step(render=False)
            simulation_app.update()

        for _ in range(50):
            my_world.step(render=False)
            simulation_app.update()

        rep.orchestrator.step(rt_subframes=4)
        os.makedirs(os.path.join(OUT_DIR, stem), exist_ok=True)
        for v in range(NUM_VIEWS):
            rgb_data = rgb_annots[v].get_data()
            if hasattr(rgb_data, "cpu"):
                rgb_data = rgb_data.cpu().numpy()
            elif not isinstance(rgb_data, np.ndarray):
                rgb_data = np.array(rgb_data)
            img = Image.fromarray(rgb_data)
            out_path_v = os.path.join(OUT_DIR, f"{stem}",f"view{v}.png")
            img.save(out_path_v)
        print(f"  -> {stem}/view0.png, {stem}/view1.png, {stem}/view2.png")

        _remove_object(my_world, xform)

        # 多跑几步并强制渲染几帧空场景，让阴影/RT 缓存更新，避免下一张图出现上一物体的影子
        for _ in range(150):
            my_world.step(render=False)
            simulation_app.update()
        rep.orchestrator.step(rt_subframes=4)
        rep.orchestrator.step(rt_subframes=4)

    print(f"\n渲染完成，共 {len(assets)} 个物体，图片保存在: {OUT_DIR}")
    rep.orchestrator.wait_until_complete()
    simulation_app.close()


if __name__ == "__main__":
    main()
