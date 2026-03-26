"""
渲染 objaverse++/downloaded_glbs 中的物体，每个物体只渲染一张图。
尺寸、光照等参考 Mental_Rotation/mental_rotation.py，保存到 objaverse++/render_images。
"""
import os
import sys
import argparse
import json
import numpy as np
import carb.settings
from isaacsim import SimulationApp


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
from pxr import Usd, UsdGeom, Gf
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from PIL import Image
# 路径
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
GLB_DIR = os.path.abspath(ARGS.glb_dir or os.path.join(script_dir, "downloaded_glbs"))
OUT_DIR = os.path.abspath(ARGS.out_dir or os.path.join(script_dir, "render_images"))
os.makedirs(OUT_DIR, exist_ok=True)
NORMALIZED_DIR = os.path.join(script_dir, "normalized_usd")
NORMALIZED_META_DIR = os.path.join(script_dir, "normalized_meta")
NORMALIZED_SRC_DIR = os.path.join(script_dir, "normalized_src")
os.makedirs(NORMALIZED_DIR, exist_ok=True)
os.makedirs(NORMALIZED_META_DIR, exist_ok=True)
os.makedirs(NORMALIZED_SRC_DIR, exist_ok=True)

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


def _compute_normalize_params(asset_path: str):
    """加载原始资产到临时 prim，计算 normalize 所需参数（仅缩放和位移，不改变朝向）。
    返回 (uniform_scale, bbox_center)，由调用方在写 USD 时计算 translate = -scale * center。"""
    tmp_prim_path = "/World/RawObj_Tmp"
    stage = omni.usd.get_context().get_stage()
    old = stage.GetPrimAtPath(tmp_prim_path)
    if old:
        stage.RemovePrim(tmp_prim_path)

    add_reference_to_stage(usd_path=asset_path, prim_path=tmp_prim_path)
    _wait_for_stage_loaded()
    uniform_scale, bbox_center = _compute_bbox_scale_and_center(tmp_prim_path)

    # 清理临时 prim
    stage.RemovePrim(tmp_prim_path)
    return uniform_scale, bbox_center


def _write_normalized_usd(src_asset_path: str, dst_usd_path: str, scale: float, center):
    """创建一个包装 USD：/World/NormalizedObj 上写入 normalize 变换（仅缩放+位移，不改变朝向），子 prim reference 原始资产。

    使用标准 TRS 顺序（Translate → Orient → Scale）：
      1. Scale 先将物体等比例缩放
      2. Translate 再将缩放后的几何中心平移到原点
    position 与 scale 解耦：translate = -scale * center。
    """
    os.makedirs(os.path.dirname(dst_usd_path), exist_ok=True)
    stage = Usd.Stage.CreateNew(dst_usd_path)
    # 设置 stage 元数据，与 Isaac Sim 一致（Z-up、米制）
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    world = UsdGeom.Xform.Define(stage, "/World")
    norm = UsdGeom.Xform.Define(stage, "/World/NormalizedObj")
    raw = stage.DefinePrim("/World/NormalizedObj/RawObj", "Xform")
    raw.GetReferences().AddReference(src_asset_path)

    # 标准 TRS 顺序：Translate, Orient（此处省略）, Scale
    # USD xformOp 组合：M = T * S，即先 Scale 后 Translate
    # translate = -scale * center，使缩放后的几何中心落在原点
    translate = -scale * center
    xformable = UsdGeom.Xformable(norm.GetPrim())
    xformable.AddTranslateOp().Set(Gf.Vec3d(float(translate[0]), float(translate[1]), float(translate[2])))
    xformable.AddScaleOp().Set(Gf.Vec3d(float(scale), float(scale), float(scale)))

    stage.SetDefaultPrim(world.GetPrim())
    stage.Save()


def _normalized_usd_is_valid(norm_usd: str) -> bool:
    """校验缓存的 normalized USD 是否可用（检查 /World/NormalizedObj 存在且有 scale op）。"""
    if not os.path.isfile(norm_usd):
        return False
    stage = Usd.Stage.Open(norm_usd)
    if stage is None:
        return False
    prim = stage.GetPrimAtPath("/World/NormalizedObj")
    if not prim:
        return False
    scale_attr = prim.GetAttribute("xformOp:scale")
    return bool(scale_attr)


def _cache_source_asset(asset_path: str) -> str:
    """把源资产复制到稳定目录，避免引用临时文件导致 USD 打开时丢几何。"""
    stem = os.path.splitext(os.path.basename(asset_path))[0]
    ext = os.path.splitext(asset_path)[1].lower()
    cached = os.path.join(NORMALIZED_SRC_DIR, f"{stem}{ext}")
    if os.path.isfile(cached):
        return cached
    import shutil

    shutil.copy2(asset_path, cached)
    return cached


def _ensure_normalized_usd(asset_path: str):
    """若不存在则生成 normalized USD + meta，存在则直接复用。"""
    stem = os.path.splitext(os.path.basename(asset_path))[0]
    norm_usd = os.path.join(NORMALIZED_DIR, f"{stem}.usda")
    meta_json = os.path.join(NORMALIZED_META_DIR, f"{stem}.json")
    if _normalized_usd_is_valid(norm_usd):
        return norm_usd
    if os.path.isfile(norm_usd):
        print(f"  检测到损坏/旧版 normalized USD，重新生成: {norm_usd}")
        os.remove(norm_usd)

    cached_src = _cache_source_asset(asset_path)
    uniform_scale, bbox_center = _compute_normalize_params(cached_src)
    _write_normalized_usd(cached_src, norm_usd, uniform_scale, bbox_center)
    translate = -uniform_scale * bbox_center
    meta = {
        "source_asset": asset_path,
        "cached_source_asset": cached_src,
        "normalized_usd": norm_usd,
        "scale": float(uniform_scale),
        "bbox_center": [float(bbox_center[0]), float(bbox_center[1]), float(bbox_center[2])],
        "translate": [float(translate[0]), float(translate[1]), float(translate[2])],
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  已生成 normalized USD: {norm_usd}")
    return norm_usd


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


def _load_one_object(world, normalized_usd_path):
    """加载已经 normalize 过的 USD。"""
    add_reference_to_stage(usd_path=normalized_usd_path, prim_path=PRIM_PATH)
    _wait_for_stage_loaded()
    return None


def _remove_object(world, xform):
    """从场景和 stage 移除物体。"""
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

    # 3 个视角：同高度绕物体 120° 分布，看向原点 (0, 0, 0)
    look_at = (0.0, 0.0, 0.0)
    # 视角 0: (4,4,4)；视角 1: azimuth +120°；视角 2: azimuth +240°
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
            normalized_usd = _ensure_normalized_usd(asset_path)
            xform = _load_one_object(my_world, normalized_usd)
        except Exception as e:
            print(f"  首次加载失败，尝试重建 normalized USD: {e}")
            try:
                stem = os.path.splitext(os.path.basename(asset_path))[0]
                normalized_usd = os.path.join(NORMALIZED_DIR, f"{stem}.usda")
                if os.path.isfile(normalized_usd):
                    os.remove(normalized_usd)
                normalized_usd = _ensure_normalized_usd(asset_path)
                xform = _load_one_object(my_world, normalized_usd)
            except Exception as e2:
                print(f"  重建后仍加载失败: {e2}")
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
