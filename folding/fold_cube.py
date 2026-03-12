import os
import sys
import math
import argparse
import numpy as np
import carb.settings
from isaacsim import SimulationApp


def _parse_args():
    p = argparse.ArgumentParser(description="Create cube net and fold into a cube (render 3 views each step).")
    p.add_argument(
        "--out-dir",
        default="/home/user/isaacsim/SpatialGym/folding/render_images",
        help="输出目录（每个 step 一个子目录，内含 view0/1/2.png）",
    )
    p.add_argument("--headless", action="store_true", default=True, help="无头模式运行（默认开启）")
    p.add_argument("--no-headless", dest="headless", action="store_false", help="打开 GUI")
    p.add_argument("--cube-size", type=float, default=1.0, help="正方体边长（每个面边长）")
    p.add_argument("--thickness", type=float, default=0.02, help="面片厚度（薄方片）")
    p.add_argument("--rt-subframes", type=int, default=4, help="replicator rt_subframes")
    return p.parse_args()


ARGS = _parse_args()
simulation_app = SimulationApp({"headless": ARGS.headless})

import omni.usd
import omni.replicator.core as rep
from pxr import UsdGeom
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import VisualCuboid
from isaacsim.core.api.materials.preview_surface import PreviewSurface
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.string import find_unique_string_name


def _add_overlay_ground_plane_no_grid():
    """在默认地面上方加一层无网格平面，遮住默认网格线（与 objaverse++/render.py 一致）。"""
    size = 30.0
    z = 0.01
    color = (0.25, 0.35, 0.7)
    plane = rep.create.plane(position=(0.0, 0.0, z), scale=(size, size, 1.0))
    mat = rep.create.material_omnipbr(diffuse=color)
    with plane:
        rep.modify.material(mat)


def _ensure_prim_path_free(prim_path: str):
    stage = omni.usd.get_context().get_stage()
    if stage and is_prim_path_valid(prim_path):
        stage.RemovePrim(prim_path)


def _quat_multiply(q1, q2):
    """四元数乘法 q1 * q2，顺序 (w,x,y,z)。"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_axis_angle(axis: str, angle_degrees: float):
    """生成绕 world 轴 (x/y/z) 旋转 angle 的四元数 (w,x,y,z)。"""
    a = math.radians(angle_degrees) * 0.5
    s = math.sin(a)
    c = math.cos(a)
    if axis == "x":
        return np.array([c, s, 0.0, 0.0], dtype=np.float64)
    if axis == "y":
        return np.array([c, 0.0, s, 0.0], dtype=np.float64)
    if axis == "z":
        return np.array([c, 0.0, 0.0, s], dtype=np.float64)
    raise ValueError(f"unknown axis: {axis}")


def _rot_matrix(axis: str, angle_degrees: float):
    a = math.radians(angle_degrees)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(f"unknown axis: {axis}")


def _rotate_pose_about_axis(obj, axis: str, angle_degrees: float, center: np.ndarray):
    """绕 world 轴 (x/y/z) 且通过 center 的轴线旋转对象（同时更新位置与四元数）。"""
    pos, orient = obj.get_world_pose()
    pos_np = pos.cpu().numpy() if hasattr(pos, "cpu") else np.array(pos, dtype=np.float64)
    q_np = orient.cpu().numpy() if hasattr(orient, "cpu") else np.array(orient, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)

    R = _rot_matrix(axis, angle_degrees)
    new_pos = center + R @ (pos_np - center)

    dq = _quat_from_axis_angle(axis, angle_degrees)
    new_q = _quat_multiply(dq, q_np)
    obj.set_world_pose(position=new_pos, orientation=new_q)


def _rotate_point_about_axis(point, axis: str, angle_degrees: float, center):
    point = np.asarray(point, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    R = _rot_matrix(axis, angle_degrees)
    return center + R @ (point - center)


def _make_material(color_01: np.ndarray, roughness: float = 0.6, metallic: float = 0.0):
    mat_path = find_unique_string_name(
        initial_name="/World/Looks/folding_mat",
        is_unique_fn=lambda x: not is_prim_path_valid(x),
    )
    return PreviewSurface(
        prim_path=mat_path,
        color=np.asarray(color_01, dtype=np.float64),
        roughness=float(roughness),
        metallic=float(metallic),
    )


def _setup_cameras_and_lights(look_at):
    # 与 objaverse++/render.py 对齐：同高度绕目标 120° 分布
    r_xy = 4 * (2 ** 0.5)
    z_cam = 4.0
    az = [np.pi / 4, np.pi / 4 + 2 * np.pi / 3, np.pi / 4 + 4 * np.pi / 3]
    cam_positions = [(float(r_xy * np.cos(a)), float(r_xy * np.sin(a)), z_cam) for a in az]
    cams = [rep.create.camera(position=pos, look_at=look_at) for pos in cam_positions]
    rps = [rep.create.render_product(cam, (768, 768)) for cam in cams]
    annots = [rep.AnnotatorRegistry.get_annotator("rgb") for _ in range(len(cams))]
    for i, ann in enumerate(annots):
        ann.attach(rps[i])

    rep.create.light(position=(4, 4, 4), intensity=500, color=(1.0, 1.0, 1.0))
    rep.create.light(position=(-3, 2, 3), intensity=200, color=(1, 1, 1.0))
    rep.create.light(position=(-2, -2, 2), intensity=200, color=(1, 1, 1))
    rep.create.light(position=(0, 0, 5), intensity=100, color=(1.0, 1.0, 1.0))
    rep.create.light(position=(3, -2, 3), intensity=200, color=(1.0, 1, 1))
    return annots


def _step_and_render(world: World, rgb_annots, out_dir: str, rt_subframes: int = 4, settle_steps: int = 30):
    for _ in range(settle_steps):
        world.step(render=False)
        simulation_app.update()
    rep.orchestrator.step(rt_subframes=rt_subframes)
    os.makedirs(out_dir, exist_ok=True)
    for v, ann in enumerate(rgb_annots):
        rgb_data = ann.get_data()
        if hasattr(rgb_data, "cpu"):
            rgb_data = rgb_data.cpu().numpy()
        elif not isinstance(rgb_data, np.ndarray):
            rgb_data = np.array(rgb_data)
        Image.fromarray(rgb_data).save(os.path.join(out_dir, f"view{v}.png"))


def main():
    out_root = os.path.abspath(ARGS.out_dir)
    os.makedirs(out_root, exist_ok=True)

    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    # _add_overlay_ground_plane_no_grid()
    world.reset()

    cube_size = float(ARGS.cube_size)
    t = float(ARGS.thickness)
    z0 = 0.01 + 0.5 * t

    base_prim = "/World/Folding"
    stage = omni.usd.get_context().get_stage()
    if stage:
        if not stage.GetPrimAtPath(base_prim):
            UsdGeom.Xform.Define(stage, base_prim)

    # 展开图布局（单位：cube_size），中心面为“底面”
    layout = {
        "center": (0.0, 0.0),
        "top": (0.0, 1.0),
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
        "bottom": (0.0, -1.0),
        "bottom2": (0.0, -2.0),
    }

    colors_01 = {
        "center": (0.95, 0.25, 0.25),   # 红
        "top": (0.25, 0.95, 0.25),      # 绿
        "left": (0.25, 0.35, 0.95),     # 蓝
        "right": (0.95, 0.85, 0.25),    # 黄
        "bottom": (0.80, 0.25, 0.95),   # 紫
        "bottom2": (0.25, 0.95, 0.90),  # 青
    }

    mats = {k: _make_material(np.array(v, dtype=np.float64)) for k, v in colors_01.items()}

    faces = {}
    for name, (gx, gy) in layout.items():
        prim_path = f"{base_prim}/{name}"
        _ensure_prim_path_free(prim_path)
        pos = np.array([gx * cube_size, gy * cube_size, z0], dtype=np.float64)
        faces[name] = world.scene.add(
            VisualCuboid(
                prim_path=prim_path,
                name=f"face_{name}",
                position=pos,
                size=cube_size,
                scale=np.array([1.0, 1.0, t / cube_size], dtype=np.float64),
                visual_material=mats[name],
            )
        )

    # 相机看向折叠后立方体中心（约在 z=0.5*cube_size）
    look_at = (0.0, 0.0, 0.5 * cube_size)
    rgb_annots = _setup_cameras_and_lights(look_at=look_at)
    rep.orchestrator.preview()

    # 初始渲染：展开图
    _step_and_render(world, rgb_annots, os.path.join(out_root, "step00_net"), ARGS.rt_subframes, settle_steps=80)

    # 折叠顺序（每步折叠 90°，并在每步后渲染一次）
    # 以 center 为底面：top/left/right/bottom 四面竖起，最后 bottom2 合上成为顶面。
    # 注意：bottom2 与 bottom 相连，因此 bottom 竖起时 bottom2 也随之整体转动（仍与 bottom 共面），最后再绕两者共享边折起。

    # step01: fold top up around edge y=+0.5
    pivot_top = np.array([0.0, 0.5 * cube_size, z0], dtype=np.float64)
    _rotate_pose_about_axis(faces["top"], axis="x", angle_degrees=90, center=pivot_top)
    _step_and_render(world, rgb_annots, os.path.join(out_root, "step01_fold_top"), ARGS.rt_subframes)

    # step02: fold left up around edge x=-0.5
    pivot_left = np.array([-0.5 * cube_size, 0.0, z0], dtype=np.float64)
    _rotate_pose_about_axis(faces["left"], axis="y", angle_degrees=90, center=pivot_left)
    _step_and_render(world, rgb_annots, os.path.join(out_root, "step02_fold_left"), ARGS.rt_subframes)

    # step03: fold right up around edge x=+0.5
    pivot_right = np.array([0.5 * cube_size, 0.0, z0], dtype=np.float64)
    _rotate_pose_about_axis(faces["right"], axis="y", angle_degrees=-90, center=pivot_right)
    _step_and_render(world, rgb_annots, os.path.join(out_root, "step03_fold_right"), ARGS.rt_subframes)

    # step04: fold bottom up around edge y=-0.5（bottom2 与 bottom 相连，先一起转起）
    pivot_bottom = np.array([0.0, -0.5 * cube_size, z0], dtype=np.float64)
    _rotate_pose_about_axis(faces["bottom"], axis="x", angle_degrees=-90, center=pivot_bottom)
    _rotate_pose_about_axis(faces["bottom2"], axis="x", angle_degrees=-90, center=pivot_bottom)
    _step_and_render(world, rgb_annots, os.path.join(out_root, "step04_fold_bottom"), ARGS.rt_subframes)

    # step05: fold bottom2 to close cube: rotate around edge between bottom and bottom2.
    # 该边在初始平面上是 y=-1.5 的 x 轴方向线段；经过 step04 绕 x 轴旋转 90° 后，仍平行 x 轴。
    edge_point_initial = np.array([0.0, -1.5 * cube_size, z0], dtype=np.float64)
    edge_point_after = _rotate_point_about_axis(edge_point_initial, axis="x", angle_degrees=-90, center=pivot_bottom)
    _rotate_pose_about_axis(faces["bottom2"], axis="x", angle_degrees=-90, center=edge_point_after)
    _step_and_render(world, rgb_annots, os.path.join(out_root, "step05_close_cube"), ARGS.rt_subframes)

    rep.orchestrator.wait_until_complete()
    simulation_app.close()


if __name__ == "__main__":
    main()

