"""
渲染单个 USD/GLB 资产为图片。

用法示例：
  /home/user/isaacsim/python.sh objaverse++/render_simple.py --usd-path /path/to/xxx.usd
"""

import argparse
import os
import sys
from typing import List

import numpy as np
import carb.settings
from isaacsim import SimulationApp


def _parse_args():
    parser = argparse.ArgumentParser(description="渲染单个 USD/GLB 资产")
    parser.add_argument(
        "--usd-path",
        required=True,
        help="输入资产路径（.usd/.usda/.usdc/.glb 均可）",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="输出目录，默认 objaverse++/render_simple_out/<stem>/",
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
    parser.add_argument(
        "--num-views",
        type=int,
        default=3,
        choices=[1, 3],
        help="输出视角数量（1 或 3，默认 3）",
    )
    return parser.parse_args()


ARGS = _parse_args()
simulation_app = SimulationApp({"headless": ARGS.headless})

import omni.replicator.core as rep
import omni.usd
from pxr import Usd, UsdGeom
from isaacsim.core.api import World
from isaacsim.core.prims import SingleXFormPrim
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats
from isaacsim.core.utils.stage import add_reference_to_stage
from PIL import Image


# GLB/glTF 默认 Y-up，Isaac Sim 为 Z-up。这里沿用 render.py 的默认朝向。
_Y_UP_TO_Z_UP_EULER = np.array([[0, 0, 0]], dtype=np.float64)
_Y_UP_TO_Z_UP_QUAT = euler_angles_to_quats(_Y_UP_TO_Z_UP_EULER, degrees=True)
if _Y_UP_TO_Z_UP_QUAT.ndim > 1:
    _Y_UP_TO_Z_UP_QUAT = _Y_UP_TO_Z_UP_QUAT[0]
_FACE_CAMERA_EULER = np.array([[0, 0, 180]], dtype=np.float64)
_FACE_CAMERA_QUAT = euler_angles_to_quats(_FACE_CAMERA_EULER, degrees=True)
if _FACE_CAMERA_QUAT.ndim > 1:
    _FACE_CAMERA_QUAT = _FACE_CAMERA_QUAT[0]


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


_DEFAULT_ORIENTATION = _quat_multiply(_FACE_CAMERA_QUAT, _Y_UP_TO_Z_UP_QUAT)

BASE_HEIGHT = 4.0
PRIM_PATH = "/World/ObjaverseObject_0"


def _wait_for_stage_loaded(max_iters: int = 2000):
    """等待 stage 资源加载完成。"""
    ctx = omni.usd.get_context()
    for _ in range(max_iters):
        _, _, pending = ctx.get_stage_loading_status()
        if pending == 0:
            return
        simulation_app.update()


def _lift_object_up_fixed(prim_path: str, delta_z: float = 2.0) -> None:
    """整体向上平移固定 delta_z 单位（不做 bbox 计算）。"""
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or abs(delta_z) < 1e-6:
        return
    xform = UsdGeom.Xformable(prim)
    # 如果已经有 translateOp，就在原基础上叠加；否则新建一个
    ops = xform.GetOrderedXformOps()
    translate_op = None
    for op in ops:
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            translate_op = op
            break
    if translate_op is None:
        translate_op = xform.AddTranslateOp()
        base = (0.0, 0.0, 0.0)
    else:
        base = translate_op.Get()
    tx, ty, tz = base
    translate_op.Set((tx, ty, tz + delta_z))


def _load_one_object(world: World, asset_path: str) -> SingleXFormPrim:
    """加载资产，并整体向上平移固定 2 个单位。"""
    add_reference_to_stage(usd_path=asset_path, prim_path=PRIM_PATH)
    _wait_for_stage_loaded()

    # 若输入 USD 缺少 defaultPrim，会导致 reference 失败，渲染出空图
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(PRIM_PATH)
    if (not prim) or (not prim.IsValid()):
        raise RuntimeError(f"引用资产失败（可能缺少 defaultPrim）：{asset_path}")

    # 整体向上平移 2 单位，避免被地面遮挡
    _lift_object_up_fixed(PRIM_PATH, delta_z=1.0)

    xform = SingleXFormPrim(
        prim_path=PRIM_PATH,
        name=f"render_simple_{os.path.splitext(os.path.basename(asset_path))[0]}",
        reset_xform_properties=False,
    )
    world.scene.add(xform)
    return xform


def _remove_object(world: World, xform: SingleXFormPrim):
    try:
        world.scene.remove(xform)
    except Exception:
        pass
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(PRIM_PATH)
    if prim:
        stage.RemovePrim(PRIM_PATH)


def _make_out_dir(asset_path: str) -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    stem = os.path.splitext(os.path.basename(asset_path))[0]
    if ARGS.out_dir:
        out = os.path.abspath(ARGS.out_dir)
        # 若用户传的是根目录，则按 stem 再建一层
        if os.path.splitext(os.path.basename(out))[1].lower() not in (".png", ".jpg", ".jpeg"):
            out = os.path.join(out, stem)
    else:
        out = os.path.join(script_dir, "render_simple_out", stem)
    os.makedirs(out, exist_ok=True)
    return out


def main():
    asset_path = os.path.abspath(ARGS.usd_path)
    if not os.path.isfile(asset_path):
        print(f"未找到输入资产: {asset_path}")
        simulation_app.close()
        return

    out_dir = _make_out_dir(asset_path)
    print(f"输入资产: {asset_path}")
    print(f"输出目录: {out_dir}")

    my_world = World(stage_units_in_meters=1.0)
    my_world.scene.add_default_ground_plane()
    my_world.reset()

    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)

    try:
        xform = _load_one_object(my_world, asset_path)
    except Exception as e:
        print(f"加载失败: {e}")
        simulation_app.close()
        return

    _wait_for_stage_loaded()

    look_at = (0.0, 0.0, 2.0)
    if ARGS.num_views == 1:
        cam_positions: List[tuple] = [(4.0, 4.0, 4.0)]
    else:
        r_xy = 4 * (2**0.5)
        z_cam = 4.0
        _az = [np.pi / 4, np.pi / 4 + 2 * np.pi / 3, np.pi / 4 + 4 * np.pi / 3]
        cam_positions = [(float(r_xy * np.cos(a)), float(r_xy * np.sin(a)), z_cam) for a in _az]

    cams = [rep.create.camera(position=pos, look_at=look_at) for pos in cam_positions]
    rps = [rep.create.render_product(cam, (768, 768)) for cam in cams]
    rgb_annots = [rep.AnnotatorRegistry.get_annotator("rgb") for _ in rps]
    for ann, rp in zip(rgb_annots, rps):
        ann.attach(rp)

    # 光源（沿用 render.py 的配置）
    rep.create.light(position=(4, 4, 4), intensity=500, color=(1.0, 1.0, 1.0))
    rep.create.light(position=(-3, 2, 3), intensity=200, color=(1, 1, 1.0))
    rep.create.light(position=(-2, -2, 2), intensity=200, color=(1, 1, 1))
    rep.create.light(position=(0, 0, 5), intensity=100, color=(1.0, 1.0, 1.0))
    rep.create.light(position=(3, -2, 3), intensity=200, color=(1.0, 1, 1))

    rep.orchestrator.preview()

    # 稳定几帧
    for _ in range(200):
        my_world.step(render=False)
        simulation_app.update()

    rep.orchestrator.step(rt_subframes=4)
    for v, ann in enumerate(rgb_annots):
        rgb_data = ann.get_data()
        if hasattr(rgb_data, "cpu"):
            rgb_data = rgb_data.cpu().numpy()
        elif not isinstance(rgb_data, np.ndarray):
            rgb_data = np.array(rgb_data)
        img = Image.fromarray(rgb_data)
        out_path = os.path.join(out_dir, f"view{v}.png")
        img.save(out_path)
        print(f"已保存: {out_path}")

    _remove_object(my_world, xform)

    rep.orchestrator.wait_until_complete()
    simulation_app.close()


if __name__ == "__main__":
    main()

