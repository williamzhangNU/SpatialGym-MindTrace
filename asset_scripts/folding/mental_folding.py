"""
mental_folding.py — SpatialGym T2: 心理折叠 (Mental Folding)

Variant A: 展示一个二维展开网和 K 个候选三维形状。
           VLM 逐面板交互式折叠，最终选择与折叠结果匹配的候选立方体。

Actions:
  fold_panel(panel_name)     — 将指定面板折叠 90°（模拟器渲染中间状态）
  submit_answer(candidate_id) — 提交答案（0-indexed）

Panel names (cross net):
        [back]
  [left][base][right]
        [front]
        [lid]

Folding result → cube face mapping:
  base  → 底面 (-z face)
  back  → 后面 (+y face)
  left  → 左面 (-x face)
  right → 右面 (+x face)
  front → 前面 (-y face)
  lid   → 顶面 (+z face)
"""

import os
import math
import argparse
import json
import random
import numpy as np
import carb.settings
from isaacsim import SimulationApp


# ---------------------------------------------------------------------------
# 命令行参数
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="SpatialGym T2: Mental Folding")
    p.add_argument("--out-dir", default="/home/user/isaacsim/SpatialGym/folding/output",
                   help="输出目录（渲染图像和元数据）")
    p.add_argument("--headless", action="store_true", default=True)
    p.add_argument("--no-headless", dest="headless", action="store_false")
    p.add_argument("--cube-size", type=float, default=1.0, help="每个面板的边长")
    p.add_argument("--thickness", type=float, default=0.03, help="面板厚度")
    p.add_argument("--num-candidates", type=int, default=3, choices=[2, 3, 4],
                   help="候选立方体数量（含 1 个正确答案）")
    p.add_argument("--seed", type=int, default=42, help="随机种子（用于候选颜色打乱）")
    p.add_argument("--fold-sequence", type=str, default=None,
                   help="逗号分隔的折叠顺序，如 'back,left,right,front,lid'；"
                        "默认依次折叠所有面板")
    p.add_argument("--answer", type=int, default=None,
                   help="提交的答案（0-indexed）；None 表示不评分，仅渲染")
    p.add_argument("--rt-subframes", type=int, default=4, help="Replicator rt_subframes")
    return p.parse_args()


ARGS = _parse_args()
simulation_app = SimulationApp({"headless": ARGS.headless})

# 在 SimulationApp 初始化后再导入 Isaac/USD 模块
import omni.usd
import omni.replicator.core as rep
from pxr import UsdGeom
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import VisualCuboid
from isaacsim.core.api.materials.preview_surface import PreviewSurface
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.string import find_unique_string_name


# ---------------------------------------------------------------------------
# 展开网定义
# ---------------------------------------------------------------------------

# cross 形展开网（标准十字）：
#        [back]   grid (0, +1)
# [left] [base] [right]  grid (-1,0),(0,0),(+1,0)
#        [front]  grid (0, -1)
#        [lid]    grid (0, -2)
#
# parent=None 的面板为基底（不折叠）。
# fold_axis / fold_angle 描述绕折叠线旋转的参数。
CROSS_NET = {
    "base": {
        "grid_pos": (0, 0),
        "parent": None,
        "fold_axis": None,
        "fold_angle": None,
    },
    "back": {
        "grid_pos": (0, 1),
        "parent": "base",
        "fold_axis": "x",
        "fold_angle": 90,          # +90° 绕 +y 边竖起
    },
    "left": {
        "grid_pos": (-1, 0),
        "parent": "base",
        "fold_axis": "y",
        "fold_angle": 90,          # +90° 绕 -x 边竖起
    },
    "right": {
        "grid_pos": (1, 0),
        "parent": "base",
        "fold_axis": "y",
        "fold_angle": -90,         # -90° 绕 +x 边竖起
    },
    "front": {
        "grid_pos": (0, -1),
        "parent": "base",
        "fold_axis": "x",
        "fold_angle": -90,         # -90° 绕 -y 边竖起
    },
    "lid": {
        "grid_pos": (0, -2),
        "parent": "front",
        "fold_axis": "x",
        "fold_angle": -90,         # 跟随 front 折起后再折合
    },
}

# 每个面板的颜色（RGB 0–1）
PANEL_COLORS = {
    "base":  (0.95, 0.25, 0.25),   # 红 → 底面
    "back":  (0.25, 0.95, 0.25),   # 绿 → 后面
    "left":  (0.25, 0.35, 0.95),   # 蓝 → 左面
    "right": (0.95, 0.85, 0.25),   # 黄 → 右面
    "front": (0.80, 0.25, 0.95),   # 紫 → 前面
    "lid":   (0.25, 0.95, 0.90),   # 青 → 顶面
}

# 展开网完全折叠后，每个面板对应立方体的哪个面
NET_TO_CUBE_FACE = {
    "base":  "-z",   # 底面
    "back":  "+y",   # 后面
    "left":  "-x",   # 左面
    "right": "+x",   # 右面
    "front": "-y",   # 前面
    "lid":   "+z",   # 顶面
}

# 折叠顺序约束：必须先折父节点（lid 依赖 front）
# 直接连接 base 的面板可以任意顺序折叠
FOLD_REQUIRES = {
    "lid": "front",  # lid 必须在 front 之后折叠
}

ALL_FOLDABLE = ["back", "left", "right", "front", "lid"]


# ---------------------------------------------------------------------------
# 数学工具
# ---------------------------------------------------------------------------

def _rot_matrix(axis: str, angle_degrees: float) -> np.ndarray:
    a = math.radians(angle_degrees)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    raise ValueError(f"未知轴: {axis}")


def _quat_from_axis_angle(axis: str, angle_degrees: float) -> np.ndarray:
    a = math.radians(angle_degrees) * 0.5
    s, c = math.sin(a), math.cos(a)
    if axis == "x":
        return np.array([c, s, 0.0, 0.0], dtype=np.float64)
    if axis == "y":
        return np.array([c, 0.0, s, 0.0], dtype=np.float64)
    if axis == "z":
        return np.array([c, 0.0, 0.0, s], dtype=np.float64)
    raise ValueError(f"未知轴: {axis}")


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def _rotate_point(point: np.ndarray, axis: str, angle_degrees: float,
                  center: np.ndarray) -> np.ndarray:
    R = _rot_matrix(axis, angle_degrees)
    return center + R @ (point - center)


def _rotate_panel(panel_obj, axis: str, angle_degrees: float,
                  center: np.ndarray) -> None:
    """就地旋转一个 VisualCuboid 对象。"""
    pos, orient = panel_obj.get_world_pose()
    pos_np = pos.cpu().numpy() if hasattr(pos, "cpu") else np.array(pos, dtype=np.float64)
    q_np = orient.cpu().numpy() if hasattr(orient, "cpu") else np.array(orient, dtype=np.float64)

    new_pos = _rotate_point(np.array(pos_np, dtype=np.float64), axis, angle_degrees, center)
    dq = _quat_from_axis_angle(axis, angle_degrees)
    new_q = _quat_multiply(dq, q_np)
    panel_obj.set_world_pose(position=new_pos, orientation=new_q)


# ---------------------------------------------------------------------------
# 折叠引擎
# ---------------------------------------------------------------------------

def _get_subtree(panel_name: str, net_def: dict) -> list:
    """返回以 panel_name 为根的子树（含自身）。"""
    result = [panel_name]
    for name, p in net_def.items():
        if p["parent"] == panel_name:
            result.extend(_get_subtree(name, net_def))
    return result


def _get_non_root_ancestor_chain(panel_name: str, net_def: dict) -> list:
    """
    返回 panel_name 的所有非根祖先，从最老（靠近根）到最新（panel 的父节点）。
    用于计算折叠轴在世界空间中的实际位置。
    """
    chain = []
    current = net_def[panel_name]["parent"]
    while current is not None and net_def[current]["parent"] is not None:
        chain.append(current)
        current = net_def[current]["parent"]
    chain.reverse()
    return chain


def compute_fold_pivot(panel_name: str, net_def: dict,
                       fold_history: dict, cube_size: float, z0: float) -> np.ndarray:
    """
    计算 panel_name 的折叠轴在世界空间中的位置（轴线上的一个点）。

    算法：
      1. 在展开图中计算 panel 与其父面板的共享边中心（初始平面位置）。
      2. 依次应用所有已折叠的祖先的旋转，将该点变换到当前世界坐标系。
    """
    panel = net_def[panel_name]
    parent_name = panel["parent"]
    assert parent_name is not None, f"base 面板不可折叠: {panel_name}"

    # 父面板和当前面板的网格坐标
    pgx, pgy = net_def[parent_name]["grid_pos"]
    cgx, cgy = panel["grid_pos"]
    dx = cgx - pgx   # ±1
    dy = cgy - pgy   # ±1

    # 共享边中心在初始展开图中的坐标
    edge_x = (pgx + 0.5 * dx) * cube_size
    edge_y = (pgy + 0.5 * dy) * cube_size
    pivot = np.array([edge_x, edge_y, z0], dtype=np.float64)

    # 通过所有已折叠祖先的旋转来变换这个点
    for anc_name in _get_non_root_ancestor_chain(panel_name, net_def):
        if fold_history.get(anc_name) is not None:
            anc_pivot = fold_history[anc_name]["pivot"]
            anc = net_def[anc_name]
            pivot = _rotate_point(pivot, anc["fold_axis"], anc["fold_angle"], anc_pivot)

    return pivot


def validate_fold(panel_name: str, fold_history: dict) -> tuple:
    """
    检查是否可以折叠该面板。
    返回 (ok: bool, reason: str)。
    """
    if panel_name not in ALL_FOLDABLE:
        return False, f"'{panel_name}' 不是可折叠面板（可选：{ALL_FOLDABLE}）"
    if fold_history.get(panel_name) is not None:
        return False, f"'{panel_name}' 已经折叠过"
    required = FOLD_REQUIRES.get(panel_name)
    if required and fold_history.get(required) is None:
        return False, f"折叠 '{panel_name}' 之前必须先折叠 '{required}'"
    return True, ""


def fold_panel(panel_name: str, faces: dict, net_def: dict,
               fold_history: dict, cube_size: float, z0: float) -> str:
    """
    折叠一个面板（及其所有子面板）。

    Args:
        panel_name: 要折叠的面板名称
        faces: {name: VisualCuboid} 字典
        net_def: 展开网定义
        fold_history: {name: {"pivot": np.ndarray}} 或 None，记录已折叠状态
        cube_size: 面板边长
        z0: 初始平面高度

    Returns:
        状态字符串
    """
    ok, reason = validate_fold(panel_name, fold_history)
    if not ok:
        return f"[折叠失败] {reason}"

    panel = net_def[panel_name]
    axis = panel["fold_axis"]
    angle = panel["fold_angle"]

    # 计算折叠轴在世界空间中的位置
    pivot = compute_fold_pivot(panel_name, net_def, fold_history, cube_size, z0)

    # 折叠该面板及其所有子面板（递归子树）
    subtree = _get_subtree(panel_name, net_def)
    for name in subtree:
        _rotate_panel(faces[name], axis, angle, pivot)

    # 记录折叠历史
    fold_history[panel_name] = {"pivot": pivot.copy()}

    return f"[OK] 已折叠 '{panel_name}'（轴={axis}, 角度={angle}°）"


# ---------------------------------------------------------------------------
# 候选立方体
# ---------------------------------------------------------------------------

def _build_correct_face_colors() -> dict:
    """
    返回 {cube_face: color} 字典，表示展开网完全折叠后各面的颜色。
    cube_face ∈ {'+x', '-x', '+y', '-y', '+z', '-z'}
    """
    return {
        NET_TO_CUBE_FACE[panel]: PANEL_COLORS[panel]
        for panel in PANEL_COLORS
    }


def _scramble_colors(correct_colors: dict, rng: random.Random) -> dict:
    """生成一个与 correct_colors 不同的颜色排列。"""
    faces = list(correct_colors.keys())
    colors = list(correct_colors.values())
    while True:
        scrambled = colors[:]
        rng.shuffle(scrambled)
        candidate = dict(zip(faces, scrambled))
        if candidate != correct_colors:
            return candidate


def _ensure_prim_free(prim_path: str) -> None:
    stage = omni.usd.get_context().get_stage()
    if stage and is_prim_path_valid(prim_path):
        stage.RemovePrim(prim_path)


def _make_material(color: tuple, roughness: float = 0.55) -> PreviewSurface:
    mat_path = find_unique_string_name(
        initial_name="/World/Looks/mat",
        is_unique_fn=lambda x: not is_prim_path_valid(x),
    )
    return PreviewSurface(
        prim_path=mat_path,
        color=np.array(color, dtype=np.float64),
        roughness=roughness,
    )


def _create_candidate_cube(world: World, face_colors: dict, center: np.ndarray,
                            cube_size: float, thickness: float,
                            label: str, panel_idx: int) -> list:
    """
    在世界坐标 center 处创建一个候选立方体，由 6 个薄面板组成。
    返回面板对象列表（供后续引用）。

    face_colors: {'+x'|'-x'|'+y'|'-y'|'+z'|'-z': (r,g,b)}
    label: 用于 prim_path 的唯一标识符
    """
    t = thickness
    s = cube_size
    half = s * 0.5

    # 每个立方体面的定义：(偏移量, scale_比例, 材质方向标识)
    face_specs = {
        "+x": (np.array([ half,    0,    0]),  np.array([t/s, 1.0, 1.0])),
        "-x": (np.array([-half,    0,    0]),  np.array([t/s, 1.0, 1.0])),
        "+y": (np.array([   0,  half,    0]),  np.array([1.0, t/s, 1.0])),
        "-y": (np.array([   0, -half,    0]),  np.array([1.0, t/s, 1.0])),
        "+z": (np.array([   0,     0,  half]), np.array([1.0, 1.0, t/s])),
        "-z": (np.array([   0,     0, -half]), np.array([1.0, 1.0, t/s])),
    }

    objs = []
    for face_key, (offset, scale) in face_specs.items():
        color = face_colors[face_key]
        mat = _make_material(color)
        prim_path = f"/World/Candidate{panel_idx}/{face_key.replace('+', 'P').replace('-', 'N')}"
        _ensure_prim_free(prim_path)
        pos = center + offset
        obj = world.scene.add(
            VisualCuboid(
                prim_path=prim_path,
                name=f"cand{panel_idx}_{label}_{face_key.replace('+','p').replace('-','n')}",
                position=pos,
                size=s,
                scale=scale,
                visual_material=mat,
            )
        )
        objs.append(obj)
    return objs


# ---------------------------------------------------------------------------
# 展开网场景创建
# ---------------------------------------------------------------------------

def create_net_panels(world: World, net_def: dict, colors: dict,
                      cube_size: float, thickness: float, z0: float) -> dict:
    """
    在场景中创建展开网的 6 个面板，返回 {name: VisualCuboid}。
    """
    t = thickness
    s = cube_size
    faces = {}
    for name, panel in net_def.items():
        gx, gy = panel["grid_pos"]
        prim_path = f"/World/Net/{name.capitalize()}"
        _ensure_prim_free(prim_path)
        pos = np.array([gx * s, gy * s, z0], dtype=np.float64)
        mat = _make_material(colors[name])
        obj = world.scene.add(
            VisualCuboid(
                prim_path=prim_path,
                name=f"net_{name}",
                position=pos,
                size=s,
                scale=np.array([1.0, 1.0, t / s], dtype=np.float64),
                visual_material=mat,
            )
        )
        faces[name] = obj
    return faces


# ---------------------------------------------------------------------------
# 相机和光源
# ---------------------------------------------------------------------------

def setup_cameras_and_lights(look_at: tuple):
    """
    创建 3 个等间隔相机和多个光源，返回 RGB annotator 列表。
    """
    r_xy = 5.5
    z_cam = 4.5
    azimuths = [math.pi / 6, math.pi / 6 + 2 * math.pi / 3, math.pi / 6 + 4 * math.pi / 3]
    cam_positions = [(r_xy * math.cos(a), r_xy * math.sin(a), z_cam) for a in azimuths]

    cams = [rep.create.camera(position=pos, look_at=look_at) for pos in cam_positions]
    rps = [rep.create.render_product(cam, (768, 768)) for cam in cams]
    annots = [rep.AnnotatorRegistry.get_annotator("rgb") for _ in range(len(cams))]
    for i, ann in enumerate(annots):
        ann.attach(rps[i])

    light_specs = [
        ((5, 5, 6),   600, (1.0, 1.0, 1.0)),
        ((-4, 3, 4),  250, (1.0, 1.0, 1.0)),
        ((-3, -3, 3), 200, (1.0, 1.0, 1.0)),
        ((0, 0, 7),   150, (1.0, 1.0, 1.0)),
        ((4, -3, 4),  200, (1.0, 1.0, 1.0)),
    ]
    for pos, intensity, color in light_specs:
        rep.create.light(position=pos, intensity=intensity, color=color)

    return annots


# ---------------------------------------------------------------------------
# 渲染工具
# ---------------------------------------------------------------------------

def step_and_render(world: World, rgb_annots: list, out_dir: str,
                    rt_subframes: int = 4, settle_steps: int = 30) -> None:
    """推进仿真若干帧后渲染并将图像存入 out_dir。"""
    for _ in range(settle_steps):
        world.step(render=False)
        simulation_app.update()
    rep.orchestrator.step(rt_subframes=rt_subframes)
    os.makedirs(out_dir, exist_ok=True)
    for v, ann in enumerate(rgb_annots):
        data = ann.get_data()
        if hasattr(data, "cpu"):
            data = data.cpu().numpy()
        elif not isinstance(data, np.ndarray):
            data = np.array(data)
        Image.fromarray(data).save(os.path.join(out_dir, f"view{v}.png"))


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    out_root = os.path.abspath(ARGS.out_dir)
    os.makedirs(out_root, exist_ok=True)

    rng = random.Random(ARGS.seed)
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)

    # ---- 创建世界 ----
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    world.reset()

    s = ARGS.cube_size
    t = ARGS.thickness
    z0 = 0.01 + 0.5 * t   # 初始平面高度（面板中心 z 坐标）

    # ---- 创建 USD Xform 作为展开网根节点 ----
    stage = omni.usd.get_context().get_stage()
    if stage:
        for prim_root in ["/World/Net", "/World/Candidates"]:
            if not stage.GetPrimAtPath(prim_root):
                UsdGeom.Xform.Define(stage, prim_root)

    # ---- 创建展开网面板 ----
    faces = create_net_panels(world, CROSS_NET, PANEL_COLORS, s, t, z0)

    # ---- 生成候选立方体 ----
    correct_colors = _build_correct_face_colors()
    candidates_colors = [None] * ARGS.num_candidates
    correct_idx = rng.randint(0, ARGS.num_candidates - 1)
    for i in range(ARGS.num_candidates):
        if i == correct_idx:
            candidates_colors[i] = correct_colors
        else:
            candidates_colors[i] = _scramble_colors(correct_colors, rng)

    # 候选立方体排列在展开网右侧，x 方向偏移
    # 展开网宽度约 3*s（-s~+s）；从 x = 2.5*s 开始摆放
    cand_x_start = 3.0 * s
    cand_x_gap = 1.8 * s
    cand_z_center = 0.5 * s    # 候选立方体中心 z（立方体高度 = s）

    for i, colors in enumerate(candidates_colors):
        cand_center = np.array([cand_x_start + i * cand_x_gap, 0.0, cand_z_center])
        _create_candidate_cube(world, colors, cand_center, s, t,
                               label=str(i), panel_idx=i)

    # ---- 相机和光源 ----
    # 看向展开网中心（约 x=0, y=0, z=0.5*s）
    look_at = (0.0, -0.5 * s, 0.5 * s)
    rgb_annots = setup_cameras_and_lights(look_at=look_at)
    rep.orchestrator.preview()

    # ---- 确定折叠顺序 ----
    if ARGS.fold_sequence:
        fold_sequence = [p.strip() for p in ARGS.fold_sequence.split(",") if p.strip()]
    else:
        # 默认顺序：先折直接连 base 的四面，最后折 lid
        fold_sequence = ["back", "left", "right", "front", "lid"]

    # ---- 渲染初始展开图 ----
    print("渲染初始展开图...")
    step_and_render(world, rgb_annots,
                    os.path.join(out_root, "step00_net"),
                    ARGS.rt_subframes, settle_steps=80)
    print(f"  已保存: {out_root}/step00_net/view*.png")

    # ---- 逐步折叠并渲染 ----
    fold_history = {name: None for name in CROSS_NET}
    actions_log = []

    for step_idx, panel_name in enumerate(fold_sequence, start=1):
        print(f"\n执行 fold_panel('{panel_name}')...")
        result = fold_panel(panel_name, faces, CROSS_NET, fold_history, s, z0)
        print(f"  {result}")
        actions_log.append({"step": step_idx, "action": "fold_panel",
                             "panel": panel_name, "result": result})

        step_dir = os.path.join(out_root, f"step{step_idx:02d}_fold_{panel_name}")
        step_and_render(world, rgb_annots, step_dir, ARGS.rt_subframes)
        print(f"  已保存: {step_dir}/view*.png")

    # ---- 渲染最终状态（含候选立方体） ----
    print("\n渲染最终状态（含候选立方体）...")
    step_and_render(world, rgb_annots,
                    os.path.join(out_root, f"step{len(fold_sequence)+1:02d}_final"),
                    ARGS.rt_subframes)

    # ---- 评分 ----
    score = None
    if ARGS.answer is not None:
        is_correct = (ARGS.answer == correct_idx)
        score = 1 if is_correct else 0
        verdict = "正确" if is_correct else "错误"
        print(f"\nsubmit_answer({ARGS.answer}) → {verdict}"
              f"（正确答案: {correct_idx}）")
    else:
        print(f"\n（未提交答案；正确答案: {correct_idx}）")

    # ---- 保存元数据 ----
    metadata = {
        "task": "T2_mental_folding",
        "variant": "A",
        "net_layout": "cross",
        "cube_size": s,
        "thickness": t,
        "seed": ARGS.seed,
        "panel_colors": PANEL_COLORS,
        "net_to_cube_face": NET_TO_CUBE_FACE,
        "correct_candidate_idx": correct_idx,
        "num_candidates": ARGS.num_candidates,
        "candidates_colors": [
            {k: list(v) for k, v in c.items()} for c in candidates_colors
        ],
        "fold_sequence": fold_sequence,
        "actions_log": actions_log,
        "submitted_answer": ARGS.answer,
        "score": score,
    }
    meta_path = os.path.join(out_root, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"\n元数据已保存: {meta_path}")
    print(f"所有图像保存在: {out_root}")

    rep.orchestrator.wait_until_complete()
    simulation_app.close()


if __name__ == "__main__":
    main()
