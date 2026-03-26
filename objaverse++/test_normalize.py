"""
测试脚本：验证 normalized USDA 的 xformOp 行为并验证 normalize 正确性。
用法: /home/user/isaacsim/python.sh objaverse++/test_normalize.py
"""
import os
import sys
import numpy as np
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

import omni.usd
from pxr import Usd, UsdGeom, Gf
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage

script_dir = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(script_dir, "normalized_src")
OUT_DIR = os.path.join(script_dir, "test_normalize_out")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_GLB = os.path.join(SRC_DIR, "0005f4b00efb40e2bedc767f36242f3a.glb")


def wait_for_stage(max_iters=2000):
    ctx = omni.usd.get_context()
    for _ in range(max_iters):
        _, _, pending = ctx.get_stage_loading_status()
        if pending == 0:
            return
        simulation_app.update()


def compute_bbox(prim_path):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise RuntimeError(f"prim not found: {prim_path}")
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    bbox = bbox_cache.ComputeWorldBound(prim)
    box = bbox.GetBox()
    mn = np.array([box.GetMin()[i] for i in range(3)])
    mx = np.array([box.GetMax()[i] for i in range(3)])
    return mn, mx


def print_bbox(label, mn, mx):
    center = (mn + mx) / 2
    size = mx - mn
    print(f"  [{label}] min={mn}, max={mx}")
    print(f"  [{label}] center={center}, size={size}, max_extent={np.max(np.abs(size)):.6f}")


# ============ 测试 1：查看当前错误的 normalized USDA ============
print("=" * 60)
print("测试 1：检查现有 normalized USDA 的 xformOpOrder")
print("=" * 60)
existing_usda = os.path.join(script_dir, "normalized_usd", "0005f4b00efb40e2bedc767f36242f3a.usda")
if os.path.isfile(existing_usda):
    st = Usd.Stage.Open(existing_usda)
    prim = st.GetPrimAtPath("/World/NormalizedObj")
    xformable = UsdGeom.Xformable(prim)
    ops = xformable.GetOrderedXformOps()
    order_attr = prim.GetAttribute("xformOpOrder")
    print(f"  xformOpOrder = {order_attr.Get()}")
    for op in ops:
        print(f"  op: {op.GetOpName()}, type={op.GetOpType()}, value={op.Get()}")

# ============ 测试 2：加载原始 GLB，计算 bbox ============
print("\n" + "=" * 60)
print("测试 2：加载原始 GLB 到 Isaac Sim，计算 bbox")
print("=" * 60)

my_world = World(stage_units_in_meters=1.0)
my_world.reset()

add_reference_to_stage(usd_path=TEST_GLB, prim_path="/World/RawTest")
wait_for_stage()

for _ in range(50):
    simulation_app.update()

mn_raw, mx_raw = compute_bbox("/World/RawTest")
print_bbox("raw GLB", mn_raw, mx_raw)
raw_center = (mn_raw + mx_raw) / 2
raw_size = mx_raw - mn_raw
max_extent = float(np.max(np.abs(raw_size)))
scale = 2.0 / max_extent
print(f"  uniform_scale = {scale}")
print(f"  bbox_center = {raw_center}")

# 清理
stage = omni.usd.get_context().get_stage()
stage.RemovePrim("/World/RawTest")
for _ in range(20):
    simulation_app.update()

# ============ 测试 3：用 4x4 矩阵生成 normalized USDA ============
print("\n" + "=" * 60)
print("测试 3：用 xformOp:transform (4x4 矩阵) 生成 normalized USDA")
print("=" * 60)

test_usda = os.path.join(OUT_DIR, "test_matrix.usda")
if os.path.isfile(test_usda):
    os.remove(test_usda)

new_stage = Usd.Stage.CreateNew(test_usda)
UsdGeom.SetStageUpAxis(new_stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(new_stage, 1.0)

world_xf = UsdGeom.Xform.Define(new_stage, "/World")
norm_xf = UsdGeom.Xform.Define(new_stage, "/World/NormalizedObj")
raw_prim = new_stage.DefinePrim("/World/NormalizedObj/RawObj", "Xform")
raw_prim.GetReferences().AddReference(TEST_GLB)

# 构造 4x4 变换矩阵: 先 scale 再 translate
# M = [[s,0,0,tx],[0,s,0,ty],[0,0,s,tz],[0,0,0,1]]
# 其中 translate = -scale * center
s = scale
tx, ty, tz = -s * raw_center[0], -s * raw_center[1], -s * raw_center[2]
mat = Gf.Matrix4d(
    s, 0, 0, 0,
    0, s, 0, 0,
    0, 0, s, 0,
    tx, ty, tz, 1,
)
xformable = UsdGeom.Xformable(norm_xf.GetPrim())
xformable.AddTransformOp().Set(mat)

new_stage.SetDefaultPrim(world_xf.GetPrim())
new_stage.Save()
print(f"  已保存: {test_usda}")

# 读回来检查
st2 = Usd.Stage.Open(test_usda)
prim2 = st2.GetPrimAtPath("/World/NormalizedObj")
xf2 = UsdGeom.Xformable(prim2)
ops2 = xf2.GetOrderedXformOps()
for op in ops2:
    print(f"  op: {op.GetOpName()}, value={op.Get()}")

# ============ 测试 4：加载 matrix USDA 到 Isaac Sim 验证 bbox ============
print("\n" + "=" * 60)
print("测试 4：加载 matrix normalized USDA，验证 bbox")
print("=" * 60)

add_reference_to_stage(usd_path=test_usda, prim_path="/World/NormTest")
wait_for_stage()

for _ in range(50):
    simulation_app.update()

mn_norm, mx_norm = compute_bbox("/World/NormTest")
print_bbox("normalized (matrix)", mn_norm, mx_norm)

norm_center = (mn_norm + mx_norm) / 2
norm_size = mx_norm - mn_norm
print(f"\n  >>> 中心偏移量 = {norm_center} (应接近 [0,0,0])")
print(f"  >>> 最大范围 = {np.max(np.abs(norm_size)):.6f} (应接近 2.0)")

center_ok = np.allclose(norm_center, 0, atol=0.05)
extent_ok = abs(np.max(np.abs(norm_size)) - 2.0) < 0.05
print(f"\n  中心正确: {'YES' if center_ok else 'NO'}")
print(f"  范围正确: {'YES' if extent_ok else 'NO'}")

# 清理
stage = omni.usd.get_context().get_stage()
stage.RemovePrim("/World/NormTest")

# ============ 测试 5：也测试下现有错误 USDA ============
if os.path.isfile(existing_usda):
    print("\n" + "=" * 60)
    print("测试 5：加载现有 (错误的) normalized USDA，验证 bbox")
    print("=" * 60)

    add_reference_to_stage(usd_path=existing_usda, prim_path="/World/OldNormTest")
    wait_for_stage()
    for _ in range(50):
        simulation_app.update()

    mn_old, mx_old = compute_bbox("/World/OldNormTest")
    print_bbox("old normalized", mn_old, mx_old)
    old_center = (mn_old + mx_old) / 2
    old_size = mx_old - mn_old
    print(f"  >>> 中心偏移量 = {old_center} (应接近 [0,0,0])")
    print(f"  >>> 最大范围 = {np.max(np.abs(old_size)):.6f} (应接近 2.0)")

print("\n测试完成。")
simulation_app.close()
