"""Render preview for each USD in multiple figural subdirs (dynamic camera fit).

Output:
  _work/figural_thumbs/<subdir>/<basename>.png
Then converts to .jpg + tarballs.
"""
import argparse, os, json, time, glob, shutil
from pathlib import Path

from isaacsim import SimulationApp

# Subdirs to render (label, glob pattern, max half-extent expected to size camera)
JOBS = [
    ("clevr_objects",        "assets/data/figural/clevr_objects/d*_sample*.usd"),
    ("random_shapes",        "assets/data/figural/random_shapes/d*_sample*.usd"),
    ("random_shapes_voxels", "assets/data/figural/random_shapes_voxels/d*_sample*.usd"),
    ("spatial_relation",     "assets/data/figural/spatial_relation/scene_*/*.usd"),
    ("mental_rotation_studio", "assets/data/figural/mental_rotation_studio/*.usd"),
]
ROOT = "/home/user/isaacsim/SpatialGym/SpatialGym_IsaacLab"
OUT = "/home/user/isaacsim/SpatialGym/objaverse++/_work/figural_thumbs"

sim = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import numpy as np
import omni.usd, omni.replicator.core as rep, omni.kit.app
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

# Build base scene
ctx = omni.usd.get_context(); ctx.new_stage()
st = ctx.get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, "/World")

# Ground
g = UsdGeom.Mesh.Define(st, "/World/ground"); sz = 10.0
g.CreatePointsAttr([(-sz,-sz,0),(sz,-sz,0),(sz,sz,0),(-sz,sz,0)])
g.CreateFaceVertexCountsAttr([4]); g.CreateFaceVertexIndicesAttr([0,1,2,3])
g.CreateExtentAttr([(-sz,-sz,0),(sz,sz,0)])
mat = UsdShade.Material.Define(st, "/World/Looks/G"); sh = UsdShade.Shader.Define(st, "/World/Looks/G/Shader")
sh.CreateIdAttr("UsdPreviewSurface"); sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.10, 0.10, 0.12))
sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI(g.GetPrim()).Bind(mat)
ground_xf = UsdGeom.Xformable(g.GetPrim()); ground_translate = ground_xf.AddTranslateOp()
ground_translate.Set(Gf.Vec3d(0, 0, -1.0))

dome = UsdLux.DomeLight.Define(st, "/World/dome"); dome.CreateIntensityAttr(800.0); dome.CreateColorAttr((0.9,0.92,1.0))
key = UsdLux.DistantLight.Define(st, "/World/key"); key.CreateIntensityAttr(2500.0); key.CreateColorAttr((1.0,0.97,0.9)); key.CreateAngleAttr(2.5)
UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-60.0, 30.0, 0.0))

# Camera (we'll move it per object)
camera = rep.create.camera(position=[3, -3, 2], look_at=[0, 0, 0], focal_length=35.0)
rp = rep.create.render_product(camera, (800, 600))
writer = rep.WriterRegistry.get("BasicWriter")
writer.initialize(output_dir=OUT + "/_tmp", rgb=True)
writer.attach([rp])

UsdGeom.Xform.Define(st, "/World/Target")

app = omni.kit.app.get_app()
for _ in range(20): app.update()
rep.orchestrator.step(rt_subframes=4)
for _ in range(5): app.update()
os.makedirs(OUT + "/_tmp", exist_ok=True)
for p in glob.glob(OUT + "/_tmp/rgb_*.png"): os.remove(p)


def estimate_bbox(usd_path):
    s = Usd.Stage.Open(usd_path)
    dp = s.GetDefaultPrim() or list(s.GetPseudoRoot().GetChildren())[0]
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default","render"])
    b = bc.ComputeWorldBound(dp).GetBox()
    mn = [b.GetMin()[i] for i in range(3)]; mx = [b.GetMax()[i] for i in range(3)]
    half = max((mx[i]-mn[i])/2 for i in range(3))
    cx, cy, cz = [(mn[i]+mx[i])/2 for i in range(3)]
    return half, (cx, cy, cz), (mn, mx)


def swap_target(usd_path):
    tprim = st.GetPrimAtPath("/World/Target")
    for c in list(tprim.GetChildren()): st.RemovePrim(c.GetPath())
    m = st.DefinePrim("/World/Target/Mesh", "Xform")
    m.GetReferences().AddReference(usd_path)


def set_camera_for_bbox(half_extent, center):
    # Position camera at distance ~ 2.5 * half_extent from origin, 3/4 view
    dist = max(1.5, 2.8 * half_extent)
    cam_prim = st.GetPrimAtPath(str(camera))
    cam_path = "/Replicator/Camera_Xform"
    # The replicator camera position is set internally; instead drive via stage transform
    # Easier: just always use a fixed-large camera position that handles up to 5m bbox
    pass


def rename_latest(out_dir, target_name):
    pngs = sorted(glob.glob(os.path.join(out_dir, "rgb_*.png")), key=os.path.getmtime)
    if not pngs: return False
    shutil.move(pngs[-1], os.path.join(out_dir, target_name))
    for p in glob.glob(os.path.join(out_dir, "rgb_*.png")): os.remove(p)
    return True


# For dynamic camera: we'll set camera position via the stage's camera prim
# Find replicator's camera prim (it's under /Replicator/...)
def set_cam(eye, target):
    # Find camera prims
    for prim in st.Traverse():
        if prim.GetTypeName() == "Camera":
            xf = UsdGeom.Xformable(prim)
            # Build look-at matrix
            eye_v = np.array(eye, dtype=np.float64)
            tgt_v = np.array(target, dtype=np.float64)
            fwd = tgt_v - eye_v; fwd /= np.linalg.norm(fwd)
            up_w = np.array([0,0,1.0])
            right = np.cross(fwd, up_w); right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            m = Gf.Matrix4d(
                right[0], right[1], right[2], 0,
                up[0], up[1], up[2], 0,
                -fwd[0], -fwd[1], -fwd[2], 0,
                eye_v[0], eye_v[1], eye_v[2], 1,
            )
            # Clear existing xform ops
            xf.ClearXformOpOrder()
            # Remove existing xform attrs
            for attr in list(prim.GetAttributes()):
                if attr.GetName().startswith("xformOp:"):
                    prim.RemoveProperty(attr.GetName())
            xf.AddTransformOp().Set(m)
            return True
    return False


total = 0
ok_count = 0
results = {}
t0 = time.time()
for label, pattern in JOBS:
    full_pattern = os.path.join(ROOT, pattern)
    files = sorted(glob.glob(full_pattern))
    print("\n=== %s: %d files ===" % (label, len(files)))
    label_dir = os.path.join(OUT, label)
    os.makedirs(label_dir, exist_ok=True)
    out_list = []
    for i, f in enumerate(files):
        total += 1
        try:
            half, center, _ = estimate_bbox(f)
        except Exception as e:
            print("  bbox fail %s: %s" % (os.path.basename(f), e))
            continue
        # Camera positioned 3/4 view, distance ~ 2.5 * extent + offset for off-center
        dist = max(2.0, 2.5 * half + np.linalg.norm(center))
        eye = (center[0] + dist * 0.6,
               center[1] - dist * 0.6,
               center[2] + dist * 0.5)
        target = center
        # Reposition ground below object
        ground_translate.Set(Gf.Vec3d(center[0], center[1], min(center[2] - half, -0.1)))
        swap_target(f)
        set_cam(eye, target)
        for _ in range(8): app.update()
        try:
            rep.orchestrator.step(rt_subframes=4)
        except Exception as e:
            print("  step ex:", e)
        for _ in range(3): app.update()
        # Use basename without _raw subdir collisions
        name = os.path.basename(f).replace(".usd", "")
        if "scene_" in f:
            # spatial_relation: encode scene number in name
            parts = f.split("/")
            scene = [x for x in parts if x.startswith("scene_")][0]
            name = scene + "_" + name
        out_png = name + ".png"
        if rename_latest(OUT + "/_tmp", out_png):
            shutil.move(os.path.join(OUT + "/_tmp", out_png), os.path.join(label_dir, out_png))
            ok_count += 1
            out_list.append({"file": os.path.relpath(f, ROOT), "png": out_png, "half": half, "center": list(center)})
            if (i + 1) % 10 == 0 or i == 0 or i == len(files)-1:
                print("  [%d/%d] %s ok" % (i+1, len(files), name))
        else:
            print("  [%d/%d] %s FAIL" % (i+1, len(files), name))
    results[label] = out_list

json.dump(results, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
shutil.rmtree(OUT + "/_tmp", ignore_errors=True)
print("\nDone: %d/%d ok in %.1fs" % (ok_count, total, time.time()-t0))
sim.close()
