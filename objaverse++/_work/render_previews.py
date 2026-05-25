"""Render preview thumbnails for objaverse++ USDs (one PNG per object).

V2: uses omni.replicator.core BasicWriter + orchestrator.step() — the canonical
pattern.  Renders one frame per object, captures via writer (saves rgb).
"""
from __future__ import annotations
import argparse, os, sys, time, glob, json, shutil

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--new-dir", default="/home/user/isaacsim/SpatialGym/objaverse++/_work/staging")
parser.add_argument("--existing-dir", default="/home/user/isaacsim/SpatialGym/SpatialGym_IsaacLab/assets/data/figural/objaverse++")
parser.add_argument("--out-dir", default="/home/user/isaacsim/SpatialGym/objaverse++/_work/previews")
parser.add_argument("--eye", type=float, nargs=3, default=[1.6, -1.6, 1.3])
parser.add_argument("--lookat", type=float, nargs=3, default=[0.0, 0.0, 0.1])
parser.add_argument("--width", type=int, default=800)
parser.add_argument("--height", type=int, default=600)
parser.add_argument("--limit", type=int, default=0, help="0=all")
ARGS = parser.parse_args()

sim = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import numpy as np
import omni.usd
import omni.replicator.core as rep
import omni.kit.app
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

os.makedirs(ARGS.out_dir, exist_ok=True)

# Build base scene once
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")

# Ground (dark matte plane)
ground = UsdGeom.Mesh.Define(stage, "/World/ground")
sz = 5.0
ground.CreatePointsAttr([(-sz, -sz, 0), (sz, -sz, 0), (sz, sz, 0), (-sz, sz, 0)])
ground.CreateFaceVertexCountsAttr([4])
ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
ground.CreateExtentAttr([(-sz, -sz, 0), (sz, sz, 0)])
mat = UsdShade.Material.Define(stage, "/World/Looks/GroundMat")
sh = UsdShade.Shader.Define(stage, "/World/Looks/GroundMat/Shader")
sh.CreateIdAttr("UsdPreviewSurface")
sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.10, 0.10, 0.12))
sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI(ground.GetPrim()).Bind(mat)
UsdGeom.Xformable(ground.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.81))

# Lights
dome = UsdLux.DomeLight.Define(stage, "/World/dome")
dome.CreateIntensityAttr(800.0); dome.CreateColorAttr((0.9, 0.92, 1.0))
key = UsdLux.DistantLight.Define(stage, "/World/key")
key.CreateIntensityAttr(2500.0); key.CreateColorAttr((1.0, 0.97, 0.9)); key.CreateAngleAttr(2.5)
UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-60.0, 30.0, 0.0))

# Camera (Replicator camera)
camera = rep.create.camera(position=ARGS.eye, look_at=ARGS.lookat, focal_length=35.0)
render_product = rep.create.render_product(camera, (ARGS.width, ARGS.height))

# Writer
writer = rep.WriterRegistry.get("BasicWriter")
writer.initialize(output_dir=ARGS.out_dir, rgb=True)
writer.attach([render_product])

# Target xform (we will swap the reference per object)
UsdGeom.Xform.Define(stage, "/World/Target")

app = omni.kit.app.get_app()
for _ in range(20): app.update()
rep.orchestrator.step(rt_subframes=4)
for _ in range(5): app.update()
import glob as _g
for p in _g.glob(ARGS.out_dir + "/rgb_*.png"): import os; os.remove(p)


def list_to_render():
    out = []
    # Existing 49
    em_path = os.path.join(ARGS.existing_dir, "manifest.json")
    if os.path.isfile(em_path):
        for o in json.load(open(em_path))["objects"]:
            usd = os.path.join(ARGS.existing_dir, o["usd"])
            if os.path.isfile(usd):
                out.append(("existing_" + o["id"], usd, dict(o)))
    # New 100
    nm_path = os.path.join(ARGS.new_dir, "manifest.json")
    if os.path.isfile(nm_path):
        for o in json.load(open(nm_path))["objects"]:
            usd = os.path.join(ARGS.new_dir, o["usd"])
            if os.path.isfile(usd):
                out.append(("new_" + o["UID"], usd, dict(o)))
    return out


def swap_target(usd_path):
    # Remove old child if any
    target_prim = stage.GetPrimAtPath("/World/Target")
    for child in list(target_prim.GetChildren()):
        stage.RemovePrim(child.GetPath())
    # Add new
    mesh_prim = stage.DefinePrim("/World/Target/Mesh", "Xform")
    mesh_prim.GetReferences().AddReference(usd_path)


def rename_latest(out_dir, target_name):
    # BasicWriter writes rgb_XXXX.png; find newest and rename to target_name
    pngs = sorted(glob.glob(os.path.join(out_dir, "rgb_*.png")), key=os.path.getmtime)
    if not pngs:
        return False
    shutil.move(pngs[-1], os.path.join(out_dir, target_name))
    # Clean up any other rgb_*.png that piled up
    for p in glob.glob(os.path.join(out_dir, "rgb_*.png")):
        os.remove(p)
    return True


to_render = list_to_render()
if ARGS.limit:
    to_render = to_render[:ARGS.limit]
print("Rendering %d objects..." % len(to_render))
t0 = time.time()
manifest = []
n_ok = 0
for i, (slug, usd_path, meta) in enumerate(to_render):
    swap_target(usd_path)
    # Step a few frames + capture
    for _ in range(6): app.update()
    try:
        rep.orchestrator.step(rt_subframes=4)
    except Exception as e:
        print("[%d/%d] %s orchestrator.step exception: %s" % (i+1, len(to_render), slug, e))
    # Drain frame
    for _ in range(2): app.update()
    ok = rename_latest(ARGS.out_dir, slug + ".png")
    elapsed = time.time() - t0
    if not ok:
        print("[%d/%d] %s: render FAILED" % (i+1, len(to_render), slug))
        manifest.append({"slug": slug, "usd": usd_path, "ok": False, **meta})
        continue
    n_ok += 1
    if i < 3 or (i+1) % 20 == 0 or i == len(to_render)-1:
        print("[%d/%d] %s ok  elapsed=%.1fs" % (i+1, len(to_render), slug, elapsed))
    manifest.append({"slug": slug, "usd": usd_path, "ok": True, "png": slug+".png", **meta})

json.dump(manifest, open(os.path.join(ARGS.out_dir, "manifest.json"), "w"), indent=2)
print("Done: %d/%d ok in %.1fs.  Output: %s" % (n_ok, len(to_render), time.time()-t0, ARGS.out_dir))
sim.close()
