"""GLB → normalized USD (target_half=0.8) using wrapper-based bbox computation.

Strategy:
1. asset_converter writes raw USD with embedded textures
2. Create wrapper /Root with identity xform + reference to raw USD
3. Open wrapper, compute bbox of /Root in fully composed world space
4. Apply scale + translate so bbox center → (0,0,0) and max_extent → 2*target_half
5. Iterate (up to 2 passes) to converge
6. Verify: reject if center drift > 0.02 or max half-extent not in [0.4, 0.81]
"""
from __future__ import annotations
import argparse, asyncio, json, os, sys, time

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--target-half", type=float, default=0.8)
parser.add_argument("--out", type=str, default="/home/user/isaacsim/SpatialGym/objaverse++/_work/staging")
parser.add_argument("--max-iter", type=int, default=2)
parser.add_argument("--center-tol", type=float, default=0.02)
parser.add_argument("--half-tol", type=float, default=0.02)  # max half-extent within [target_half - tol, target_half + tol]
ARGS = parser.parse_args()

sim = SimulationApp({"headless": True})

import numpy as np
import omni.kit.asset_converter as ac
from pxr import Gf, Sdf, Usd, UsdGeom


def convert_glb(glb: str, raw_usd: str) -> bool:
    async def _run():
        mgr = ac.get_instance()
        ctx = ac.AssetConverterContext()
        ctx.embed_textures = True
        ctx.ignore_animations = True
        task = mgr.create_converter_task(glb, raw_usd, lambda s, t: None, ctx)
        return await task.wait_until_finished()
    return asyncio.get_event_loop().run_until_complete(_run())


def _read_bbox(stage_path: str):
    s = Usd.Stage.Open(stage_path)
    dp = s.GetDefaultPrim()
    if not dp:
        kids = list(s.GetPseudoRoot().GetChildren())
        if not kids: return None
        dp = kids[0]
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    b = bc.ComputeWorldBound(dp).GetBox()
    mn = np.array([b.GetMin()[i] for i in range(3)], dtype=np.float64)
    mx = np.array([b.GetMax()[i] for i in range(3)], dtype=np.float64)
    if np.any(np.isnan(mn)) or np.any(np.isnan(mx)) or mx[0] < mn[0]:
        return None
    return mn, mx


def _find_default_prim_path(raw_usd: str) -> str | None:
    s = Usd.Stage.Open(raw_usd)
    if s is None: return None
    dp = s.GetDefaultPrim()
    if dp and dp.IsValid():
        return str(dp.GetPath())
    kids = list(s.GetPseudoRoot().GetChildren())
    if not kids: return None
    return str(kids[0].GetPath())


def normalize(raw_usd: str, dst_usd: str, target_half: float, max_iter: int) -> tuple[bool, dict]:
    dprim_path = _find_default_prim_path(raw_usd)
    if dprim_path is None:
        return False, {"err": "no default prim in raw"}

    # Build wrapper once with identity xform; we will mutate translate+scale across iterations
    if os.path.exists(dst_usd):
        os.remove(dst_usd)
    out = Usd.Stage.CreateNew(dst_usd)
    UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(out, 1.0)
    root = UsdGeom.Xform.Define(out, "/Root")
    translate_op = root.AddTranslateOp()
    scale_op = root.AddScaleOp()
    translate_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))
    scale_op.Set(Gf.Vec3f(1.0, 1.0, 1.0))
    mesh_prim = out.DefinePrim("/Root/Mesh")
    rel_raw = os.path.relpath(raw_usd, os.path.dirname(dst_usd))
    mesh_prim.GetReferences().AddReference(rel_raw, Sdf.Path(dprim_path))
    out.SetDefaultPrim(root.GetPrim())
    out.Save()

    # Iterate: compute true bbox, adjust xform
    cur_scale = 1.0
    cur_translate = np.zeros(3)
    last_info = {}
    for it in range(max_iter + 1):
        bbox = _read_bbox(dst_usd)
        if bbox is None:
            return False, {"err": "bbox read failed at iter %d" % it}
        mn, mx = bbox
        ext = float(np.max(mx - mn))
        center = (mn + mx) * 0.5
        if ext < 1e-6:
            return False, {"err": "zero bbox"}

        # Are we within tolerance?
        max_half = ext / 2.0
        drift = float(np.max(np.abs(center)))
        last_info = {
            "iter": it,
            "max_half": max_half,
            "drift": drift,
            "center": center.tolist(),
            "scale": cur_scale,
        }
        if drift <= ARGS.center_tol and abs(max_half - target_half) <= ARGS.half_tol:
            break  # converged

        # Compute corrective xform that, when COMPOSED with current xform, hits target
        # current: applied scale=cur_scale, translate=cur_translate
        # Want bbox center = 0 and max_half = target_half
        # New scale factor: target_half / max_half
        # Apply on top of current: new_scale = cur_scale * (target_half/max_half)
        # For translate: we want world center = 0 after applying new_scale and new_translate
        #   curr_center is the world bbox center under (cur_scale, cur_translate)
        #   new world center = new_scale/cur_scale * (curr_center - cur_translate) + new_translate
        #                    = new_scale/cur_scale * curr_center - new_scale/cur_scale * cur_translate + new_translate
        # We want this to be 0:
        #   new_translate = -new_scale/cur_scale * (curr_center - cur_translate)
        ratio = target_half / max_half
        new_scale = cur_scale * ratio
        new_translate = -(ratio) * (center - cur_translate)
        cur_scale = float(new_scale)
        cur_translate = new_translate

        scale_op.Set(Gf.Vec3f(cur_scale, cur_scale, cur_scale))
        translate_op.Set(Gf.Vec3d(*cur_translate.tolist()))
        out.Save()

    # Final read
    bbox = _read_bbox(dst_usd)
    if bbox is None:
        return False, {"err": "final bbox failed", **last_info}
    mn, mx = bbox
    ext = float(np.max(mx - mn))
    center = (mn + mx) * 0.5
    half = ext / 2.0
    drift = float(np.max(np.abs(center)))
    last_info = {
        "max_half": half,
        "drift": drift,
        "center": center.tolist(),
        "half_xyz": [(mx[0]-mn[0])/2, (mx[1]-mn[1])/2, (mx[2]-mn[2])/2],
    }
    if half > target_half + ARGS.half_tol or drift > ARGS.center_tol:
        return False, {"err": "did not converge", **last_info}
    return True, last_info


def main():
    work = "/home/user/isaacsim/SpatialGym/objaverse++/_work"
    sel = json.load(open(os.path.join(work, "selection.json")))
    glb_paths = json.load(open(os.path.join(work, "glb_paths.json")))
    out_dir = os.path.abspath(ARGS.out)
    raw_dir = os.path.join(out_dir, "_raw")
    os.makedirs(raw_dir, exist_ok=True)

    new_items = sel["new_selected"]
    print("Converting %d GLBs (target_half=%.2f, center_tol=%.3f, half_tol=%.3f)..." % (
        len(new_items), ARGS.target_half, ARGS.center_tol, ARGS.half_tol))

    manifest_objs = []
    fail_list = []
    t0 = time.time()
    for i, item in enumerate(new_items):
        uid = item["UID"]
        glb = glb_paths.get(uid)
        if not glb or not os.path.isfile(glb):
            print("[%d/%d] %s: glb missing" % (i+1, len(new_items), uid))
            fail_list.append({"UID": uid, "err": "glb missing"})
            continue
        raw_usd = os.path.join(raw_dir, uid + ".usd")
        dst_usd = os.path.join(out_dir, uid + ".usd")

        if not convert_glb(glb, raw_usd):
            print("[%d/%d] %s: convert failed" % (i+1, len(new_items), uid))
            fail_list.append({"UID": uid, "err": "convert"})
            continue

        ok, info = normalize(raw_usd, dst_usd, ARGS.target_half, ARGS.max_iter)
        if not ok:
            print("[%d/%d] %s: normalize failed (%s) half=%.3f drift=%.3f" % (
                i+1, len(new_items), uid[:8], info.get("err", "?"),
                info.get("max_half", -1), info.get("drift", -1)))
            fail_list.append({"UID": uid, "err": info.get("err", "?"), **info})
            # Keep raw for debug? No, clean up
            if os.path.exists(raw_usd): os.remove(raw_usd)
            if os.path.exists(dst_usd): os.remove(dst_usd)
            continue
        c = info["center"]
        h = info["half_xyz"]
        print("[%d/%d] %s ok  half_xyz=(%.2f,%.2f,%.2f) drift=%.4f" % (
            i+1, len(new_items), uid[:8], h[0], h[1], h[2], info["drift"]))
        manifest_objs.append({
            "UID": uid,
            "usd": uid + ".usd",
            "score": item["score"],
            "style": item["style"],
            "density": item["density"],
            "is_figure": item["is_figure"],
            "is_transparent": item["is_transparent"],
            "is_single_color": item["is_single_color"],
            "max_half": info["max_half"],
            "drift": info["drift"],
        })

    json.dump({"objects": manifest_objs, "failed": fail_list},
              open(os.path.join(out_dir, "manifest.json"), "w"), indent=2)
    elapsed = time.time() - t0
    print("\ndone in %.1fs: %d ok, %d failed" % (elapsed, len(manifest_objs), len(fail_list)))
    sim.close()


if __name__ == "__main__":
    main()
