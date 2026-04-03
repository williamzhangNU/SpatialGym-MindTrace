"""Generate normalized Objaverse++ USDs from GLB files.

Two-step process:
1. asset_converter: GLB → raw USD (embeds mesh + textures, no GLB references)
2. USD-level bbox normalization: compute bbox, wrap with /Root xform

Usage (run from SpatialGym_IsaacLab/):
    python assets/utils/generate_objaverse_glb.py \
        --results ../../objaverse++/select_object_results.json \
        --glb-dir ../../objaverse++/normalized_src \
        --output assets/data/objaverse++ \
        --count 50 --seed 42 --target-half 0.8
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shutil

from isaacsim import SimulationApp

parser = argparse.ArgumentParser(description="Convert Objaverse++ GLBs to normalized USDs")
parser.add_argument("--results", "-r", type=str, required=True)
parser.add_argument("--glb-dir", type=str, required=True)
parser.add_argument("--output", "-o", type=str, required=True)
parser.add_argument("--count", "-n", type=int, default=50)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--target-half", type=float, default=0.8)
ARGS = parser.parse_args()

simulation_app = SimulationApp({"headless": True})

import numpy as np
import omni.kit.asset_converter as ac
from pxr import Gf, Sdf, Usd, UsdGeom


def _convert_glb_to_raw_usd(glb_path: str, raw_usd_path: str) -> bool:
    """Convert GLB → USD via asset_converter (embeds mesh + textures)."""
    async def _run():
        mgr = ac.get_instance()
        ctx = ac.AssetConverterContext()
        ctx.embed_textures = True
        ctx.ignore_animations = True
        task = mgr.create_converter_task(glb_path, raw_usd_path, lambda s, t: None, ctx)
        return await task.wait_until_finished()
    return asyncio.get_event_loop().run_until_complete(_run())


def _normalize_usd(raw_usd: str, dst_usd: str, target_half: float) -> bool:
    """Create a normalized USD that wraps raw_usd under a /Root xform.

    Computes bbox from raw USD, then creates a new USD:
      /Root (translate + scale) → references raw USD's default prim
    """
    # Compute bbox
    stage = Usd.Stage.Open(raw_usd)
    if stage is None:
        return False
    dprim = stage.GetDefaultPrim()
    if not dprim or not dprim.IsValid():
        children = list(stage.GetPseudoRoot().GetChildren())
        if not children:
            return False
        dprim = children[0]

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    bbox = bbox_cache.ComputeWorldBound(dprim)
    box = bbox.GetBox()
    min_pt = np.array([box.GetMin()[i] for i in range(3)], dtype=np.float64)
    max_pt = np.array([box.GetMax()[i] for i in range(3)], dtype=np.float64)
    max_extent = float(np.max(max_pt - min_pt))

    if max_extent < 1e-6:
        return False

    scale = (2.0 * target_half) / max_extent
    center = (min_pt + max_pt) * 0.5
    translate = (-center * scale).tolist()

    # Create wrapper USD: /Root with xform → references raw USD
    out = Usd.Stage.CreateNew(dst_usd)
    UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(out, 1.0)

    root = UsdGeom.Xform.Define(out, "/Root")
    root.AddTranslateOp().Set(Gf.Vec3d(*translate))
    root.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))

    # Reference the raw USD under /Root/Mesh
    mesh_prim = out.DefinePrim("/Root/Mesh")
    # Use relative path so the USD is portable
    rel_raw = os.path.relpath(raw_usd, os.path.dirname(dst_usd))
    dprim_path = str(dprim.GetPath())
    mesh_prim.GetReferences().AddReference(rel_raw, Sdf.Path(dprim_path))

    out.SetDefaultPrim(root.GetPrim())
    out.Save()

    # Verify: reject if center drifts too far or extent is wrong
    v = Usd.Stage.Open(dst_usd)
    vp = v.GetDefaultPrim()
    vc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    vb = vc.ComputeWorldBound(vp).GetBox()
    vmn, vmx = vb.GetMin(), vb.GetMax()
    vcx = (vmn[0]+vmx[0])/2; vcy = (vmn[1]+vmx[1])/2; vcz = (vmn[2]+vmx[2])/2
    vext = max(vmx[0]-vmn[0], vmx[1]-vmn[1], vmx[2]-vmn[2])
    center_drift = max(abs(vcx), abs(vcy), abs(vcz))

    if vext < target_half * 0.5 or center_drift > target_half * 0.3:
        print(f"  [REJECT] center_drift={center_drift:.3f} extent={vext:.3f}")
        os.remove(dst_usd)
        return False

    return True


def _verify_bbox(usd_path: str) -> str:
    """Return bbox summary string."""
    stage = Usd.Stage.Open(usd_path)
    dp = stage.GetDefaultPrim()
    if not dp:
        return "NO DEFAULT PRIM"
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    box = bc.ComputeWorldBound(dp).GetBox()
    mn, mx = box.GetMin(), box.GetMax()
    cx = (mn[0]+mx[0])/2; cy = (mn[1]+mx[1])/2; cz = (mn[2]+mx[2])/2
    ext = max(mx[0]-mn[0], mx[1]-mn[1], mx[2]-mn[2])
    return f"center=({cx:.3f},{cy:.3f},{cz:.3f}) max_ext={ext:.3f}"


def main() -> None:
    glb_dir = os.path.abspath(ARGS.glb_dir)
    output_dir = os.path.abspath(ARGS.output)
    raw_dir = os.path.join(output_dir, "_raw")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    # Load existing manifest (incremental mode)
    manifest_path = os.path.join(output_dir, "manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        existing = manifest.get("objects", [])
    else:
        existing = []

    # Find objects that have GLB but no USD yet
    have_usd = {o["id"] for o in existing if os.path.isfile(os.path.join(output_dir, o["usd"]))}
    need_usd = [o for o in existing if o["id"] not in have_usd]

    print(f"Manifest: {len(existing)} objects, have USD: {len(have_usd)}, need USD: {len(need_usd)}")

    if not need_usd:
        print("All objects already have USDs. Nothing to do.")
        simulation_app.close()
        return

    # Limit to --count
    need_usd = need_usd[:ARGS.count]
    print(f"Processing {len(need_usd)} objects...")

    success_ids = set()
    for i, obj in enumerate(need_usd):
        sid = obj["id"]
        glb_path = os.path.join(output_dir, obj["glb"])
        if not os.path.isfile(glb_path):
            print(f"[{i}] {sid}: GLB not found, skip")
            continue

        raw_usd = os.path.join(raw_dir, f"{sid}.usd")
        dst_usd = os.path.join(output_dir, obj["usd"])
        print(f"[{i}] {sid} ({obj.get('category', '?')})")

        # Step 1: GLB → raw USD
        if not os.path.exists(raw_usd):
            ok = _convert_glb_to_raw_usd(glb_path, raw_usd)
            if not ok:
                print(f"  [FAIL] convert")
                continue

        # Step 2: Normalize
        if os.path.exists(dst_usd):
            os.remove(dst_usd)
        ok = _normalize_usd(raw_usd, dst_usd, ARGS.target_half)
        if not ok:
            print(f"  [FAIL] normalize")
            continue

        info = _verify_bbox(dst_usd)
        print(f"  {info}")
        success_ids.add(sid)

    # Remove objects that failed USD generation from manifest
    failed_ids = {o["id"] for o in need_usd} - success_ids
    if failed_ids:
        existing = [o for o in existing if o["id"] not in failed_ids]
        # Delete failed GLBs, USDs, and raw USDs
        for sid in failed_ids:
            for ext in (".glb", ".usd"):
                p = os.path.join(output_dir, sid + ext)
                if os.path.isfile(p):
                    os.remove(p)
            raw_p = os.path.join(raw_dir, f"{sid}.usd")
            if os.path.isfile(raw_p):
                os.remove(raw_p)
        print(f"Removed {len(failed_ids)} objects that failed USD generation")

    with open(manifest_path, "w") as f:
        json.dump({"objects": existing}, f, indent=2)
    have_usd_final = sum(1 for o in existing if os.path.isfile(os.path.join(output_dir, o["usd"])))
    print(f"\nManifest: {len(existing)} objects ({have_usd_final} with USD)")
    print(f"Note: _raw/ directory must be kept — normalized USDs reference it.")

    simulation_app.close()


if __name__ == "__main__":
    main()
