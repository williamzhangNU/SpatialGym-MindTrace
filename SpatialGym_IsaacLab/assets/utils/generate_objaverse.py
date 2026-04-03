"""Generate Objaverse++ object USDs for mental rotation / perspective taking.

Reads select_object_results.json, picks pass=true entries, downloads GLBs via
objaverse API, converts to USD via omni.kit.asset_converter, normalizes meshes
into [-1,1]^3, and outputs individual USDs + manifest.json.

Usage (run from SpatialGym_IsaacLab/):
    # Process up to 50 passed objects, output to assets/data/objaverse++
    python assets/utils/generate_objaverse.py \
        --results ../../objaverse++/select_object_results.json \
        --output assets/data/objaverse++ \
        --count 50 --seed 42

    # Use already-normalized USDs from objaverse++ pipeline (skip download/convert)
    python assets/utils/generate_objaverse.py \
        --results ../../objaverse++/select_object_results.json \
        --normalized-usd-dir ../../objaverse++/normalized_usd \
        --output assets/data/objaverse++ \
        --count 50 --seed 42
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Lazy imports (omni/pxr require Isaac Sim runtime for convert path)
# ---------------------------------------------------------------------------

_simulation_app = None


def _ensure_sim_app():
    """Create SimulationApp lazily (only needed for GLB→USD conversion)."""
    global _simulation_app
    if _simulation_app is not None:
        return _simulation_app
    from isaacsim import SimulationApp
    _simulation_app = SimulationApp({"headless": True})
    return _simulation_app


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def load_passed_entries(
    results_json: str | Path,
    count: int | None = None,
    seed: int = 42,
) -> list[dict]:
    """Load pass=true entries from select_object_results.json, shuffled."""
    with open(results_json) as f:
        data = json.load(f)
    passed = [r for r in data["results"] if r.get("pass") is True]
    rng = random.Random(seed)
    rng.shuffle(passed)
    if count is not None:
        passed = passed[:count]
    return passed


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_glbs(
    image_ids: list[str],
    glb_dir: str | Path,
) -> dict[str, str]:
    """Download missing GLBs via objaverse API. Returns {image_id: local_path}."""
    try:
        import objaverse
    except ImportError:
        print("[ERROR] objaverse not installed. Run: pip install objaverse")
        return {}

    glb_dir = Path(glb_dir)
    glb_dir.mkdir(parents=True, exist_ok=True)

    # Check which are already downloaded
    need_download = []
    result = {}
    for uid in image_ids:
        for ext in (".glb", ".usd", ".usda", ".usdc"):
            p = glb_dir / f"{uid}{ext}"
            if p.exists():
                result[uid] = str(p)
                break
        else:
            need_download.append(uid)

    if need_download:
        print(f"Downloading {len(need_download)} GLBs via objaverse API...")
        downloaded = objaverse.load_objects(uids=need_download, download_processes=4)
        for uid, local_path in downloaded.items():
            dest = glb_dir / os.path.basename(local_path)
            shutil.copy2(local_path, str(dest))
            result[uid] = str(dest)
            print(f"  Downloaded: {uid}")

    return result


# ---------------------------------------------------------------------------
# GLB → USD conversion
# ---------------------------------------------------------------------------

async def _convert_one(src: str, dst: str) -> bool:
    """Convert a single asset to USD via omni.kit.asset_converter."""
    import omni.kit.asset_converter as ac
    mgr = ac.get_instance()
    ctx = ac.AssetConverterContext()
    ctx.embed_textures = True
    ctx.ignore_animations = True
    task = mgr.create_converter_task(src, dst, lambda s, t: None, ctx)
    success = await task.wait_until_finished()
    if not success:
        print(f"  [WARN] Conversion failed: {task.get_error_message()}")
    return success


def convert_glbs_to_usd(
    glb_paths: dict[str, str],
    usd_dir: str | Path,
) -> dict[str, str]:
    """Convert GLBs to USD. Returns {image_id: usd_path}."""
    _ensure_sim_app()
    usd_dir = Path(usd_dir)
    usd_dir.mkdir(parents=True, exist_ok=True)

    result = {}
    pairs = []
    for uid, glb_path in glb_paths.items():
        usd_path = usd_dir / f"{uid}.usda"
        if usd_path.exists():
            result[uid] = str(usd_path)
        else:
            pairs.append((uid, glb_path, str(usd_path)))

    if pairs:
        print(f"Converting {len(pairs)} GLBs to USD...")

        async def _run():
            for uid, src, dst in pairs:
                ok = await _convert_one(src, dst)
                if ok:
                    result[uid] = dst
                    print(f"  Converted: {uid}")

        loop = asyncio.get_event_loop()
        loop.run_until_complete(_run())

    return result


# ---------------------------------------------------------------------------
# Normalization (pure pxr, no omni runtime needed for already-converted USDs)
# ---------------------------------------------------------------------------

def _import_pxr():
    """Import pxr, initializing USD plugins if needed."""
    try:
        from pxr import Gf, Usd, UsdGeom  # noqa: F811
        return Gf, Usd, UsdGeom
    except ImportError:
        # In Isaac Sim pip env, pxr may need plugin registration
        try:
            import isaacsim.core.utils  # triggers pxr plugin init
            from pxr import Gf, Usd, UsdGeom
            return Gf, Usd, UsdGeom
        except Exception:
            pass
        # Fallback: try SimulationApp
        _ensure_sim_app()
        from pxr import Gf, Usd, UsdGeom
        return Gf, Usd, UsdGeom


def normalize_usd(src_usd: str, dst_usd: str) -> bool:
    """Normalize a USD so its geometry fits in [-1,1]^3, centered at origin.

    Reads the source USD, computes the bounding box, applies uniform scale and
    translation to the default prim, and saves to dst_usd.

    Returns True on success.
    """
    Gf, Usd, UsdGeom = _import_pxr()

    stage = Usd.Stage.Open(src_usd)
    if stage is None:
        print(f"  [WARN] Cannot open: {src_usd}")
        return False

    prim = stage.GetDefaultPrim()
    if not prim or not prim.IsValid():
        children = list(stage.GetPseudoRoot().GetChildren())
        if not children:
            print(f"  [WARN] No prims in: {src_usd}")
            return False
        prim = children[0]
        stage.SetDefaultPrim(prim)

    # Compute bounding box
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    bbox = bbox_cache.ComputeWorldBound(prim)
    box = bbox.GetBox()
    min_pt = np.array([box.GetMin()[i] for i in range(3)])
    max_pt = np.array([box.GetMax()[i] for i in range(3)])
    size = max_pt - min_pt
    max_extent = float(np.max(np.abs(size)))

    if max_extent <= 1e-6:
        print(f"  [WARN] Degenerate bbox for {src_usd}")
        return False

    uniform_scale = 2.0 / max_extent
    center = (min_pt + max_pt) * 0.5
    translation = -center * uniform_scale

    xform_api = UsdGeom.XformCommonAPI(prim)
    xform_api.SetTranslate(Gf.Vec3d(*translation.tolist()))
    xform_api.SetScale(Gf.Vec3f(uniform_scale, uniform_scale, uniform_scale))

    Path(dst_usd).parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(dst_usd)
    return True


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def generate(
    results_json: str | Path,
    output_dir: str | Path,
    count: int = 50,
    seed: int = 42,
    glb_cache_dir: str | Path | None = None,
    normalized_usd_dir: str | Path | None = None,
) -> None:
    """Full pipeline: select → download → convert → normalize → manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = load_passed_entries(results_json, count=count, seed=seed)
    print(f"Selected {len(entries)} pass=true entries")

    if not entries:
        print("No entries to process.")
        return

    image_ids = [e["image_id"] for e in entries]

    # --- Path 1: Use pre-normalized GLBs + convert to real USD ---
    if normalized_usd_dir is not None:
        normalized_usd_dir = Path(normalized_usd_dir)
        # Read USDA files to find source GLBs and normalization transforms
        src_dir = normalized_usd_dir.parent / "normalized_src"
        meta_dir = normalized_usd_dir.parent / "normalized_meta"

        # Collect valid entries (must have GLB source)
        valid = []
        for entry in entries:
            uid = entry["image_id"]
            glb = src_dir / f"{uid}.glb"
            meta = meta_dir / f"{uid}.json"
            if glb.exists() and meta.exists():
                valid.append((entry, str(glb), str(meta)))
            elif glb.exists():
                valid.append((entry, str(glb), None))
        print(f"Found {len(valid)} GLBs with sources in normalized_src/")

        if not valid:
            print("No valid GLBs found. Nothing to do.")
            return

        # Convert GLBs → USD via asset_converter, then apply normalization
        _ensure_sim_app()
        manifest_entries = _convert_and_normalize(valid, output_dir)
        _write_manifest(output_dir, manifest_entries)

        if _simulation_app is not None:
            _simulation_app.close()
        return

    # --- Path 2: Download + Convert + Normalize ---
    if glb_cache_dir is None:
        glb_cache_dir = Path(results_json).parent / "downloaded_glbs"

    # Download
    glb_paths = download_glbs(image_ids, glb_cache_dir)
    print(f"GLBs available: {len(glb_paths)}/{len(image_ids)}")

    # Convert
    tmp_usd_dir = output_dir / "_tmp_usd"
    usd_paths = convert_glbs_to_usd(glb_paths, tmp_usd_dir)
    print(f"USDs converted: {len(usd_paths)}/{len(glb_paths)}")

    # Normalize and copy
    manifest_entries = []
    idx = 0
    for entry in entries:
        uid = entry["image_id"]
        if uid not in usd_paths:
            continue
        dst = output_dir / f"sample{idx:04d}.usd"
        if normalize_usd(usd_paths[uid], str(dst)):
            manifest_entries.append({
                "id": dst.stem,
                "usd": dst.name,
                "objaverse_id": uid,
                "category": entry.get("category", "unknown"),
            })
            idx += 1
            print(f"  [{idx}] {uid} → {dst.name} ({entry.get('category', '?')})")

    # Clean up temp
    if tmp_usd_dir.exists():
        shutil.rmtree(tmp_usd_dir)

    _write_manifest(output_dir, manifest_entries)

    if _simulation_app is not None:
        _simulation_app.close()


def _convert_and_normalize(
    valid: list[tuple[dict, str, str | None]],
    output_dir: Path,
) -> list[dict]:
    """Convert GLBs to USD, apply normalization, save to output_dir.

    Args:
        valid: List of (entry_dict, glb_path, meta_json_path_or_None).
        output_dir: Target directory.

    Returns:
        Manifest entries.
    """
    import omni.kit.asset_converter as ac

    tmp_dir = output_dir / "_tmp_converted"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    idx = 0

    async def _convert_one_glb(src: str, dst: str) -> bool:
        mgr = ac.get_instance()
        ctx = ac.AssetConverterContext()
        ctx.embed_textures = True
        ctx.ignore_animations = True
        task = mgr.create_converter_task(src, dst, lambda s, t: None, ctx)
        return await task.wait_until_finished()

    async def _run_all():
        nonlocal idx
        for entry, glb_path, meta_path in valid:
            uid = entry["image_id"]
            tmp_usd = str(tmp_dir / f"{uid}.usd")

            # Convert GLB → USD
            if not os.path.exists(tmp_usd):
                ok = await _convert_one_glb(glb_path, tmp_usd)
                if not ok:
                    print(f"  [FAIL] Convert: {uid}")
                    continue

            # Apply normalization transform
            dst = output_dir / f"sample{idx:04d}.usd"
            if meta_path:
                _apply_normalization(tmp_usd, str(dst), meta_path)
            else:
                shutil.copy2(tmp_usd, str(dst))

            manifest_entries.append({
                "id": dst.stem,
                "usd": dst.name,
                "objaverse_id": uid,
                "category": entry.get("category", "unknown"),
            })
            idx += 1
            print(f"  [{idx}] {uid} → {dst.name} ({entry.get('category', '?')})")

    loop = asyncio.get_event_loop()
    loop.run_until_complete(_run_all())

    # Clean tmp
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return manifest_entries


def _apply_normalization(src_usd: str, dst_usd: str, meta_json: str) -> None:
    """Copy converted USD to dst and apply normalization xform in-place.

    Uses scale and translate from the meta JSON to center geometry at
    origin within [-1,1]^3.
    """
    from pxr import Gf, Usd, UsdGeom

    with open(meta_json) as f:
        meta = json.load(f)

    scale = meta["scale"]
    translate = meta["translate"]

    # Copy first, then modify in place
    shutil.copy2(src_usd, dst_usd)

    stage = Usd.Stage.Open(dst_usd)
    prim = stage.GetDefaultPrim()
    if not prim or not prim.IsValid():
        children = list(stage.GetPseudoRoot().GetChildren())
        if not children:
            return
        prim = children[0]
        stage.SetDefaultPrim(prim)

    # Extra shrink to fit typical SpatialGym scene (~0.4m radius like random_shapes)
    target_half = 0.4
    final_scale = scale * target_half
    final_translate = [t * target_half for t in translate]

    xform_api = UsdGeom.XformCommonAPI(prim)
    xform_api.SetTranslate(Gf.Vec3d(*final_translate))
    xform_api.SetScale(Gf.Vec3f(final_scale, final_scale, final_scale))

    stage.GetRootLayer().Export(dst_usd)


def _write_manifest(output_dir: Path, entries: list[dict]) -> None:
    """Write manifest.json to output_dir."""
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({"objects": entries}, f, indent=2)
    print(f"\nManifest: {manifest_path} ({len(entries)} objects)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Objaverse++ object USDs for SpatialGym tasks.",
    )
    parser.add_argument(
        "--results", "-r", type=Path, required=True,
        help="Path to select_object_results.json.",
    )
    parser.add_argument(
        "--output", "-o", type=Path, required=True,
        help="Output directory for normalized USDs + manifest.",
    )
    parser.add_argument(
        "--count", "-n", type=int, default=50,
        help="Max number of objects to process (default: 50).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for shuffling selection (default: 42).",
    )
    parser.add_argument(
        "--glb-cache-dir", type=Path, default=None,
        help="Directory to cache downloaded GLBs (default: <results_dir>/downloaded_glbs).",
    )
    parser.add_argument(
        "--normalized-usd-dir", type=Path, default=None,
        help="Use pre-normalized USDs from this dir (skip download/convert).",
    )
    args = parser.parse_args()

    generate(
        results_json=args.results.resolve(),
        output_dir=args.output.resolve(),
        count=args.count,
        seed=args.seed,
        glb_cache_dir=args.glb_cache_dir,
        normalized_usd_dir=args.normalized_usd_dir,
    )


if __name__ == "__main__":
    main()
