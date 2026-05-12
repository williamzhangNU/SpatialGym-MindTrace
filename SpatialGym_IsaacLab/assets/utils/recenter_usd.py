"""Recenter USD assets to satisfy SpatialGym conventions.

Bakes ``/Root``'s local-to-world transform into each direct Xformable child and
adds a translation that puts the world-space bbox centre at the origin, then
clears ``/Root``'s own xformOps so it becomes an identity Xform. This fixes
both `/Root has non-identity local-to-world transform` and `bbox centre offset
from origin` failures from ``inspect_usd.py``.

Use the ``spatial_gym`` conda env (has ``pxr`` / ``usd-core``), **not** Isaac
Sim — same env as ``inspect_usd.py``.

Usage:
    python assets/utils/recenter_usd.py path/to/asset.usd
    python assets/utils/recenter_usd.py path/to/dir/
    python assets/utils/recenter_usd.py path/to/dir/ --recursive --workers 8
    python assets/utils/recenter_usd.py path/to/dir/ --dry-run        # report only
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

_TOL_IDENTITY = 1e-6
_TOL_CENTER = 0.1


_XFORM_OP_ATTRS = (
    "xformOp:translate",
    "xformOp:scale",
    "xformOp:rotateX",
    "xformOp:rotateY",
    "xformOp:rotateZ",
    "xformOp:rotateXYZ",
    "xformOp:rotateXZY",
    "xformOp:rotateYXZ",
    "xformOp:rotateYZX",
    "xformOp:rotateZXY",
    "xformOp:rotateZYX",
    "xformOp:orient",
    "xformOp:transform",
)


@dataclass
class RecenterReport:
    path: Path
    status: str   # "ok" | "noop" | "skip" | "error"
    detail: str = ""


def _strip_xform_ops(prim: Usd.Prim) -> None:
    """Remove all xformOp:* attributes and clear xformOpOrder on ``prim``."""
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    for attr_name in _XFORM_OP_ATTRS:
        if prim.HasProperty(attr_name):
            prim.RemoveProperty(attr_name)


def _world_bbox(stage: Usd.Stage) -> Gf.Range3d:
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    return cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()


def recenter(usd_path: Path | str) -> RecenterReport:
    """Recenter one USD in-place. Returns a report of what was done."""
    p = Path(usd_path)
    try:
        stage = Usd.Stage.Open(str(p))
        if stage is None:
            return RecenterReport(p, "error", "Usd.Stage.Open returned None")
        root = stage.GetPrimAtPath("/Root")
        if not root.IsValid():
            return RecenterReport(p, "skip", "no /Root prim")
        if not root.IsA(UsdGeom.Xform):
            return RecenterReport(p, "skip", f"/Root is {root.GetTypeName()}, not Xform")

        rng = _world_bbox(stage)
        if rng.IsEmpty():
            return RecenterReport(p, "skip", "empty world bbox (degenerate / broken refs)")

        mn, mx = rng.GetMin(), rng.GetMax()
        c = Gf.Vec3d((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2)

        M_root = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        root_is_identity = Gf.IsClose(M_root, Gf.Matrix4d(1.0), _TOL_IDENTITY)
        center_ok = max(abs(c[0]), abs(c[1]), abs(c[2])) <= _TOL_CENTER

        if root_is_identity and center_ok:
            return RecenterReport(p, "noop", f"already centred (c={tuple(round(x,3) for x in c)})")

        # Bake M_root into each Xformable child and append Translate(-c).
        # New child local-to-world (under an identity /Root) = old_ltw_of_child * Translate(-c).
        # Since /Root becomes identity, new child local = new child ltw.
        T = Gf.Matrix4d(1.0)
        T.SetTranslate(Gf.Vec3d(-c[0], -c[1], -c[2]))

        for child in root.GetChildren():
            if not child.IsA(UsdGeom.Xformable):
                continue
            cx = UsdGeom.Xformable(child)
            old_ltw = cx.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            new_local = old_ltw * T

            _strip_xform_ops(child)
            op = cx.AddTransformOp()
            op.Set(new_local)

        _strip_xform_ops(root)

        # Verify
        rng2 = _world_bbox(stage)
        if rng2.IsEmpty():
            return RecenterReport(p, "error", "bbox empty after recenter")
        mn2, mx2 = rng2.GetMin(), rng2.GetMax()
        c2 = Gf.Vec3d((mn2[0] + mx2[0]) / 2, (mn2[1] + mx2[1]) / 2, (mn2[2] + mx2[2]) / 2)
        M_root_new = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        if not Gf.IsClose(M_root_new, Gf.Matrix4d(1.0), _TOL_IDENTITY):
            return RecenterReport(p, "error", "/Root still non-identity after strip")
        if max(abs(c2[0]), abs(c2[1]), abs(c2[2])) > _TOL_CENTER:
            return RecenterReport(p, "error", f"bbox still off-centre: {tuple(round(x,3) for x in c2)}")

        stage.GetRootLayer().Save()
        return RecenterReport(p, "ok", f"shifted by {tuple(round(-x,3) for x in c)}")

    except Exception as exc:  # noqa: BLE001
        return RecenterReport(p, "error", f"{type(exc).__name__}: {exc}")


def dry_run(usd_path: Path | str) -> RecenterReport:
    """Same as recenter() but do not save."""
    p = Path(usd_path)
    try:
        stage = Usd.Stage.Open(str(p))
        if stage is None:
            return RecenterReport(p, "error", "Usd.Stage.Open returned None")
        root = stage.GetPrimAtPath("/Root")
        if not root.IsValid():
            return RecenterReport(p, "skip", "no /Root prim")
        rng = _world_bbox(stage)
        if rng.IsEmpty():
            return RecenterReport(p, "skip", "empty world bbox")
        mn, mx = rng.GetMin(), rng.GetMax()
        c = Gf.Vec3d((mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2)
        M_root = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        root_id = Gf.IsClose(M_root, Gf.Matrix4d(1.0), _TOL_IDENTITY)
        center_ok = max(abs(c[0]), abs(c[1]), abs(c[2])) <= _TOL_CENTER
        if root_id and center_ok:
            return RecenterReport(p, "noop", f"already centred (c={tuple(round(x,3) for x in c)})")
        return RecenterReport(
            p, "ok",
            f"would shift by {tuple(round(-x,3) for x in c)}; root_identity={root_id} center_ok={center_ok}",
        )
    except Exception as exc:  # noqa: BLE001
        return RecenterReport(p, "error", f"{type(exc).__name__}: {exc}")


def _collect(target: Path, recursive: bool) -> list[Path]:
    if target.is_file():
        return [target]
    pat = "**/*.usd" if recursive else "*.usd"
    return sorted(target.glob(pat))


def _runner(args: tuple[str, bool]) -> RecenterReport:
    path, do_dry = args
    return dry_run(path) if do_dry else recenter(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target", type=Path, help="USD file or directory")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subdirs")
    ap.add_argument("--workers", type=int, default=1, help="Parallel workers (default 1)")
    ap.add_argument("--dry-run", action="store_true", help="Report changes without saving")
    ap.add_argument("--verbose", action="store_true", help="Print every file's result")
    args = ap.parse_args(argv)

    files = _collect(args.target, args.recursive)
    if not files:
        print(f"No USD files found under {args.target}", file=sys.stderr)
        return 2

    print(f"Processing {len(files)} USD file(s) (workers={args.workers}, dry_run={args.dry_run})")

    payload = [(str(p), args.dry_run) for p in files]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            results = list(pool.imap_unordered(_runner, payload))
    else:
        results = [_runner(x) for x in payload]

    counts = {"ok": 0, "noop": 0, "skip": 0, "error": 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
        if args.verbose or r.status in ("error", "skip"):
            print(f"  [{r.status:5s}] {r.path.name}: {r.detail}")

    print("")
    print(f"Summary: ok={counts['ok']}  noop={counts['noop']}  skip={counts['skip']}  error={counts['error']}")
    return 0 if counts["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
