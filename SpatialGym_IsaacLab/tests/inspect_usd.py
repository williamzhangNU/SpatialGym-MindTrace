"""Inspect USD assets against SpatialGym conventions.

Pure ``pxr`` (no Isaac Sim / AppLauncher needed). Three public checks:

- ``info(usd_path)`` — up-axis, metersPerUnit, world-space bbox.
- ``check_conventions(usd_path)`` — verifies the asset rules in
  ``assets/README.md`` (``/Root`` default Xform with identity transform; Z-up;
  metres; no embedded lights / cameras / rigid-body APIs; bbox centred near
  origin and within size bounds).
- ``check_voxel(usd_path)`` — extra invariants for voxel USDs authored by
  ``generate_asset.py voxelize`` (``/Root/VoxelInstancer`` PointInstancer,
  point cloud centred at origin and within ``[-0.5, 0.5]``, ``num_voxels`` /
  ``cube_size`` customData on ``/Root``).

Run from the asset-gen env (which has ``usd-core``), **not** Isaac Sim.

Usage:
    python tests/inspect_usd.py path/to/asset.usd
    python tests/inspect_usd.py path/to/dir/
    python tests/inspect_usd.py path/to/dir/ --check-voxel
    python tests/inspect_usd.py path/to/dir/ --recursive --workers 8
    python tests/inspect_usd.py path/to/dir/ --verbose          # full per-file detail
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

_TOL_IDENTITY = 1e-6
_TOL_METERS_PER_UNIT = 1e-6
_TOL_ASSET_CENTER = 0.1     # bbox centre offset (m) for general assets
_MAX_ASSET_SIZE = 5.0       # max axis extent (m)
_MIN_ASSET_SIZE = 1e-3      # degenerate threshold (m)
_TOL_VOXEL_CENTER = 0.05    # voxel point-cloud bbox centre offset
_TOL_VOXEL_RANGE = 0.55     # slack beyond [-0.5, 0.5]


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class UsdInfo:
    """Stage facts: up axis, units, world-space bbox."""

    up_axis: str
    meters_per_unit: float
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]

    @property
    def size(self) -> tuple[float, float, float]:
        return tuple(hi - lo for lo, hi in zip(self.bbox_min, self.bbox_max))

    @property
    def center(self) -> tuple[float, float, float]:
        return tuple((lo + hi) / 2.0 for lo, hi in zip(self.bbox_min, self.bbox_max))


@dataclass
class CheckResult:
    """Aggregated result of a single named check."""

    name: str
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


@dataclass
class FileReport:
    """Per-file inspection result."""

    path: Path
    info: UsdInfo | None = None
    checks: list[CheckResult] = field(default_factory=list)
    error: str | None = None  # set when the stage failed to open

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.passed for c in self.checks)

    def check(self, name: str) -> CheckResult | None:
        return next((c for c in self.checks if c.name == name), None)


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------


def _open_stage(usd_path: str | Path) -> Usd.Stage:
    """Open a USD or raise ``FileNotFoundError`` / ``RuntimeError``."""
    path = Path(usd_path)
    if not path.exists():
        raise FileNotFoundError(path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"pxr.Usd.Stage.Open returned None for {path}")
    return stage


def _stage_info(stage: Usd.Stage) -> UsdInfo:
    """Extract up-axis, metersPerUnit, and world bbox from an open stage."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rng = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    return UsdInfo(
        up_axis=str(UsdGeom.GetStageUpAxis(stage)),
        meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
        bbox_min=tuple(rng.GetMin()),
        bbox_max=tuple(rng.GetMax()),
    )


def info(usd_path: str | Path) -> UsdInfo:
    """Return up-axis, metersPerUnit, and world bbox of ``usd_path``."""
    return _stage_info(_open_stage(usd_path))


# ---------------------------------------------------------------------------
# Convention check (assets/README.md §"Asset conventions")
# ---------------------------------------------------------------------------


def check_conventions(usd_path: str | Path) -> CheckResult:
    """Verify the conventions listed in ``assets/README.md``.

    Rules: ``/Root`` is the default ``Xform`` with identity transform; stage is
    Z-up and metres (``metersPerUnit ≈ 1``); no ``UsdLux`` lights, no
    ``UsdGeom.Camera`` prims, no ``UsdPhysics.RigidBodyAPI`` (rigid bodies are
    added at load time by ``MultiUsdFileCfg``); bbox centred near the origin
    and within plausible size bounds.
    """
    return _check_conventions(_open_stage(usd_path))


def _check_conventions(stage: Usd.Stage) -> CheckResult:
    info_ = _stage_info(stage)
    result = CheckResult(name="conventions")
    _check_root_prim(stage, result)
    _check_units(info_, result)
    _check_no_embedded_prims(stage, result)
    _check_geometry(info_, result)
    return result


def _check_root_prim(stage: Usd.Stage, result: CheckResult) -> None:
    """``/Root`` must be the default prim, an Xform, with identity transform."""
    root = stage.GetPrimAtPath("/Root")
    if not root.IsValid():
        result.errors.append("/Root prim not found")
        return

    default = stage.GetDefaultPrim()
    if not default.IsValid() or default.GetPath() != root.GetPath():
        got = default.GetPath() if default.IsValid() else "<unset>"
        result.errors.append(f"defaultPrim is {got}, expected /Root")

    if not root.IsA(UsdGeom.Xform):
        result.errors.append(f"/Root is type {root.GetTypeName()}, expected Xform")

    xform = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    if not Gf.IsClose(xform, Gf.Matrix4d(1.0), _TOL_IDENTITY):
        result.errors.append("/Root has non-identity local-to-world transform")

    if not result.errors:
        result.notes.append("/Root is the default Xform with identity transform")


def _check_units(info_: UsdInfo, result: CheckResult) -> None:
    """Stage must be Z-up and metres."""
    if info_.up_axis != str(UsdGeom.Tokens.z):
        result.errors.append(f"up-axis is {info_.up_axis}, expected Z")
    else:
        result.notes.append("up-axis is Z")

    if abs(info_.meters_per_unit - 1.0) > _TOL_METERS_PER_UNIT:
        result.errors.append(f"metersPerUnit={info_.meters_per_unit}, expected 1.0 (SI metres)")
    else:
        result.notes.append("metersPerUnit = 1.0")


def _check_no_embedded_prims(stage: Usd.Stage, result: CheckResult) -> None:
    """Assets must not embed lights, cameras, or rigid-body APIs."""
    found: dict[str, list[str]] = {"light": [], "camera": [], "rigid-body": []}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdLux.LightAPI):
            found["light"].append(str(prim.GetPath()))
        if prim.IsA(UsdGeom.Camera):
            found["camera"].append(str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            found["rigid-body"].append(str(prim.GetPath()))

    for label, paths in found.items():
        if paths:
            preview = ", ".join(paths[:3]) + (" …" if len(paths) > 3 else "")
            result.errors.append(f"{len(paths)} {label} prim(s) embedded: {preview}")
    if not any(found.values()):
        result.notes.append("no embedded lights / cameras / rigid-body APIs")


def _check_geometry(info_: UsdInfo, result: CheckResult) -> None:
    """Bbox centre near origin and size within plausible bounds."""
    centre, size = info_.center, info_.size
    centre_str = f"({centre[0]:.3f}, {centre[1]:.3f}, {centre[2]:.3f})"
    size_str = f"({size[0]:.3f}, {size[1]:.3f}, {size[2]:.3f})"

    if max(abs(c) for c in centre) > _TOL_ASSET_CENTER:
        result.errors.append(f"bbox centre offset from origin: {centre_str}")
    else:
        result.notes.append(f"bbox centre near origin {centre_str}")

    max_size = max(size)
    if max_size < _MIN_ASSET_SIZE:
        result.errors.append(f"asset degenerate: size={size_str}")
    elif max_size > _MAX_ASSET_SIZE:
        result.errors.append(f"asset too large: max axis={max_size:.3f} m (limit {_MAX_ASSET_SIZE} m)")
    else:
        result.notes.append(f"size={size_str}")


# ---------------------------------------------------------------------------
# Voxel-specific check
# ---------------------------------------------------------------------------


def check_voxel(usd_path: str | Path) -> CheckResult:
    """Validate a voxel USD against ``voxelize_usd.py``'s structural invariants."""
    return _check_voxel(_open_stage(usd_path))


def _check_voxel(stage: Usd.Stage) -> CheckResult:
    result = CheckResult(name="voxel")

    root = stage.GetPrimAtPath("/Root")
    if not root.IsValid():
        result.errors.append("/Root prim not found")
        return result

    instancer = stage.GetPrimAtPath("/Root/VoxelInstancer")
    if not (instancer.IsValid() and instancer.IsA(UsdGeom.PointInstancer)):
        result.errors.append("/Root/VoxelInstancer PointInstancer not found")
    else:
        positions = UsdGeom.PointInstancer(instancer).GetPositionsAttr().Get() or []
        result.notes.append(f"PointInstancer has {len(positions)} instances")
        _check_voxel_bbox(positions, result)

    for key in ("num_voxels", "cube_size"):
        value = root.GetCustomDataByKey(key)
        if value is None:
            result.errors.append(f"missing customData: {key}")
        else:
            result.notes.append(f"{key} = {value}")
    return result


def _check_voxel_bbox(positions: list, result: CheckResult) -> None:
    """Append bbox-related notes/errors for a voxel point cloud."""
    if not positions:
        return
    import numpy as np

    pts = np.asarray([(p[0], p[1], p[2]) for p in positions])
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    extent = float(np.abs(pts).max())

    if abs(centre).max() > _TOL_VOXEL_CENTER:
        result.errors.append(
            f"voxel bbox centre offset from origin: "
            f"({centre[0]:.4f}, {centre[1]:.4f}, {centre[2]:.4f})"
        )
    else:
        result.notes.append(f"bbox centre near origin {tuple(round(c, 4) for c in centre)}")

    if extent > _TOL_VOXEL_RANGE:
        result.errors.append(f"voxel positions exceed [-0.5, 0.5]: max |coord|={extent:.4f}")
    else:
        result.notes.append(f"all positions within [-0.5, 0.5] (max |coord|={extent:.4f})")


# ---------------------------------------------------------------------------
# Top-level inspection
# ---------------------------------------------------------------------------


def inspect(usd_path: str | Path, *, voxel: bool = False) -> FileReport:
    """Run ``info`` + ``check_conventions`` (+ optional ``check_voxel``).

    Opens the stage once and shares it across all checks. Errors raised while
    opening the stage are caught and surfaced via ``FileReport.error`` so a
    single bad file doesn't take down a batch run.
    """
    path = Path(usd_path)
    report = FileReport(path=path)
    try:
        stage = _open_stage(path)
        report.info = _stage_info(stage)
        report.checks.append(_check_conventions(stage))
        if voxel:
            report.checks.append(_check_voxel(stage))
    except Exception as exc:  # noqa: BLE001 — surface any error in the report
        report.error = f"{type(exc).__name__}: {exc}"
    return report


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _fmt3(v: tuple[float, float, float], precision: int = 3) -> str:
    return f"({v[0]:.{precision}f}, {v[1]:.{precision}f}, {v[2]:.{precision}f})"


def format_oneline(report: FileReport) -> str:
    """Compact summary; on fail, also list each error reason indented."""
    if report.error is not None:
        return f"[FAIL] {report.path}  open: {report.error}"

    tag = "[OK]  " if report.passed else "[FAIL]"
    info_str = ""
    if report.info is not None:
        info_str = f"  up={report.info.up_axis}  size={_fmt3(report.info.size)}"
    head = f"{tag} {report.path}{info_str}"

    if report.passed:
        return head
    err_lines = [
        f"       [{c.name}] {err}"
        for c in report.checks if not c.passed
        for err in c.errors
    ]
    return "\n".join([head, *err_lines])


def format_detailed(report: FileReport) -> str:
    """Multi-line detailed report — single-file mode."""
    lines: list[str] = [f"USD: {report.path}"]
    if report.error is not None:
        lines.append(f"  open: {report.error}")
        return "\n".join(lines)

    if (ui := report.info) is not None:
        lines += [
            f"  up-axis:        {ui.up_axis}",
            f"  metersPerUnit:  {ui.meters_per_unit}",
            f"  bbox min:       {_fmt3(ui.bbox_min, 4)}",
            f"  bbox max:       {_fmt3(ui.bbox_max, 4)}",
            f"  size:           {_fmt3(ui.size)}",
        ]

    for check in report.checks:
        verdict = "PASS" if check.passed else f"FAIL ({len(check.errors)} error(s))"
        lines.append(f"\n[{check.name}] {verdict}")
        lines += [f"  [OK]  {n}" for n in check.notes]
        lines += [f"  [ERR] {e}" for e in check.errors]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------


def _worker(args: tuple[Path, bool]) -> FileReport:
    path, voxel = args
    return inspect(path, voxel=voxel)


def _collect_usd_files(root: Path, recursive: bool) -> list[Path]:
    """Return sorted ``*.usd`` files under ``root`` (top-level or recursive)."""
    return sorted(root.glob("**/*.usd" if recursive else "*.usd"))


def _print_batch_summary(reports: list[FileReport], voxel_mode: bool) -> None:
    """Print pass/fail counts + up-axis distribution + per-file failures."""
    n = len(reports)
    failed = [r for r in reports if not r.passed]
    up_axes: dict[str, int] = {}
    for r in reports:
        if r.info is not None:
            up_axes[r.info.up_axis] = up_axes.get(r.info.up_axis, 0) + 1

    print(f"\n--- Summary ({n} file(s)) ---")
    print(f"Passed: {n - len(failed)} / {n}")
    if up_axes:
        print(f"Up-axis: {', '.join(f'{a}={c}' for a, c in sorted(up_axes.items()))}")
    if voxel_mode:
        n_vox_fail = sum(1 for r in reports if (vc := r.check('voxel')) and not vc.passed)
        print(f"Voxel checks failed: {n_vox_fail}")

    if not failed:
        return
    print(f"\nFailures ({len(failed)}):")
    for r in failed:
        if r.error is not None:
            print(f"  {r.path}: {r.error}")
            continue
        for check in r.checks:
            if check.passed:
                continue
            print(f"  [{check.name}] {r.path}")
            for err in check.errors:
                print(f"      - {err}")


def _run_batch(usd_files: list[Path], voxel: bool, workers: int, verbose: bool) -> int:
    """Execute parallel inspection over ``usd_files``; return shell exit code."""
    from tqdm import tqdm

    tasks = [(p, voxel) for p in usd_files]
    print(f"Inspecting {len(tasks)} USD file(s) (workers={workers}, voxel={voxel}, verbose={verbose})")

    fmt = format_detailed if verbose else format_oneline
    reports: list[FileReport] = []
    with Pool(processes=workers) as pool:
        for report in tqdm(
            pool.imap_unordered(_worker, tasks),
            total=len(tasks),
            desc="Inspecting",
            unit="file",
        ):
            tqdm.write(fmt(report))
            reports.append(report)

    reports.sort(key=lambda r: r.path)
    _print_batch_summary(reports, voxel_mode=voxel)
    return 0 if all(r.passed for r in reports) else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path,
                        help="Path to a USD file OR a directory of USD files.")
    parser.add_argument("--check-voxel", action="store_true",
                        help="Also verify voxel-USD structural invariants.")
    parser.add_argument("--recursive", action="store_true",
                        help="When path is a directory, glob *.usd recursively.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                        help="Parallel worker count for directory mode.")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print full per-file detail (notes + errors) in directory mode.")
    args = parser.parse_args()

    if not args.path.exists():
        print(f"Path not found: {args.path}", file=sys.stderr)
        return 2

    if args.path.is_file():
        report = inspect(args.path, voxel=args.check_voxel)
        print(format_detailed(report))
        return 0 if report.passed else 1

    usd_files = _collect_usd_files(args.path, args.recursive)
    if not usd_files:
        scope = "recursively" if args.recursive else "at top level"
        print(f"No *.usd files found in {args.path} ({scope}).", file=sys.stderr)
        return 2
    return _run_batch(usd_files, voxel=args.check_voxel, workers=args.workers, verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())
