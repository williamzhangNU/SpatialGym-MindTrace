#!/usr/bin/env python3
"""
List SceneSmith manipuland instances from house DMD files (authoritative for simulation).

- Parses house.dmd.yaml (or house_furniture_welded.dmd.yaml): every add_model whose
  file path contains /generated_assets/manipuland/ counts as a manipuland instance.
- Optionally loads house_state.json (SceneSmith combined_house) and merges object_type
  from metadata (model name = {room_id}_{object_id}).
- Optionally compares against *.sdf files under each scene's **/generated_assets/manipuland/**.

Does not import SceneSmith; uses the same !AngleAxis YAML trick as
scripts/convert_dmd_welding.py in the SceneSmith repo.

Examples:
  python3 list_manipulands_from_dmd.py --scene-dir /path/to/scene_047
  python3 list_manipulands_from_dmd.py --dmd /path/to/house.dmd.yaml --scene-dir /path/to/scene_047
  python3 run_list_manipulands_subset.sh   # wrapper over your test_subset houses
  python3 list_manipulands_from_dmd.py --summarize-scenesmith-root /path/to/test_subset/scenesmith \\
      --batch-output-json outputs/manipuland_batch_house.json
  # Same with welded dmd: add --welded
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote

try:
    import yaml
except ImportError as e:
    print("Missing dependency: pip install pyyaml", file=sys.stderr)
    raise SystemExit(1) from e

MANIPULAND_PATH_MARKERS = (
    "/generated_assets/manipuland/",
    "\\generated_assets\\manipuland\\",
)


def _parse_dmd_directives(dmd_path: Path) -> list[dict[str, Any]]:
    text = dmd_path.read_text(encoding="utf-8", errors="replace")

    def angle_axis_constructor(loader, node):
        return {"!AngleAxis": loader.construct_mapping(node)}

    yaml.SafeLoader.add_constructor("!AngleAxis", angle_axis_constructor)
    data = yaml.safe_load(text)
    return list(data.get("directives") or [])


def _directive_kind(d: dict[str, Any]) -> tuple[str, Any] | None:
    if not isinstance(d, dict) or len(d) != 1:
        return None
    k = next(iter(d.keys()))
    return k, d[k]


def _add_model_payload(payload: Any) -> dict[str, Any] | None:
    if isinstance(payload, dict):
        return payload
    return None


def _file_str(payload: dict[str, Any]) -> str | None:
    f = payload.get("file")
    if f is None:
        return None
    return str(f).strip().strip("'\"")


def _is_manipuland_uri(file_s: str) -> bool:
    s = file_s.replace("\\", "/").lower()
    return any(m in s for m in ("/generated_assets/manipuland/",))


def _package_uri_to_scene_relative(uri: str) -> str | None:
    """package://scene/room_x/... -> room_x/..."""
    u = uri.strip().strip("'\"")
    if not u.startswith("package://scene/"):
        return None
    return unquote(u[len("package://scene/") :].lstrip("/"))


def _resolve_sdf(scene_dir: Path, package_relative: str) -> Path:
    return (scene_dir / package_relative).resolve()


def _extract_free_pose_base_frame(payload: dict[str, Any]) -> str | None:
    pose = payload.get("default_free_body_pose")
    if not isinstance(pose, dict):
        return None
    for _link_name, link_pose in pose.items():
        if not isinstance(link_pose, dict):
            continue
        bf = link_pose.get("base_frame")
        if bf is not None:
            return str(bf)
    return None


def _build_state_registry(house_state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Same naming as SceneSmith convert_dmd_welding.build_object_registry (simplified)."""
    registry: dict[str, dict[str, Any]] = {}
    rooms = house_state.get("rooms") or {}
    if not isinstance(rooms, dict):
        return registry
    for room_id, room_data in rooms.items():
        objects = (room_data or {}).get("objects") or {}
        if not isinstance(objects, dict):
            continue
        for object_id, obj in objects.items():
            if not isinstance(obj, dict):
                continue
            if obj.get("object_type") == "wall":
                continue
            model_name = f"{room_id}_{object_id}"
            registry[model_name] = {
                "object_type": obj.get("object_type"),
                "room_id": room_id,
                "object_id": object_id,
                "metadata": obj.get("metadata") or {},
            }
            for i, _member in enumerate(obj.get("member_assets") or []):
                registry[f"{room_id}_{object_id}_member_{i}"] = {
                    "object_type": obj.get("object_type"),
                    "room_id": room_id,
                    "object_id": object_id,
                    "is_member": True,
                    "member_index": i,
                }
    return registry


def _next_is_weld_to_model(directives: list[dict[str, Any]], start_i: int, model_name: str) -> bool:
    if start_i + 1 >= len(directives):
        return False
    nxt = _directive_kind(directives[start_i + 1])
    if not nxt or nxt[0] != "add_weld":
        return False
    w = nxt[1]
    if not isinstance(w, dict):
        return False
    child = w.get("child")
    if not isinstance(child, str):
        return False
    prefix = f"{model_name}::"
    return child.startswith(prefix)


def _asset_folder_from_uri(file_s: str) -> str | None:
    """.../manipuland/sdf/<folder>/file.sdf -> <folder>"""
    m = re.search(r"manipuland/sdf/([^/]+)/", file_s.replace("\\", "/"), re.I)
    return m.group(1) if m else None


def _semantic_asset_name_from_folder(folder: str) -> str:
    """Strip trailing _<digits> (e.g. SceneSmith generation id) for a coarse 'kind' count."""
    return re.sub(r"_\d{6,}$", "", folder) or folder


def discover_scenes_under_scenesmith(scenesmith_root: Path) -> list[tuple[str, str, Path]]:
    """Return [(subset, scene_id, scene_dir), ...] for house/scene_* and room/scene_* with house.dmd.yaml."""
    out: list[tuple[str, str, Path]] = []
    root = scenesmith_root.expanduser().resolve()
    for subset in ("house", "room"):
        sub = root / subset
        if not sub.is_dir():
            continue
        for child in sorted(sub.glob("scene_*")):
            if not child.is_dir():
                continue
            if (child / "combined_house" / "house.dmd.yaml").is_file():
                out.append((subset, child.name, child.resolve()))
    return out


def collect_manipulands(
    dmd_path: Path,
    scene_dir: Path,
    state_registry: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    directives = _parse_dmd_directives(dmd_path)
    instances: list[dict[str, Any]] = []
    for i, raw in enumerate(directives):
        kind_pair = _directive_kind(raw)
        if not kind_pair or kind_pair[0] != "add_model":
            continue
        payload = _add_model_payload(kind_pair[1])
        if not payload:
            continue
        file_s = _file_str(payload)
        if not file_s or not _is_manipuland_uri(file_s):
            continue
        name = payload.get("name")
        if not name:
            continue
        name = str(name)
        rel = _package_uri_to_scene_relative(file_s)
        sdf_resolved = _resolve_sdf(scene_dir, rel) if rel else None
        on_disk = sdf_resolved.is_file() if sdf_resolved else None
        followed_by_weld = _next_is_weld_to_model(directives, i, name)
        row: dict[str, Any] = {
            "model_name": name,
            "file_uri": file_s,
            "package_relative_path": rel,
            "sdf_resolved_path": str(sdf_resolved) if sdf_resolved else None,
            "sdf_exists_on_disk": on_disk,
            "has_default_free_body_pose": "default_free_body_pose" in payload,
            "free_pose_base_frame": _extract_free_pose_base_frame(payload),
            "next_directive_is_weld_to_this_model": followed_by_weld,
        }
        if state_registry and name in state_registry:
            meta = state_registry[name]
            row["scene_state_object_type"] = meta.get("object_type")
            row["scene_state_room_id"] = meta.get("room_id")
        instances.append(row)

    sdf_paths = [x["file_uri"] for x in instances]
    folders = [_asset_folder_from_uri(u) for u in sdf_paths]
    folder_set = {f for f in folders if f}
    semantic_names = {_semantic_asset_name_from_folder(f) for f in folder_set}

    return {
        "dmd_path": str(dmd_path.resolve()),
        "scene_dir": str(scene_dir.resolve()),
        "manipuland_instance_count": len(instances),
        "distinct_sdf_uri_count": len(set(sdf_paths)),
        "distinct_asset_folder_count": len(folder_set),
        "distinct_semantic_asset_names": len(semantic_names),
        "instances": instances,
        "summary": {
            "with_free_pose": sum(1 for x in instances if x["has_default_free_body_pose"]),
            "followed_by_weld": sum(1 for x in instances if x["next_directive_is_weld_to_this_model"]),
            "missing_sdf_on_disk": sum(1 for x in instances if x["sdf_exists_on_disk"] is False),
        },
    }


def disk_manipuland_sdfs(scene_dir: Path) -> set[str]:
    """Paths relative to scene_dir using forward slashes."""
    out: set[str] = set()
    for p in scene_dir.rglob("generated_assets/manipuland/**/*.sdf"):
        if p.is_file():
            rel = p.resolve().relative_to(scene_dir.resolve())
            out.add(rel.as_posix())
    return out


def compare_disk(
    scene_dir: Path,
    instances: list[dict[str, Any]],
) -> dict[str, Any]:
    on_dmd = set()
    for x in instances:
        pr = x.get("package_relative_path")
        if pr:
            on_dmd.add(str(pr).replace("\\", "/"))
    on_disk = disk_manipuland_sdfs(scene_dir)
    only_dmd = sorted(on_dmd - on_disk)
    only_disk = sorted(on_disk - on_dmd)
    return {
        "sdf_packages_on_disk": len(on_disk),
        "referenced_by_dmd": len(on_dmd),
        "in_dmd_but_not_on_disk": only_dmd,
        "on_disk_but_not_in_dmd": only_disk,
    }


def run_batch_summary(scenesmith_root: Path, *, welded: bool) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for subset, scene_id, scene_dir in discover_scenes_under_scenesmith(scenesmith_root):
        name = "house_furniture_welded.dmd.yaml" if welded else "house.dmd.yaml"
        dmd_path = (scene_dir / "combined_house" / name).resolve()
        if not dmd_path.is_file():
            continue
        cand = dmd_path.parent / "house_state.json"
        state_registry = None
        if cand.is_file():
            state_registry = _build_state_registry(
                json.loads(cand.read_text(encoding="utf-8"))
            )
        report = collect_manipulands(dmd_path, scene_dir, state_registry)
        dc = compare_disk(scene_dir, report["instances"])
        s = report["summary"]
        rows.append(
            {
                "subset": subset,
                "scene_id": scene_id,
                "scene_path": str(scene_dir),
                "dmd_file": dmd_path.name,
                "manipuland_instances": report["manipuland_instance_count"],
                "distinct_sdf_uris": report["distinct_sdf_uri_count"],
                "distinct_asset_folders": report["distinct_asset_folder_count"],
                "distinct_semantic_asset_names": report["distinct_semantic_asset_names"],
                "disk_manipuland_sdf_files": dc["sdf_packages_on_disk"],
                "dmd_disk_path_match": len(dc["in_dmd_but_not_on_disk"]) == 0
                and len(dc["on_disk_but_not_in_dmd"]) == 0,
                "missing_sdf_on_disk": s["missing_sdf_on_disk"],
                "next_directive_welds_model": s["followed_by_weld"],
            }
        )
    return {
        "scenesmith_root": str(scenesmith_root.resolve()),
        "welded_dmd": welded,
        "scenes": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="List manipuland instances from SceneSmith house DMD.")
    ap.add_argument(
        "--summarize-scenesmith-root",
        type=Path,
        help="Scan house/scene_* and room/scene_* under this root (e.g. test_subset/scenesmith); print table + optional JSON.",
    )
    ap.add_argument(
        "--batch-output-json",
        type=Path,
        help="With --summarize-scenesmith-root, write batch summary JSON here.",
    )
    ap.add_argument(
        "--scene-dir",
        type=Path,
        help="Scene root (contains combined_house/ and room_*). Used to resolve package://scene/ and disk scan.",
    )
    ap.add_argument(
        "--dmd",
        type=Path,
        help="Explicit path to house*.dmd.yaml (default: scene-dir/combined_house/house.dmd.yaml).",
    )
    ap.add_argument(
        "--welded",
        action="store_true",
        help="Use house_furniture_welded.dmd.yaml next to the default dmd.",
    )
    ap.add_argument(
        "--state",
        type=Path,
        help="Optional house_state.json (same folder as dmd if relative).",
    )
    ap.add_argument(
        "--no-disk-compare",
        action="store_true",
        help="Skip scanning generated_assets/manipuland on disk.",
    )
    ap.add_argument(
        "--output-json",
        type=Path,
        help="Write full report JSON to this path.",
    )
    args = ap.parse_args()

    if args.summarize_scenesmith_root is not None:
        root = args.summarize_scenesmith_root.expanduser().resolve()
        if not root.is_dir():
            print(f"Not a directory: {root}", file=sys.stderr)
            return 2
        batch = run_batch_summary(root, welded=args.welded)
        scenes = batch["scenes"]
        print(f"scenesmith_root={root} dmd={'welded' if args.welded else 'house.dmd.yaml'}")
        print(f"scenes_found={len(scenes)}")
        hdr = (
            f"{'subset':<6} {'scene':<12} {'inst':>5} {'uris':>5} {'folders':>7} "
            f"{'semantic':>8} {'disk_sdf':>8} match"
        )
        print(hdr)
        print("-" * len(hdr))
        for r in scenes:
            m = "ok" if r["dmd_disk_path_match"] else "MISMATCH"
            print(
                f"{r['subset']:<6} {r['scene_id']:<12} {r['manipuland_instances']:>5} "
                f"{r['distinct_sdf_uris']:>5} {r['distinct_asset_folders']:>7} "
                f"{r['distinct_semantic_asset_names']:>8} {r['disk_manipuland_sdf_files']:>8} {m}"
            )
        if args.batch_output_json:
            args.batch_output_json.parent.mkdir(parents=True, exist_ok=True)
            args.batch_output_json.write_text(
                json.dumps(batch, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"Wrote {args.batch_output_json}")
        return 0

    if not args.scene_dir and not args.dmd:
        ap.error("Provide --scene-dir and/or --dmd, or --summarize-scenesmith-root")

    scene_dir = args.scene_dir
    if args.dmd:
        dmd_path = args.dmd.expanduser().resolve()
        if scene_dir is None:
            scene_dir = dmd_path.parent.parent
    else:
        scene_dir = args.scene_dir.expanduser().resolve()
        name = "house_furniture_welded.dmd.yaml" if args.welded else "house.dmd.yaml"
        dmd_path = (scene_dir / "combined_house" / name).resolve()

    if not dmd_path.is_file():
        print(f"Missing DMD: {dmd_path}", file=sys.stderr)
        return 2
    if not scene_dir.is_dir():
        print(f"Missing scene dir: {scene_dir}", file=sys.stderr)
        return 2

    state_registry = None
    state_path = args.state
    if state_path:
        state_path = state_path.expanduser().resolve()
    else:
        cand = dmd_path.parent / "house_state.json"
        if cand.is_file():
            state_path = cand

    if state_path and state_path.is_file():
        house_state = json.loads(state_path.read_text(encoding="utf-8"))
        state_registry = _build_state_registry(house_state)

    report = collect_manipulands(dmd_path, scene_dir, state_registry)
    report["house_state_path"] = str(state_path) if state_path and state_path.is_file() else None

    if not args.no_disk_compare:
        report["disk_compare"] = compare_disk(scene_dir, report["instances"])

    # Console summary (concrete numbers for your data)
    print(f"scene_dir={scene_dir}")
    print(f"dmd={dmd_path.name} ({dmd_path})")
    if report["house_state_path"]:
        print(f"house_state={report['house_state_path']}")
    else:
        print("house_state=(not provided / not found next to dmd)")
    s = report["summary"]
    print(
        f"manipuland_instances={report['manipuland_instance_count']} "
        f"distinct_sdf_uris={report['distinct_sdf_uri_count']} "
        f"distinct_asset_folders={report['distinct_asset_folder_count']} "
        f"distinct_semantic_asset_names={report['distinct_semantic_asset_names']}"
    )
    print(
        f"has_default_free_body_pose={s['with_free_pose']} "
        f"next_directive_welds_this_model={s['followed_by_weld']} "
        f"missing_sdf_on_disk={s['missing_sdf_on_disk']}"
    )
    if "disk_compare" in report:
        dc = report["disk_compare"]
        print(
            f"disk_manipuland_sdfs={dc['sdf_packages_on_disk']} "
            f"dmd_referenced_paths={dc['referenced_by_dmd']}"
        )
        if dc["in_dmd_but_not_on_disk"]:
            print(f"WARN in_dmd_but_not_on_disk ({len(dc['in_dmd_but_not_on_disk'])}):")
            for p in dc["in_dmd_but_not_on_disk"][:20]:
                print(f"  {p}")
            if len(dc["in_dmd_but_not_on_disk"]) > 20:
                print("  ...")
        if dc["on_disk_but_not_in_dmd"]:
            print(f"on_disk_but_not_in_dmd ({len(dc['on_disk_but_not_in_dmd'])}):")
            for p in dc["on_disk_but_not_in_dmd"][:20]:
                print(f"  {p}")
            if len(dc["on_disk_but_not_in_dmd"]) > 20:
                print("  ...")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
