#!/usr/bin/env python3
"""
VLM-based scoring for SAGE-10k scenes.

This intentionally reuses InternScenes VLM logic (API calling, parsing, ranking)
so the prompt/rubric stays aligned, except that we do NOT mention room type in
the user prompt text.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


INTERN_VLM_PATH = Path(
    "/home/user/jingwen/SpatialGym/Navigation/filter_test/internscenes/vlm_score_internscenes_gen.py"
).resolve()
DEFAULT_SCENES_ROOT = Path("/home/user/jingwen/Data/scene_assets/SAGE-10k/scenes").resolve()
DEFAULT_OUTPUT_DIR = Path(
    "/home/user/jingwen/SpatialGym/Navigation/filter_test/vlm_scores/gemini/sage-10k"
).resolve()


def load_intern_module():
    spec = importlib.util.spec_from_file_location("intern_vlm_shared", INTERN_VLM_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load InternScenes VLM module: {INTERN_VLM_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


INTERN = load_intern_module()


def build_user_prompt_binary(
    dataset: str,
    room_type: str,
    scene_id: str,
    usd_path: str,
) -> str:
    return INTERN.build_user_prompt_binary(
        dataset=dataset,
        room_type=room_type,
        scene_id=scene_id,
        usd_path=usd_path,
    )


def build_user_prompt_full(
    dataset: str,
    room_type: str,
    room_topology: str,
    scene_id: str,
    usd_path: str,
) -> str:
    return INTERN.build_user_prompt_full(
        dataset=dataset,
        room_type=room_type,
        room_topology=room_topology,
        scene_id=scene_id,
        usd_path=usd_path,
    )


def score_binary_single_scene(
    dataset: str,
    room_type: str,
    scene_id: str,
    usd_path: Path,
    renders_dir: Path,
    out_path: Path,
    provider: str,
    model: str,
    api_key: Optional[str],
) -> None:
    image_paths = [renders_dir / "top.png", renders_dir / "corner_ne.png", renders_dir / "corner_sw.png"]
    for path in image_paths:
        if not path.exists():
            raise FileNotFoundError(f"Render image not found: {path}")

    raw_response = INTERN.call_vlm_api(
        provider=provider,
        system_prompt=INTERN.build_system_prompt(),
        user_prompt=build_user_prompt_binary(
            dataset=dataset,
            room_type=room_type,
            scene_id=scene_id,
            usd_path=str(usd_path),
        ),
        image_paths=image_paths,
        model=model,
        api_key=api_key,
    )
    raw_json = INTERN._extract_json_from_response(raw_response)
    result = INTERN.load_and_validate_binary(
        raw_json,
        dataset=dataset,
        room_type=room_type,
        scene_id=scene_id,
        usd_path=str(usd_path),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[vlm-sage10k] Saved binary result to {out_path} "
        f"(plausibility={result.plausibility_pass}, color={result.color_pass})"
    )


def score_single_scene_full(
    dataset: str,
    room_type: str,
    room_topology: str,
    scene_id: str,
    usd_path: Path,
    renders_dir: Path,
    out_path: Path,
    provider: str,
    model: str,
    api_key: Optional[str],
) -> None:
    image_paths = [renders_dir / "top.png", renders_dir / "corner_ne.png", renders_dir / "corner_sw.png"]
    for path in image_paths:
        if not path.exists():
            raise FileNotFoundError(f"Render image not found: {path}")

    raw_response = INTERN.call_vlm_api(
        provider=provider,
        system_prompt=INTERN.build_system_prompt(),
        user_prompt=build_user_prompt_full(
            dataset=dataset,
            room_type=room_type,
            room_topology=room_topology,
            scene_id=scene_id,
            usd_path=str(usd_path),
        ),
        image_paths=image_paths,
        model=model,
        api_key=api_key,
    )
    raw_json = INTERN._extract_json_from_response(raw_response)
    try:
        binary_result, scores_result = INTERN.load_and_validate_full(
            raw_json,
            dataset=dataset,
            room_type=room_type,
            room_topology=room_topology,
            scene_id=scene_id,
            usd_path=str(usd_path),
        )
    except Exception:
        raw_failed_path = out_path.parent / f"{out_path.stem}_raw_failed.txt"
        raw_failed_path.write_text(raw_response, encoding="utf-8")
        raise

    avg_higher, difficulty = INTERN._scores_to_avg_and_difficulty(scores_result.scores)
    out_data = {
        "dataset": scores_result.dataset,
        "room_type": scores_result.room_type,
        "room_topology": scores_result.room_topology,
        "scene_id": scores_result.scene_id,
        "usd_path": scores_result.usd_path,
        "plausibility_pass": binary_result.plausibility_pass,
        "plausibility_reason": binary_result.plausibility_reason,
        "color_pass": binary_result.color_pass,
        "color_reason": binary_result.color_reason,
        "scores": {k: asdict(v) for k, v in scores_result.scores.items()},
        "overall_comment": scores_result.overall_comment,
        "avg_score_higher": avg_higher,
        "difficulty": difficulty,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[vlm-sage10k] Saved to {out_path} "
        f"(plausibility={binary_result.plausibility_pass}, color={binary_result.color_pass}, avg_higher={avg_higher})"
    )


def load_scene_entries(scene_list_path: Path, default_dataset: str) -> List[Tuple[str, str, str, str]]:
    raw = json.loads(scene_list_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Scene list JSON must be an array of scene entries.")

    scenes: List[Tuple[str, str, str, str]] = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"Scene list entry {i} must be an object.")
        scene_id = str(entry.get("scene_id") or "").strip()
        room_type = str(entry.get("room_type") or "unknown").strip() or "unknown"
        room_topology = str(entry.get("room_topology") or "single-room").strip()
        dataset = str(entry.get("dataset") or default_dataset).strip()
        if not scene_id:
            raise ValueError(f"Scene list entry {i} missing scene_id")
        scenes.append((scene_id, room_type, room_topology, dataset))
    return scenes


def output_paths(output_root: Path, room_type: str, scene_id: str, stage: str) -> Tuple[Path, Path]:
    room_dir = output_root / room_type
    json_path = room_dir / (f"{scene_id}_binary.json" if stage == "binary" else f"{scene_id}.json")
    raw_failed_path = room_dir / f"{scene_id}_raw_failed.txt"
    return json_path, raw_failed_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Score SAGE-10k scenes with a VLM based on rendered images.")
    parser.add_argument(
        "--scenes-root",
        type=str,
        default=str(DEFAULT_SCENES_ROOT),
        help="Root directory where scene folders contain scene_composed.usda and render/.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="sage-10k",
        help="Dataset name to record in the output JSON.",
    )
    parser.add_argument(
        "--room-topology",
        type=str,
        default="single-room",
        help="Room topology description written to output JSON.",
    )
    parser.add_argument(
        "--scene-list",
        type=str,
        required=True,
        help="Path to a JSON scene list produced by scene_list_sage10k.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to store score JSONs (room_type subdirs are created inside it).",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["binary", "full", "rank"],
        default="full",
        help="full: binary + 6-dim; binary: only binary; rank: sort existing full scores.",
    )
    parser.add_argument(
        "--rank-output",
        type=str,
        default=None,
        help="When stage=rank: output path for ranked list JSON (default: <output-dir>/ranked_list.json).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "gemini", "gpt"],
        default="gemini",
        help="VLM provider.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name: defaults to gpt-4o (OpenAI) or gemini-2.5-flash (Gemini).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (default from env).",
    )
    parser.add_argument(
        "--missing-only",
        action="store_true",
        help="Skip scenes that already have .json output. Also skip _raw_failed.txt unless --retry-raw-failed is set.",
    )
    parser.add_argument(
        "--retry-raw-failed",
        action="store_true",
        help="With --missing-only, retry scenes that only have _raw_failed.txt.",
    )
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass

    provider = "openai" if args.provider == "gpt" else args.provider
    model = args.model or ("gpt-4o" if provider == "openai" else "gemini-2.5-flash")

    scenes_root = Path(args.scenes_root).expanduser().resolve()
    scene_list_path = Path(args.scene_list).expanduser().resolve()
    output_root = Path(args.output_dir).expanduser().resolve()

    if args.stage == "rank":
        rank_out = Path(args.rank_output).expanduser().resolve() if args.rank_output else output_root / "ranked_list.json"
        INTERN.run_rank_stage(output_root, rank_out)
        return

    if not scenes_root.is_dir():
        raise RuntimeError(f"Scenes root not found: {scenes_root}")
    if not scene_list_path.is_file():
        raise RuntimeError(f"Scene list not found: {scene_list_path}")

    scenes = load_scene_entries(scene_list_path, default_dataset=args.dataset)
    print(f"[vlm-sage10k] Loaded {len(scenes)} scenes from {scene_list_path}")

    if args.missing_only:
        filtered: List[Tuple[str, str, str, str]] = []
        for scene_id, room_type, room_topology, dataset in scenes:
            json_path, raw_failed_path = output_paths(output_root, room_type, scene_id, args.stage)
            if json_path.exists():
                continue
            if raw_failed_path.exists() and not args.retry_raw_failed:
                continue
            filtered.append((scene_id, room_type, room_topology, dataset))
        scenes = filtered
        print(f"[vlm-sage10k] --missing-only -> {len(scenes)} scene(s) to run")

    for scene_id, room_type, room_topology, dataset in scenes:
        scene_dir = scenes_root / scene_id
        usd_path = scene_dir / "scene_composed.usda"
        renders_dir = scene_dir / "render"
        out_path, _ = output_paths(output_root, room_type, scene_id, args.stage)

        if not usd_path.exists():
            print(f"[vlm-sage10k] WARNING: USD not found, skip {scene_id}: {usd_path}")
            continue
        if not renders_dir.exists():
            print(f"[vlm-sage10k] WARNING: render dir not found, skip {scene_id}: {renders_dir}")
            continue

        try:
            if args.stage == "binary":
                score_binary_single_scene(
                    dataset=dataset,
                    room_type=room_type,
                    scene_id=scene_id,
                    usd_path=usd_path,
                    renders_dir=renders_dir,
                    out_path=out_path,
                    provider=provider,
                    model=model,
                    api_key=args.api_key,
                )
            else:
                score_single_scene_full(
                    dataset=dataset,
                    room_type=room_type,
                    room_topology=room_topology,
                    scene_id=scene_id,
                    usd_path=usd_path,
                    renders_dir=renders_dir,
                    out_path=out_path,
                    provider=provider,
                    model=model,
                    api_key=args.api_key,
                )
        except Exception as exc:
            print(f"[vlm-sage10k] ERROR scoring {scene_id}: {exc}")


if __name__ == "__main__":
    main()
