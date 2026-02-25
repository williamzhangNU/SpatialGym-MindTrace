#!/usr/bin/env python3
"""
VLM-based scoring for InternScenes-Gen navigation scenes.

This module:
- Defines a strict JSON scoring schema for each scene
- Builds a detailed English prompt describing the 6 rubric dimensions
- Provides a scoring function that:
    * loads rendered images (top + two corner views)
    * calls an external VLM API (to be filled in)
    * parses and validates the returned JSON
    * saves one JSON score file per scene

All file contents are kept in English as requested.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


###############################################################################
# Data structures
###############################################################################


@dataclass
class ScoreDetail:
    score: int
    reason: str


@dataclass
class SceneScores:
    dataset: str
    room_type: str
    room_topology: str
    scene_id: str
    usd_path: str
    scores: Dict[str, ScoreDetail]
    overall_comment: str


###############################################################################
# Prompt template
###############################################################################


RUBRIC_TEXT = """
You are evaluating indoor scenes for a navigation benchmark.
Each scene is a single room from the InternScenes-Gen dataset. You are given
three rendered RGB views of the same room:
- A top-down overview (looking from above)
- Two oblique views from opposite corners, at approximately eye height

Your task is to rate the scene along six dimensions. For each dimension, give:
- A numeric score from 1 to 10
- A short, precise reason (1–3 sentences)

Use the following rubric:

1) Structural Complexity
   - 1–3: Extremely simple layout (almost empty, very few structural elements)
   - 4–6: Moderate complexity (typical real-world room, some variety in shape)
   - 7–8: High complexity (multiple alcoves, recesses, rich geometry)
   - 9–10: Very complex but still readable (many interesting structural features)

2) Structural Plausibility
   - 1–3: Unrealistic, impossible, or extremely unlikely architecture
   - 4–6: Some minor issues, but mostly plausible
   - 7–8: Generally realistic layout for this room type
   - 9–10: Highly realistic and consistent with real interiors

3) Visual Clarity
   - Consider lighting, contrast, and how easy it is to understand the layout.
   - 1–3: Very hard to see; layout is unclear or confusing
   - 4–6: Acceptable but not very clear (some dark areas or cluttered views)
   - 7–8: Clear and easy to read, good overall visibility
   - 9–10: Excellent clarity; layout is immediately understandable

4) Object Density
   - 1–3: Almost empty; far too few objects for this room type
   - 4–6: Reasonable density but somewhat sparse or overly crowded
   - 7–8: Appropriate density for realistic navigation tasks
   - 9–10: Rich and varied objects while still navigable

5) Object Plausibility and Placement
   - 1–3: Many objects missing, floating, intersecting, or in impossible places
   - 4–6: Some minor issues (e.g., slightly odd alignments), but mostly ok
   - 7–8: Objects look realistic and are placed in reasonable locations
   - 9–10: Very natural, well-organized layout consistent with real interiors

6) Traversable Space
   - Focus on whether an agent could reasonably navigate the room.
   - 1–3: Very little free space; navigation seems almost impossible
   - 4–6: Some free space, but many narrow passages or heavy clutter
   - 7–8: Good amount of free space with meaningful obstacles
   - 9–10: Excellent balance between free space and obstacles for navigation

General instructions:
- Be strict and consistent.
- Avoid overly generous scoring.
- Use the full 1–10 range when appropriate.
- Base your judgment only on what is visible in the images.
- If something is uncertain, mention the uncertainty in the reason.
"""


def build_system_prompt() -> str:
    """Return the system-level instructions for the VLM."""
    return (
        "You are a careful and strict scene evaluator for indoor navigation benchmarks. "
        "You only respond with valid JSON according to the provided schema."
    )


def build_user_prompt(
    dataset: str,
    room_type: str,
    room_topology: str,
    scene_id: str,
    usd_path: str,
) -> str:
    """Build the user prompt including rubric, JSON template and an example."""

    template = {
        "dataset": "internscenes-gen",
        "room_type": "bathroom",
        "room_topology": "single-room",
        "scene_id": "bathroom/0",
        "usd_path": "/abs/path/to/Converted/bathroom/0/composed_scene.usd",
        "scores": {
            "structural_complexity": {"score": 7, "reason": "Short reason here."},
            "structural_plausibility": {"score": 8, "reason": "Short reason here."},
            "visual_clarity": {"score": 8, "reason": "Short reason here."},
            "object_density": {"score": 5, "reason": "Short reason here."},
            "object_plausibility": {"score": 7, "reason": "Short reason here."},
            "traversable_space": {"score": 8, "reason": "Short reason here."},
        },
        "overall_comment": "One or two sentences summarizing the scene.",
    }

    user_prompt = f"""
You will now evaluate a single InternScenes-Gen scene for navigation quality.

Scene metadata:
- dataset: {dataset}
- room_type: {room_type}
- room_topology: {room_topology}
- scene_id: {scene_id}
- usd_path: {usd_path}

You are given three RGB images of this scene:
- top: a top-down overview
- corner_ne: an oblique view from one corner
- corner_sw: an oblique view from the opposite corner

Use the following rubric and instructions:
{RUBRIC_TEXT}

Output format:
- Respond with a single JSON object.
- Do NOT include any extra keys.
- Do NOT add any commentary outside the JSON.

The JSON must have exactly this structure:
{json.dumps(template, indent=2)}

Now produce your scores and reasons for this specific scene.
Remember:
- Be strict and consistent.
- Avoid overly generous scoring.
- Use the full 1–10 range when appropriate.
"""
    return user_prompt.strip()


###############################################################################
# VLM API hook (to be filled with your preferred provider)
###############################################################################


def call_vlm_api(prompt: str, image_paths: List[Path]) -> str:
    """
    Call an external VLM with the given text prompt and image files.

    This function is a placeholder. Fill it with your actual API call logic
    (OpenAI, Gemini, etc.). It must return the raw JSON string produced by
    the model.
    """
    raise NotImplementedError(
        "call_vlm_api is not implemented. Please integrate your preferred VLM "
        "provider here (e.g., OpenAI, Gemini) using the prompt and image_paths."
    )


###############################################################################
# Scoring pipeline
###############################################################################


def load_and_validate_scores(raw_json: str) -> SceneScores:
    """Parse the model JSON output and validate it matches the expected schema."""
    data = json.loads(raw_json)

    # Basic keys
    required_top_keys = {
        "dataset",
        "room_type",
        "room_topology",
        "scene_id",
        "usd_path",
        "scores",
        "overall_comment",
    }
    missing = required_top_keys - set(data.keys())
    if missing:
        raise ValueError(f"Missing top-level keys in VLM output: {missing}")

    scores_dict_raw = data["scores"]
    required_score_keys = [
        "structural_complexity",
        "structural_plausibility",
        "visual_clarity",
        "object_density",
        "object_plausibility",
        "traversable_space",
    ]

    scores: Dict[str, ScoreDetail] = {}
    for key in required_score_keys:
        if key not in scores_dict_raw:
            raise ValueError(f"Missing score key '{key}' in VLM output.")
        entry = scores_dict_raw[key]
        if not isinstance(entry, dict):
            raise ValueError(f"Score entry for '{key}' must be an object.")
        score = entry.get("score")
        reason = entry.get("reason", "")
        if not isinstance(score, int) or not (1 <= score <= 10):
            raise ValueError(f"Score for '{key}' must be an integer between 1 and 10.")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Reason for '{key}' must be a non-empty string.")
        scores[key] = ScoreDetail(score=score, reason=reason.strip())

    scene_scores = SceneScores(
        dataset=str(data["dataset"]),
        room_type=str(data["room_type"]),
        room_topology=str(data["room_topology"]),
        scene_id=str(data["scene_id"]),
        usd_path=str(data["usd_path"]),
        scores=scores,
        overall_comment=str(data["overall_comment"]).strip(),
    )
    return scene_scores


def score_single_scene(
    dataset: str,
    room_type: str,
    room_topology: str,
    scene_id: str,
    usd_path: Path,
    renders_dir: Path,
    out_path: Path,
) -> None:
    """Run VLM scoring for one scene and save the JSON to out_path."""
    image_paths = [
        renders_dir / "top.png",
        renders_dir / "corner_ne.png",
        renders_dir / "corner_sw.png",
    ]
    for p in image_paths:
        if not p.exists():
            raise FileNotFoundError(f"Render image not found: {p}")

    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(
        dataset=dataset,
        room_type=room_type,
        room_topology=room_topology,
        scene_id=scene_id,
        usd_path=str(usd_path),
    )

    print(f"[vlm] Scoring scene {scene_id}")
    print(f"[vlm] Images: {[str(p) for p in image_paths]}")

    # Concatenate system + user prompts for providers that only accept a single text input.
    full_prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}"

    raw_json = call_vlm_api(full_prompt, image_paths)
    scores = load_and_validate_scores(raw_json)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(scores), f, indent=2)
    print(f"[vlm] Saved scores to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score InternScenes-Gen scenes with a VLM based on rendered images."
    )
    parser.add_argument(
        "--converted-root",
        type=str,
        default="/home/user/jingwen/Data/scene_assets/InternScenes/InternScenes_Gen/Converted",
        help="Root directory where composed_scene.usd and renders are stored.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="internscenes-gen",
        help="Dataset name to record in the output JSON.",
    )
    parser.add_argument(
        "--room-type",
        type=str,
        required=True,
        help="Room type (e.g., bathroom, bedroom, livingroom).",
    )
    parser.add_argument(
        "--room-topology",
        type=str,
        default="single-room",
        help="Room topology description (e.g., single-room, multi-room).",
    )
    parser.add_argument(
        "--scene-ids",
        type=str,
        nargs="+",
        required=True,
        help="List of scene ids to score, e.g., bathroom/0 bathroom/1.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="vlm_scores",
        help="Relative directory under filter_test to store score JSON files.",
    )

    args = parser.parse_args()

    converted_root = Path(args.converted_root).resolve()
    output_root = (Path(__file__).resolve().parent / args.output_dir).resolve()

    for scene_id in args.scene_ids:
        try:
            room_type, scene_index = scene_id.split("/", 1)
        except ValueError as exc:  # noqa: BLE001
            raise ValueError(f"scene-id must be of form '<room_type>/<scene_index>', got: {scene_id}") from exc

        scene_dir = converted_root / room_type / scene_index
        usd_path = scene_dir / "composed_scene.usd"
        renders_dir = scene_dir / "renders"

        if not usd_path.exists():
            print(f"[vlm] WARNING: USD not found for scene {scene_id}, skipping: {usd_path}")
            continue

        out_path = output_root / f"{room_type}_{scene_index.replace('/', '_')}.json"
        try:
            score_single_scene(
                dataset=args.dataset,
                room_type=room_type,
                room_topology=args.room_topology,
                scene_id=scene_id,
                usd_path=usd_path,
                renders_dir=renders_dir,
                out_path=out_path,
            )
        except NotImplementedError as e:
            # Surface the placeholder hint clearly
            print(f"[vlm] ERROR: {e}")
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[vlm] ERROR scoring {scene_id}: {exc}")


if __name__ == "__main__":
    main()

