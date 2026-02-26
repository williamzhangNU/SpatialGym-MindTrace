#!/usr/bin/env python3
"""
VLM-based scoring for InternScenes-Gen navigation scenes.

Providers: --provider openai (GPT) or gemini. Install: pip install openai and/or google-generativeai.
Keys: OPENAI_API_KEY for OpenAI; GEMINI_API_KEY or GOOGLE_API_KEY for Gemini (env or .env or --api-key).

Convenience scripts (in same dir): run_vlm_gpt.sh, run_vlm_gemini.sh — pass same args, provider is set.

Output: vlm_scores/<room_type>/<scene_index>.json with dataset, room_type, room_topology, scene_id,
usd_path, scores (6 dimensions: score 1–10 + reason), overall_comment.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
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

'''  # duplicate of RUBRIC_TEXT
You are evaluating indoor scenes for a spatial navigation benchmark in Isaac Sim.

Each scene is a single indoor room rendered from three views:
- One top-down overview
- Two eye-level oblique views from opposite corners

Your goal is to evaluate whether this scene is suitable for testing spatial navigation ability.
Be strict and analytical. Do not give inflated scores.

The evaluation is divided into three categories:
1) Scene-Level (geometry + structural realism + overall perception)
2) Object-Level (object distribution and realism)
3) Navigation-Level (movement feasibility)

For each dimension:
- Provide a score from 1 to 10
- Provide a short, precise explanation (1 sentence)
- Base your judgment only on visible evidence
- If uncertain, mention the uncertainty
'''

# Dimension definitions only; role, task, and "be strict" are in the user prompt.
RUBRIC_TEXT = """
Evaluation is in three categories with six dimensions. For each: score 1–10, one short reason; judge only on visible evidence.

---------------------------------------
SCENE-LEVEL
---------------------------------------

1) Structural Complexity (1–10)
Evaluates spatial layout complexity.

Consider:
- Overall room geometry
- Presence of turns, alcoves, recesses, occlusions
- Variation in layout structure

Very simple box-like rooms should score low.
Extremely chaotic or unreadable layouts should not automatically score high.
Moderate, navigationally meaningful complexity is preferred.

(Note: This is not \"higher is always better\".)

2) Structural Plausibility (1–10)
Evaluates macro-level architectural realism.

Consider:
- Are walls closed and coherent?
- Are there floating elements (e.g., curtains without windows)?
- Are architectural structures physically consistent?

Higher score means more realistic and structurally coherent.

(This dimension should generally favor higher realism.)

3) Visual Clarity (1–10)
Evaluates perceptual readability of the scene.

Consider:
- Lighting quality and balance
- Color saturation and contrast
- Whether object boundaries are distinguishable
- Whether layout is easy to visually parse

Higher score means clearer and more interpretable.

---------------------------------------
OBJECT-LEVEL
---------------------------------------

4) Object Density (1–10)
Evaluates how crowded the scene is.

Consider:
- Overall amount of objects
- Whether the space is too sparse or overly cluttered

1–3: Extremely sparse
4–6: Realistic and balanced density (preferred)
7–10: Increasingly cluttered or densely packed

(Note: Moderate density is preferred. Both extremes are less ideal.)

5) Object Plausibility and Placement (1–10)
Evaluates whether objects are realistically placed.

Consider:
- Logical positioning
- Physical consistency (no intersections or floating)
- Semantic realism (furniture arranged in plausible ways)

Higher score means more realistic and coherent object placement.

---------------------------------------
NAVIGATION-LEVEL
---------------------------------------

6) Traversable Space (1–10)
Evaluates whether an agent could reasonably navigate the room.

Consider:
- Continuous walkable floor area
- Adequate turning space
- Avoidance of excessive blockage

Higher score means better navigability.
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

    # VLM only outputs scores + overall_comment; we fill in dataset, room_type, scene_id, usd_path ourselves.
    output_template = {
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

    room_type_label = room_type.replace("_", " ").strip() or "indoor"
    user_prompt = f"""
You are evaluating a **{room_type_label}** scene for a spatial navigation benchmark. Judge whether it is suitable for navigation and whether the layout, objects, and space are appropriate for this room type.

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
- Respond with a single JSON object containing only "scores" and "overall_comment". Do NOT include dataset, room_type, scene_id, or usd_path.
- Do NOT add any commentary outside the JSON.

The JSON must have exactly this structure:
{json.dumps(output_template, indent=2)}

Now produce your scores and reasons for this specific scene.
Remember:
- Be strict and consistent.
- Avoid overly generous scoring.
- Use the full 1–10 range when appropriate.
"""
    return user_prompt.strip()


###############################################################################
# VLM API (OpenAI + Gemini)
###############################################################################


def _encode_image(path: Path) -> str:
    """Return base64-encoded string for the image file."""
    with path.open("rb") as f:
        return base64.standard_b64encode(f.read()).decode("ascii")


def _image_bytes(path: Path) -> bytes:
    """Return raw bytes of the image file."""
    with path.open("rb") as f:
        return f.read()


def _extract_json_from_response(text: str) -> str:
    """Strip markdown code fences if present and return the JSON string."""
    text = text.strip()
    m = re.search(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text


def _call_openai(
    system_prompt: str,
    user_prompt: str,
    image_paths: List[Path],
    model: str,
    api_key: Optional[str],
) -> str:
    """Call OpenAI Chat Completions (GPT-4o etc.) with prompts and images."""
    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError("OpenAI: pip install openai") from e

    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key or not key.strip():
        raise ValueError("OPENAI_API_KEY is not set (env or --api-key).")

    client = OpenAI(api_key=key.strip())
    content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    for path in image_paths:
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        b64 = _encode_image(path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        max_tokens=2048,
    )
    raw = (response.choices[0].message.content or "").strip()
    return _extract_json_from_response(raw)


def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    image_paths: List[Path],
    model: str,
    api_key: Optional[str],
) -> str:
    """Call Google Gemini (gemini-1.5-flash etc.) with prompts and images."""
    try:
        import google.generativeai as genai
    except ImportError as e:
        raise ImportError("Gemini: pip install google-generativeai") from e

    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key or not key.strip():
        raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY is not set (env or --api-key).")

    genai.configure(api_key=key.strip())
    gemini_model = genai.GenerativeModel(model)

    full_user_text = f"{system_prompt}\n\n{user_prompt}"
    parts: List[Any] = [full_user_text]
    for path in image_paths:
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        # SDK expects inline_data with base64-encoded data
        b64 = _encode_image(path)
        parts.append({
            "inline_data": {"mime_type": "image/png", "data": b64},
        })

    response = gemini_model.generate_content(
        parts,
        generation_config=genai.types.GenerationConfig(max_output_tokens=2048),
    )
    if not response.text:
        raise RuntimeError("Gemini returned empty response.")
    return _extract_json_from_response(response.text.strip())


def call_vlm_api(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    image_paths: List[Path],
    model: str,
    api_key: Optional[str] = None,
) -> str:
    """
    Call a VLM (OpenAI or Gemini) with the given prompts and images.
    provider: "openai" | "gemini"
    Returns the raw JSON string from the model (after stripping markdown fences).
    """
    provider = provider.lower().strip()
    if provider == "openai" or provider == "gpt":
        return _call_openai(system_prompt, user_prompt, image_paths, model, api_key)
    if provider == "gemini":
        return _call_gemini(system_prompt, user_prompt, image_paths, model, api_key)
    raise ValueError(f"Unknown provider: {provider}. Use 'openai' or 'gemini'.")


###############################################################################
# Scoring pipeline
###############################################################################


def load_and_validate_scores(
    raw_json: str,
    dataset: str,
    room_type: str,
    room_topology: str,
    scene_id: str,
    usd_path: str,
) -> SceneScores:
    """Parse VLM output (scores + overall_comment only) and merge with our metadata."""
    data = json.loads(raw_json)
    required_top_keys = {"scores", "overall_comment"}
    missing = required_top_keys - set(data.keys())
    if missing:
        raise ValueError(f"Missing keys in VLM output: {missing}")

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

    return SceneScores(
        dataset=dataset,
        room_type=room_type,
        room_topology=room_topology,
        scene_id=scene_id,
        usd_path=usd_path,
        scores=scores,
        overall_comment=str(data["overall_comment"]).strip(),
    )


def score_single_scene(
    dataset: str,
    room_type: str,
    room_topology: str,
    scene_id: str,
    usd_path: Path,
    renders_dir: Path,
    out_path: Path,
    provider: str = "openai",
    model: str = "gpt-4o",
    api_key: Optional[str] = None,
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

    print(f"[vlm] Scoring scene {scene_id} (provider={provider}, model={model})")
    print(f"[vlm] Images: {[str(p) for p in image_paths]}")

    raw_json = call_vlm_api(
        provider=provider,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_paths=image_paths,
        model=model,
        api_key=api_key,
    )
    scores = load_and_validate_scores(
        raw_json,
        dataset=dataset,
        room_type=room_type,
        room_topology=room_topology,
        scene_id=scene_id,
        usd_path=str(usd_path),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(scores), f, indent=2, ensure_ascii=False)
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
        default=None,
        help="Room type when using --scene-ids (e.g., bathroom). Not needed with --scene-list.",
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
        default=None,
        help="List of scene ids to score, e.g., bathroom/0 bathroom/1. Ignored if --scene-list is set.",
    )
    parser.add_argument(
        "--scene-list",
        type=str,
        default=None,
        help="Path to a JSON scene list (e.g. internscenes_gen_scenes_bathroom.json). Each entry must have scene_id, room_type, room_topology; dataset optional. Overrides --scene-ids and uses per-scene room_type/room_topology.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="vlm_scores",
        help="Directory to store score JSONs; can be absolute or relative to script dir.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "gemini", "gpt"],
        default="openai",
        help="VLM provider: openai (GPT) or gemini.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name: for OpenAI e.g. gpt-4o (default); for Gemini e.g. gemini-1.5-flash (default).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (default: OPENAI_API_KEY for OpenAI, GEMINI_API_KEY or GOOGLE_API_KEY for Gemini).",
    )

    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass

    provider = "openai" if args.provider == "gpt" else args.provider
    model = args.model or ("gpt-4o" if provider == "openai" else "gemini-1.5-flash")

    if args.scene_list:
        path = Path(args.scene_list)
        if not path.exists():
            raise FileNotFoundError(f"Scene list not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            raise ValueError("Scene list JSON must be an array of scene entries.")
        scenes = []
        for i, entry in enumerate(raw):
            if not isinstance(entry, dict):
                raise ValueError(f"Scene list entry {i} must be an object.")
            sid = entry.get("scene_id")
            rt = entry.get("room_type")
            rtop = entry.get("room_topology", "single-room")
            ds = entry.get("dataset", args.dataset)
            if not sid:
                raise ValueError(f"Scene list entry {i} missing 'scene_id'.")
            if not rt:
                rt, _ = str(sid).split("/", 1) if "/" in str(sid) else (None, sid)
                if not rt:
                    raise ValueError(f"Scene list entry {i}: need 'room_type' or scene_id like 'room_type/index'.")
            scenes.append((str(sid), rt, rtop, ds))
        print(f"[vlm] Loaded {len(scenes)} scenes from {path}")
    elif args.scene_ids:
        if not args.room_type:
            raise ValueError("When using --scene-ids you must set --room-type (e.g., bathroom).")
        default_room_type = args.room_type
        default_topology = args.room_topology
        default_dataset = args.dataset
        scenes = []
        for scene_id in args.scene_ids:
            try:
                room_type, _ = scene_id.split("/", 1)
            except ValueError as exc:  # noqa: BLE001
                raise ValueError(f"scene-id must be of form '<room_type>/<scene_index>', got: {scene_id}") from exc
            scenes.append((scene_id, room_type, default_topology, default_dataset))
    else:
        raise ValueError("Provide either --scene-list <path> or --scene-ids id1 id2 ...")

    converted_root = Path(args.converted_root).resolve()
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = (Path(__file__).resolve().parent / out_dir).resolve()
    output_root = out_dir

    for scene_id, room_type, room_topology, dataset in scenes:
        scene_index = scene_id.split("/", 1)[1] if "/" in scene_id else scene_id
        scene_dir = converted_root / room_type / scene_index
        usd_path = scene_dir / "composed_scene.usd"
        renders_dir = scene_dir / "renders"

        if not usd_path.exists():
            print(f"[vlm] WARNING: USD not found for scene {scene_id}, skipping: {usd_path}")
            continue

        out_path = output_root / room_type / f"{scene_index}.json"
        try:
            score_single_scene(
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
        except Exception as exc:  # noqa: BLE001
            print(f"[vlm] ERROR scoring {scene_id}: {exc}")


if __name__ == "__main__":
    main()

