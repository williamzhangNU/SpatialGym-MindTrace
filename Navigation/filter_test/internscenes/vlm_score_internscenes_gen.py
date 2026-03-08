#!/usr/bin/env python3
"""
VLM-based scoring for InternScenes-Gen navigation scenes.

Pipeline (--stage):
  full    : One API call per scene: combined prompt returns binary (plausibility + color) and 6-dim scores.
            Save one JSON with: binary result, all 6 scores, avg_score_higher, difficulty.
  binary  : Plausibility + color only (1 call per scene). Output: <scene_id>_binary.json.
  rank    : Read existing score JSONs, sort by avg_score_higher, write ranked_list.json (no API).

Output layout: <output-dir>/<provider>/<room_type>/<scene_index>.json (full) or .../<scene_index>_binary.json.
Parse failures: full raw model response is saved to .../<scene_index>_raw_failed.txt for offline repair.

Tracking / no duplicate spend: Use --missing-only so only scenes with no .json and no _raw_failed.txt are scored;
scenes that already have either file are skipped and no extra API calls are made.

Four dimensions are "higher is better" (avg_score_higher): structural_plausibility, visual_clarity,
object_plausibility, traversable_space. Two are "moderate is better" (difficulty): structural_complexity,
object_density.

Providers: --provider openai (GPT) or gemini. Keys: OPENAI_API_KEY; GEMINI_API_KEY or GOOGLE_API_KEY.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


###############################################################################
# Constants: which dimensions for ranking vs difficulty
###############################################################################

# Used for ranking: average these and take higher.
HIGHER_IS_BETTER_DIMS = [
    "structural_plausibility",
    "visual_clarity",
    "object_plausibility",
    "traversable_space",
]
# Stored as difficulty metadata only (moderate is better).
MODERATE_IS_BETTER_DIMS = [
    "structural_complexity",
    "object_density",
]


###############################################################################
# Data structures
###############################################################################


@dataclass
class ScoreDetail:
    score: int
    reason: str


@dataclass
class BinaryCheckResult:
    """Result of plausibility + color binary checks."""
    dataset: str
    room_type: str
    scene_id: str
    usd_path: str
    plausibility_pass: bool
    plausibility_reason: str
    color_pass: bool
    color_reason: str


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

# Binary check: pass/fail only. Used as gate before running the full 6-dim rubric.
BINARY_CHECK_PROMPT = """
You are screening an indoor scene for a spatial navigation benchmark.

You must perform two binary checks based only on the three provided images:
- top-down view
- corner_ne view
- egocentric view

Your goal is to reject scenes that are clearly unrealistic or visually unsuitable for navigation evaluation.
---------------------------------------
1) PLAUSIBILITY CHECK
(pass = scene structure and object placement are physically and semantically plausible)

FAIL the scene if you observe any of the following:
- Floating objects or furniture not supported by the floor or walls
- Objects intersecting or embedded inside other objects in unrealistic ways
- Architectural inconsistencies (e.g., disconnected walls, impossible geometry)
- Curtains or window treatments on walls that have no window
- Furniture or objects placed in clearly impossible positions (e.g., bed on wall or ceiling)
- Any other layout that is clearly unrealistic or physically impossible

PASS only if the scene appears structurally coherent and physically plausible.
---------------------------------------
2) COLOR CHECK
(pass = colors and materials are suitable for navigation evaluation)

FAIL the scene if you observe:
- Floors or walls that are extremely dark (near black) and make the layout hard to see
- Extremely saturated or harsh color schemes that dominate the scene
- Very dense or chaotic patterns on walls or floors that strongly distract from perceiving the room layout

PASS only if the floors and walls have generally normal brightness and color, and the overall materials and textures do not significantly interfere with perceiving the scene layout.
---------------------------------------

Output format: return exactly one JSON object and nothing else.

{
  "plausibility_pass": true or false,
  "plausibility_reason": "One short sentence explaining the decision.",
  "color_pass": true or false,
  "color_reason": "One short sentence explaining the decision."
}
"""

# Combined output schema: binary + 6-dim in one JSON (one API call per scene).
FULL_OUTPUT_TEMPLATE = {
    "plausibility_pass": True,
    "plausibility_reason": "short phrase as reason",
    "color_pass": True,
    "color_reason": "short phrase as reason",
    "scores": {
        "structural_complexity": {"score": 7, "reason": "short phrase as reason"},
        "structural_plausibility": {"score": 8, "reason": "short phrase as reason"},
        "visual_clarity": {"score": 8, "reason": "short phrase as reason"},
        "object_density": {"score": 5, "reason": "short phrase as reason"},
        "object_plausibility": {"score": 7, "reason": "short phrase as reason"},
        "traversable_space": {"score": 8, "reason": "short phrase as reason"},
    },
    "overall_comment": "One short sentence summarizing the scene.",
}


def build_system_prompt() -> str:
    """Return the system-level instructions for the VLM."""
    return (
        "You are a careful and strict scene evaluator for indoor navigation benchmarks. "
        "You only respond with valid JSON according to the provided schema."
    )


def build_user_prompt_binary(
    dataset: str,
    room_type: str,
    scene_id: str,
    usd_path: str,
) -> str:
    """Build the user prompt for binary (plausibility + color) check only."""
    room_type_label = room_type.replace("_", " ").strip() or "indoor"
    return f"""
You are evaluating a **{room_type_label}** scene for a navigation benchmark. Based on the three images (top, corner_ne, egocentric), perform the two binary checks below.

Scene: dataset={dataset}, room_type={room_type}, scene_id={scene_id}, usd_path={usd_path}

{BINARY_CHECK_PROMPT}

Output only the JSON object with the four keys: plausibility_pass, plausibility_reason, color_pass, color_reason.
""".strip()


### final version of the prompt
def build_user_prompt_full(
    dataset: str,
    room_type: str,
    room_topology: str,
    scene_id: str,
    usd_path: str,
) -> str:
    """Build combined prompt: binary (plausibility + color) + 6-dim rubric. One JSON response. Task only, no usage/selection wording."""
    room_type_label = room_type.replace("_", " ").strip() or "indoor"
    return f"""
You are evaluating a **{room_type_label}** scene for a spatial navigation benchmark.
Judge whether it is suitable for navigation and whether the layout, objects, and space are appropriate.

You are given three RGB images of this scene:
- top: a top-down overview
- corner_ne: an oblique view from one corner
- egocentric: a human-eye-level view looking horizontally toward the room center

**Task:** (A) Do two binary checks. (B) Score six dimensions 1–10 with one short reason each.
And output one JSON object with the given structure exactly.

---------------------------------------
(A) Binary checks (pass/fail)
---------------------------------------
In this part, your goal is to reject scenes that are clearly unrealistic or visually unsuitable for navigation evaluation.

1) PLAUSIBILITY CHECK
(pass = scene structure and object placement are physically and semantically plausible)

FAIL the scene if you observe any of the following, e.g.
- Floating objects or furniture not supported by the floor or walls
- Objects intersecting or embedded inside other objects in unrealistic ways
- Architectural inconsistencies (e.g., disconnected walls, impossible geometry)
- Curtains or window treatments on walls that have no window
- Furniture or objects placed in clearly impossible positions (e.g., bed on wall or ceiling)
- Any other layout that is clearly unrealistic or physically impossible
PASS only if the scene appears structurally coherent and physically plausible.

2) COLOR CHECK
(pass = colors and materials are suitable for navigation evaluation)

FAIL the scene if you observe:
- Floors or walls that are extremely dark (e.g. near black) or visually heavy
- High-contrast repeating patterns on floors or walls (e.g., checkerboard, hex tiles, mosaic patterns)
- Very busy or highly detailed textures on floors or walls that create strong visual noise
- Strongly saturated or unusual colors on floors or walls
PASS only if the floors and walls have generally moderate brightness and relatively simple materials or patterns so the scene layout remains easy to perceive.

---------------------------------------
(B) Six dimensions (1–10 each, one short reason)
---------------------------------------
Use the following rubric to score the scene:
{RUBRIC_TEXT}

Finally, output one JSON object of part (A) and part (B) with the following structure exactly:
{json.dumps(FULL_OUTPUT_TEMPLATE, indent=2)}

Remember:
- Be strict and consistent.
- Avoid overly generous scoring.
- Use the full 1–10 range when appropriate.
- Only write short phrases less than one sentence in the reason field.
- Output exactly one JSON object following the above structure and nothing else. Do not add any commentary outside the JSON.
""".strip()


def build_user_prompt(
    dataset: str,
    room_type: str,
    room_topology: str,
    scene_id: str,
    usd_path: str,
) -> str:
    """Legacy: 6-dim rubric only (no binary). Not used by default pipeline; stage=full uses build_user_prompt_full."""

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
- egocentric: a human-eye-level view looking horizontally toward the room center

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
    """
    Try to robustly extract a JSON object from a model response.

    Handles:
    - Pure JSON
    - Markdown code fences with or without extra text around them
    - Extra explanatory text before/after the JSON
    """
    if not text:
        return ""
    text = text.strip()

    # 1) Prefer a fenced ```json ... ``` block anywhere in the text (capture first { to last } in block)
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.DOTALL)
    if m:
        block = m.group(1).strip()
        start = block.find("{")
        end = block.rfind("}")
        if start != -1 and end != -1 and start < end:
            return block[start : end + 1].strip()
        return block

    # 2) Fallback: take the first {...} region in the response
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and start < end:
        candidate = text[start : end + 1].strip()
        return candidate or text

    # 3) If response starts with ``` (e.g. truncated so no closing ```), strip and retry from first {
    text_clean = text.strip()
    if text_clean.startswith("```"):
        first_nl = text_clean.find("\n")
        if first_nl != -1:
            text_clean = text_clean[first_nl + 1 :].strip()
            start = text_clean.find("{")
            end = text_clean.rfind("}")
            if start != -1 and end != -1 and start < end:
                return text_clean[start : end + 1].strip()

    # 4) Last resort: return raw text (will likely fail json.loads and be logged)
    return text


def _repair_json(s: str) -> str:
    """Try to fix common invalid JSON from VLMs (trailing commas, stray commas after { or [)."""
    if not s or not s.strip():
        return s
    # Remove trailing comma before } or ]
    s = re.sub(r",\s*}", "}", s)
    s = re.sub(r",\s*]", "]", s)
    # Remove stray comma right after { or [ (e.g. "scores": { , "key": ...)
    s = re.sub(r"\{\s*,", "{", s)
    s = re.sub(r"\[\s*,", "[", s)
    return s


def _parse_json(json_str: str) -> Any:
    """Parse JSON string; strip ``` prefix, try repair, optionally json5. Raises on final failure."""
    if not json_str or not json_str.strip():
        raise ValueError("Empty or whitespace-only JSON string (model may have returned no JSON or was blocked).")
    s = json_str.strip()
    # Strip leading ```json or ``` so truncated markdown still parses
    if s.startswith("```"):
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1 :].strip()
    last_err = None
    repaired = _repair_json(s)
    for attempt_str in (s, repaired):
        try:
            return json.loads(attempt_str)
        except json.JSONDecodeError as e:
            last_err = e
    try:
        import json5
        return json5.loads(repaired)
    except ImportError:
        pass
    except Exception:
        pass
    preview = (json_str[:500] + "..." if len(json_str) > 500 else json_str)
    raise ValueError(f"Invalid JSON ({last_err}). Preview: {preview!r}") from last_err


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
        max_tokens=8192,  # 4096 suitable， 2048 only suitable for half
    )
    return (response.choices[0].message.content or "").strip()


def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    image_paths: List[Path],
    model: str,
    api_key: Optional[str],
) -> str:
    """Call Google Gemini (gemini-2.5-flash etc.) with prompts and images."""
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
        generation_config=genai.types.GenerationConfig(max_output_tokens=8192),
    )
    if not response.text:
        raise RuntimeError("Gemini returned empty response.")
    return response.text.strip()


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
    Returns the full raw response text from the model (caller should use _extract_json_from_response before parsing).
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
    data = _parse_json(raw_json)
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


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v)


def load_and_validate_binary(
    raw_json: str,
    dataset: str,
    room_type: str,
    scene_id: str,
    usd_path: str,
) -> BinaryCheckResult:
    """Parse VLM output for binary check (plausibility + color)."""
    data = _parse_json(raw_json)
    for key in ("plausibility_pass", "plausibility_reason", "color_pass", "color_reason"):
        if key not in data:
            raise ValueError(f"Missing key '{key}' in binary check output.")
    return BinaryCheckResult(
        dataset=dataset,
        room_type=room_type,
        scene_id=scene_id,
        usd_path=usd_path,
        plausibility_pass=_to_bool(data["plausibility_pass"]),
        plausibility_reason=str(data["plausibility_reason"]).strip(),
        color_pass=_to_bool(data["color_pass"]),
        color_reason=str(data["color_reason"]).strip(),
    )


def load_and_validate_full(
    raw_json: str,
    dataset: str,
    room_type: str,
    room_topology: str,
    scene_id: str,
    usd_path: str,
) -> Tuple[BinaryCheckResult, SceneScores]:
    """Parse combined VLM output: binary + 6-dim scores. Returns (binary_result, scores_result)."""
    data = _parse_json(raw_json)
    for key in ("plausibility_pass", "plausibility_reason", "color_pass", "color_reason", "scores", "overall_comment"):
        if key not in data:
            raise ValueError(f"Missing key '{key}' in combined output.")
    binary = BinaryCheckResult(
        dataset=dataset,
        room_type=room_type,
        scene_id=scene_id,
        usd_path=usd_path,
        plausibility_pass=_to_bool(data["plausibility_pass"]),
        plausibility_reason=str(data["plausibility_reason"]).strip(),
        color_pass=_to_bool(data["color_pass"]),
        color_reason=str(data["color_reason"]).strip(),
    )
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
            raise ValueError(f"Missing score key '{key}' in combined output.")
        entry = scores_dict_raw[key]
        if not isinstance(entry, dict):
            raise ValueError(f"Score entry for '{key}' must be an object.")
        score = entry.get("score")
        reason = entry.get("reason", "")
        if not isinstance(score, int) or not (1 <= score <= 10):
            raise ValueError(f"Score for '{key}' must be an integer 1–10.")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Reason for '{key}' must be a non-empty string.")
        scores[key] = ScoreDetail(score=score, reason=reason.strip())
    scene_scores = SceneScores(
        dataset=dataset,
        room_type=room_type,
        room_topology=room_topology,
        scene_id=scene_id,
        usd_path=usd_path,
        scores=scores,
        overall_comment=str(data["overall_comment"]).strip(),
    )
    return binary, scene_scores


def score_binary_single_scene(
    dataset: str,
    room_type: str,
    scene_id: str,
    usd_path: Path,
    renders_dir: Path,
    out_path: Path,
    provider: str = "openai",
    model: str = "gpt-4o",
    api_key: Optional[str] = None,
) -> None:
    """Run binary (plausibility + color) check for one scene; save to out_path (_binary.json)."""
    image_paths = [
        renders_dir / "top.png",
        renders_dir / "corner_ne.png",
        renders_dir / "egocentric.png",
    ]
    for p in image_paths:
        if not p.exists():
            raise FileNotFoundError(f"Render image not found: {p}")

    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt_binary(
        dataset=dataset,
        room_type=room_type,
        scene_id=scene_id,
        usd_path=str(usd_path),
    )

    print(f"[vlm] Binary check scene {scene_id} (provider={provider}, model={model})")
    raw_response = call_vlm_api(
        provider=provider,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_paths=image_paths,
        model=model,
        api_key=api_key,
    )
    raw_json = _extract_json_from_response(raw_response)
    result = load_and_validate_binary(
        raw_json,
        dataset=dataset,
        room_type=room_type,
        scene_id=scene_id,
        usd_path=str(usd_path),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2, ensure_ascii=False)
    print(f"[vlm] Saved binary result to {out_path} (plausibility={result.plausibility_pass}, color={result.color_pass})")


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
    """Legacy: 6-dim only, one call. Not used by default pipeline; stage=full uses score_single_scene_full (binary+6-dim in one call)."""
    image_paths = [
        renders_dir / "top.png",
        renders_dir / "corner_ne.png",
        renders_dir / "egocentric.png",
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

    raw_response = call_vlm_api(
        provider=provider,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_paths=image_paths,
        model=model,
        api_key=api_key,
    )
    raw_json = _extract_json_from_response(raw_response)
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


def _scores_to_avg_and_difficulty(scores: Dict[str, ScoreDetail]) -> Tuple[float, Dict[str, int]]:
    """Compute avg of 4 higher-is-better dims and dict of 2 moderate (difficulty)."""
    higher = [scores[k].score for k in HIGHER_IS_BETTER_DIMS if k in scores]
    avg = sum(higher) / len(higher) if higher else 0.0
    difficulty = {}
    for k in MODERATE_IS_BETTER_DIMS:
        if k in scores:
            difficulty[k] = scores[k].score
    return round(avg, 2), difficulty


def score_single_scene_full(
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
    """
    One API call: combined prompt returns binary + 6-dim. Save one JSON with
    binary result, all 6 scores, avg_score_higher, and difficulty.
    """
    image_paths = [
        renders_dir / "top.png",
        renders_dir / "corner_ne.png",
        renders_dir / "egocentric.png",
    ]
    for p in image_paths:
        if not p.exists():
            raise FileNotFoundError(f"Render image not found: {p}")

    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt_full(
        dataset=dataset,
        room_type=room_type,
        room_topology=room_topology,
        scene_id=scene_id,
        usd_path=str(usd_path),
    )
    print(f"[vlm] Scene {scene_id} (1 call: binary + 6-dim) provider={provider}, model={model}")
    raw_response = call_vlm_api(
        provider=provider,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_paths=image_paths,
        model=model,
        api_key=api_key,
    )
    raw_json = _extract_json_from_response(raw_response)
    try:
        binary_result, scores_result = load_and_validate_full(
            raw_json,
            dataset=dataset,
            room_type=room_type,
            room_topology=room_topology,
            scene_id=scene_id,
            usd_path=str(usd_path),
        )
    except (ValueError, json.JSONDecodeError) as e:
        # Save full raw model output for offline repair / debugging (not just extracted snippet)
        raw_failed_path = out_path.parent / f"{out_path.stem}_raw_failed.txt"
        try:
            raw_failed_path.write_text(raw_response, encoding="utf-8")
            print(f"[vlm] Saved full raw response to {raw_failed_path} for offline repair")
        except Exception:
            pass
        raise
    avg_higher, difficulty = _scores_to_avg_and_difficulty(scores_result.scores)
    scores_dict = {k: asdict(v) for k, v in scores_result.scores.items()}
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
        "scores": scores_dict,
        "overall_comment": scores_result.overall_comment,
        "avg_score_higher": avg_higher,
        "difficulty": difficulty,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)
    print(f"[vlm] Saved to {out_path} (plausibility={binary_result.plausibility_pass}, color={binary_result.color_pass}, avg_higher={avg_higher})")


def run_rank_stage(scores_dir: Path, output_rank_path: Path) -> None:
    """
    Read all score JSONs (exclude *_binary.json). Use avg_score_higher from file if present,
    else compute from scores. Sort by avg_score_higher descending, write ranked list.
    """
    scores_dir = scores_dir.resolve()
    if not scores_dir.is_dir():
        raise FileNotFoundError(f"Scores directory not found: {scores_dir}")

    entries: List[Dict[str, Any]] = []
    for room_type_dir in sorted(scores_dir.iterdir()):
        if not room_type_dir.is_dir():
            continue
        rt = room_type_dir.name
        for p in sorted(room_type_dir.iterdir()):
            if not p.suffix == ".json" or p.stem.endswith("_binary"):
                continue
            try:
                with p.open("r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"[rank] Skip {p}: {e}")
                continue
            scores_dict = data.get("scores") or {}
            # Use stored avg_score_higher if present (from full-stage output), else compute
            if "avg_score_higher" in data and isinstance(data["avg_score_higher"], (int, float)):
                avg_higher = float(data["avg_score_higher"])
            else:
                higher_scores = []
                for k in HIGHER_IS_BETTER_DIMS:
                    if k in scores_dict and isinstance(scores_dict[k], dict):
                        s = scores_dict[k].get("score")
                        if isinstance(s, (int, float)):
                            higher_scores.append(int(s))
                if len(higher_scores) != len(HIGHER_IS_BETTER_DIMS):
                    print(f"[rank] Skip {p}: missing higher-is-better scores")
                    continue
                avg_higher = sum(higher_scores) / len(higher_scores)
            difficulty = data.get("difficulty") or {}
            if not difficulty and scores_dict:
                for k in MODERATE_IS_BETTER_DIMS:
                    if k in scores_dict and isinstance(scores_dict[k], dict):
                        difficulty[k] = scores_dict[k].get("score")

            scene_id = data.get("scene_id") or f"{rt}/{p.stem}"
            entries.append({
                "scene_id": scene_id,
                "room_type": rt,
                "avg_score_higher": round(avg_higher, 2),
                "difficulty": difficulty,
                "plausibility_pass": data.get("plausibility_pass"),
                "color_pass": data.get("color_pass"),
                "scores_full": scores_dict,
                "overall_comment": data.get("overall_comment", ""),
            })

    entries.sort(key=lambda x: x["avg_score_higher"], reverse=True)
    output_rank_path.parent.mkdir(parents=True, exist_ok=True)
    with output_rank_path.open("w", encoding="utf-8") as f:
        json.dump({"ranked": entries}, f, indent=2, ensure_ascii=False)
    print(f"[rank] Wrote {len(entries)} scenes to {output_rank_path} (sorted by avg of {HIGHER_IS_BETTER_DIMS})")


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
        help="Directory to store score JSONs (or, for stage=rank, directory to read full scores from).",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["binary", "full", "rank"],
        default="full",
        help="full: binary + 6-dim per scene, one JSON with avg_score_higher and difficulty; binary: only binary; rank: sort by avg, no API.",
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
        default="openai",
        help="VLM provider: openai (GPT) or gemini.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name: for OpenAI e.g. gpt-4o (default); for Gemini e.g. gemini-2.5-flash (default).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (default: OPENAI_API_KEY for OpenAI, GEMINI_API_KEY or GOOGLE_API_KEY for Gemini).",
    )
    parser.add_argument(
        "--missing-only",
        action="store_true",
        help="When scoring (binary or full): only run for scenes that do not yet have an output JSON (re-run failed/missing).",
    )

    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass

    provider = "openai" if args.provider == "gpt" else args.provider
    model = args.model or ("gpt-4o" if provider == "openai" else "gemini-2.5-flash")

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

    # Stage: rank — no VLM calls, just read existing score JSONs and output ranked list
    if args.stage == "rank":
        rank_out = args.rank_output
        if not rank_out:
            rank_out = str(output_root / "ranked_list.json")
        run_rank_stage(output_root, Path(rank_out))
        return

    # Optional: only score scenes that do not yet have a successful .json (retry raw_failed; no duplicate API for success)
    if args.missing_only:
        missing = []
        for scene_id, room_type, room_topology, dataset in scenes:
            scene_index = scene_id.split("/", 1)[1] if "/" in scene_id else scene_id
            if args.stage == "binary":
                out_path = output_root / room_type / f"{scene_index}_binary.json"
                skip = out_path.exists()
            else:
                out_path = output_root / room_type / f"{scene_index}.json"
                skip = out_path.exists()
            if not skip:
                missing.append((scene_id, room_type, room_topology, dataset))
        scenes = missing
        print(f"[vlm] --missing-only: {len(scenes)} scenes to run (skipped: already have .json)")

    for scene_id, room_type, room_topology, dataset in scenes:
        scene_index = scene_id.split("/", 1)[1] if "/" in scene_id else scene_id
        scene_dir = converted_root / room_type / scene_index
        usd_path = scene_dir / "composed_scene.usd"
        renders_dir = scene_dir / "renders"

        if not usd_path.exists():
            print(f"[vlm] WARNING: USD not found for scene {scene_id}, skipping: {usd_path}")
            continue

        if args.stage == "binary":
            out_path = output_root / room_type / f"{scene_index}_binary.json"
            try:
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
            except Exception as exc:  # noqa: BLE001
                print(f"[vlm] ERROR binary check {scene_id}: {exc}")
        else:
            # stage == "full": binary + 6-dim for each scene, one JSON with avg_score_higher and difficulty
            out_path = output_root / room_type / f"{scene_index}.json"
            try:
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
            except Exception as exc:  # noqa: BLE001
                print(f"[vlm] ERROR scoring {scene_id}: {exc}")


if __name__ == "__main__":
    main()

