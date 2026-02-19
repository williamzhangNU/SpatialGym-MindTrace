import argparse
import json
import os
import re
import sys

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGES_DIR = os.path.join(SCRIPT_DIR, "render_images")
DEFAULT_OUT_JSON = os.path.join(SCRIPT_DIR, "select_object_results.json")

GEMINI_MODEL = "gemini-2.5-flash"

PROMPT = """You are evaluating a 3D-rendered object image for a single-object dataset.

Look at the image and:

1) **Object category**: Identify the primary object category (e.g. chair, cup, car, table, lamp, animal, plant, toy, tool, vehicle, furniture, appliance). Use a short, common noun. If unclear, use "unknown".

2) **Pass / Fail**: Decide whether this sample should be **accepted** (true) or **rejected** (false) for a clean single-object dataset. Accept only if ALL of the following hold:
   - The object has a **regular, well-defined shape** (not broken, overly abstract, blurry, or messy).
   - The **category is clear and unambiguous** (not a vague or mixed object).
   - The image shows **exactly one object** (no multi-object scenes, no composite or merged objects).

Output your answer as exactly one valid JSON object, with no other text or markdown:
{"category": "<category>", "pass": <true or false>, "reason": "<brief explanation in one sentence>"}

Example: {"category": "chair", "pass": true, "reason": "Single clear chair with regular shape."}
"""


def get_api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        if SCRIPT_DIR not in sys.path:
            sys.path.insert(0, SCRIPT_DIR)
        import test_api
        return getattr(test_api, "GEMINI_API_KEY", "") or ""
    except Exception:
        pass
    return ""


def extract_json_from_response(text: str) -> dict:
    """Parse JSON from model response, optionally inside ```json ... ```."""
    if not text or not text.strip():
        return {}
    text = text.strip()
    # Strip markdown code block if present
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find first {...}
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def analyze_image(client, model: str, image_path: str, prompt: str) -> dict:
    """Call Gemini with one image; return dict with category, pass, reason (and raw if needed)."""
    from google import genai
    from google.genai import types

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    response = client.models.generate_content(
        model=model,
        contents=[
            prompt,
            types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
        ],
    )
    text = response.text if hasattr(response, "text") and response.text else str(response)
    parsed = extract_json_from_response(text)
    out = {
        "category": parsed.get("category", "unknown"),
        "pass": bool(parsed.get("pass", False)),
        "reason": parsed.get("reason", "") or text[:200],
    }
    return out


def main():
    parser = argparse.ArgumentParser(description="Filter render_images with Gemini; save JSON.")
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR, help="Directory of PNG images")
    parser.add_argument("--out", default=DEFAULT_OUT_JSON, help="Output JSON path")
    parser.add_argument("--limit", type=int, default=0, help="Max images to process (0 = all)")
    args = parser.parse_args()

    api_key = get_api_key()
    if not api_key:
        print("Error: Set GEMINI_API_KEY or ensure test_api.GEMINI_API_KEY is set.", file=sys.stderr)
        sys.exit(1)

    images_dir = os.path.abspath(args.images_dir)
    if not os.path.isdir(images_dir):
        print(f"Error: Not a directory: {images_dir}", file=sys.stderr)
        sys.exit(1)

    paths = sorted(
        [os.path.join(images_dir, f) for f in os.listdir(images_dir) if f.lower().endswith(".png")]
    )
    if args.limit > 0:
        paths = paths[: args.limit]

    if not paths:
        print(f"No PNG files in {images_dir}")
        return

    from google import genai
    client = genai.Client(api_key=api_key)

    results = []
    for i, path in enumerate(paths):
        stem = os.path.splitext(os.path.basename(path))[0]
        print(f"[{i+1}/{len(paths)}] {os.path.basename(path)} ... ", end="", flush=True)
        try:
            row = analyze_image(client, GEMINI_MODEL, path, PROMPT)
            row["image_id"] = stem
            row["filename"] = os.path.basename(path)
            results.append(row)
            print(f"category={row['category']} pass={row['pass']}")
        except Exception as e:
            print(f"Error: {e}")
            results.append({
                "image_id": stem,
                "filename": os.path.basename(path),
                "category": "unknown",
                "pass": False,
                "reason": str(e),
            })

        out_data = {
            "model": GEMINI_MODEL,
            "images_dir": images_dir,
            "total": len(results),
            "passed": sum(1 for r in results if r.get("pass")),
            "results": results,
        }

        out_path = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)

    print(f"\nWrote {out_path} (passed: {out_data['passed']}/{out_data['total']})")


if __name__ == "__main__":
    main()
