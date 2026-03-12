import argparse
import json
import os
import re
import sys

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGES_DIR = os.path.join(SCRIPT_DIR, "render_images")
DEFAULT_OUT_JSON = os.path.join(SCRIPT_DIR, "select_object_results.json")
DEFAULT_CATEGORY_JSON = os.path.join(SCRIPT_DIR, "category.json")

GEMINI_MODEL = "gemini-2.5-flash"

PROMPT_TEMPLATE = """You are evaluating a 3D-rendered object for a single-object dataset. You are given **three images**: view0, view1, and view2 — they are three different viewpoints of the **same object**.

**Context**: Each image may show coordinate axes (X/Y/Z arrows or lines) for reference only — **ignore the axes; they do not count as an object**. Only evaluate the main 3D object (the mesh) across all three views.

Look at all three images and:

1) **Object category**: The category MUST be exactly one of the following (use the word exactly as written): {category_list}
   If the object does not match any of these, use "unknown".

2) **Pass / Fail**: Decide whether this sample should be **accepted** (true) or **rejected** (false) for a clean single-object dataset. Accept only if ALL of the following hold:
   - The main object (ignore axes) has a **regular, well-defined shape** (not broken, overly abstract, blurry, transparent, or messy).
   - The **category is clear and unambiguous** (not a vague or mixed object).
   - Aside from the reference axes, the image shows **exactly one object** (no multi-object scenes, no composite or merged objects).
   - IMPORTANT: If the category you output is \"unknown\", then \"pass\" MUST be false (the sample must be rejected).

Output your answer as exactly one valid JSON object, with no other text or markdown:
{{"category": "<category>", "pass": <true or false>, "reason": "<brief explanation in one sentence>"}}

Example: {{"category": "chair", "pass": true, "reason": "Single clear chair with regular shape; axes are reference only."}}
"""


def load_categories(category_json_path: str) -> list:
    """从 category.json 加载类别列表；文件不存在或格式不对时返回空列表。"""
    path = os.path.abspath(category_json_path)
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    if isinstance(data, list):
        return [str(x).strip() for x in data if x]
    return []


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


def analyze_three_views(client, model: str, image_paths: list, prompt: str) -> dict:
    """Call Gemini with three images (view0, view1, view2); return dict with category, pass, reason."""
    from google.genai import types

    contents = [prompt]
    for path in image_paths:
        with open(path, "rb") as f:
            contents.append(types.Part.from_bytes(data=f.read(), mime_type="image/png"))

    response = client.models.generate_content(
        model=model,
        contents=contents,
    )
    text = response.text if hasattr(response, "text") and response.text else str(response)
    parsed = extract_json_from_response(text)
    category = str(parsed.get("category", "unknown")).strip() or "unknown"
    passed = bool(parsed.get("pass", False))
    # 只要类别是 unknown，则强制判为不通过
    if category.lower() == "unknown":
        passed = False
    return {
        "category": category,
        "pass": passed,
        "reason": parsed.get("reason", "") or text[:200],
    }


def main():
    parser = argparse.ArgumentParser(description="Filter render_images with Gemini; save JSON.")
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR, help="Directory of PNG images")
    parser.add_argument("--out", default=DEFAULT_OUT_JSON, help="Output JSON path")
    parser.add_argument("--category-json", default=DEFAULT_CATEGORY_JSON, help="Category list JSON (from get_category)")
    parser.add_argument("--limit", type=int, default=0, help="Max images to process (0 = all)")
    args = parser.parse_args()

    api_key = get_api_key()
    if not api_key:
        print("Error: Set GEMINI_API_KEY or ensure test_api.GEMINI_API_KEY is set.", file=sys.stderr)
        sys.exit(1)

    # 从 category.json 加载类别
    categories = load_categories(args.category_json)
    if not categories:
        print("Warning: No categories loaded from category.json; prompt will allow any category.", file=sys.stderr)
    category_list = ", ".join(sorted(categories)) if categories else "unknown (use if no other fits)"
    prompt = PROMPT_TEMPLATE.format(category_list=category_list)

    images_dir = os.path.abspath(args.images_dir)
    if not os.path.isdir(images_dir):
        print(f"Error: Not a directory: {images_dir}", file=sys.stderr)
        sys.exit(1)

    # 与 render.py 一致：render_images/{stem}/view0.png, view1.png, view2.png；需 3 个视角都在
    def has_three_views(stem):
        d = os.path.join(images_dir, stem)
        return (
            os.path.isdir(d)
            and os.path.isfile(os.path.join(d, "view0.png"))
            and os.path.isfile(os.path.join(d, "view1.png"))
            and os.path.isfile(os.path.join(d, "view2.png"))
        )

    all_stems = sorted([d for d in os.listdir(images_dir) if has_three_views(d)])
    if args.limit > 0:
        all_stems = all_stems[: args.limit]

    # 若已有筛选结果 JSON，读取并只处理尚未出现的 stem
    out_path = os.path.abspath(args.out)
    existing_results = []
    if os.path.isfile(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                old_data = json.load(f)
            existing_results = old_data.get("results", [])
            done_ids = {r.get("image_id") for r in existing_results if r.get("image_id")}
            stems = [s for s in all_stems if s not in done_ids]
            print(f"Resume: found {len(existing_results)} existing results in {out_path}, {len(stems)} left to process.")
        except Exception as e:
            print(f"Warning: Could not load existing {out_path}: {e}. Starting from scratch.")
            stems = all_stems
    else:
        stems = all_stems

    if not stems:
        print(f"No new objects to process (all {len(all_stems)} already in results or no folders).")
        return

    from google import genai
    client = genai.Client(api_key=api_key)

    results = list(existing_results)
    for i, stem in enumerate(stems):
        paths = [
            os.path.join(images_dir, stem, "view0.png"),
            os.path.join(images_dir, stem, "view1.png"),
            os.path.join(images_dir, stem, "view2.png"),
        ]
        print(f"[{i+1}/{len(stems)}] {stem} (view0, view1, view2) ... ", end="", flush=True)
        try:
            row = analyze_three_views(client, GEMINI_MODEL, paths, prompt)
            row["image_id"] = stem
            row["image_path"] = f"{stem}/view0,view1,view2"
            results.append(row)
            print(f"category={row['category']} pass={row['pass']}")
        except Exception as e:
            print(f"Error: {e}")
            results.append({
                "image_id": stem,
                "image_path": f"{stem}/view0,view1,view2",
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

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)

        print(f"\nWrote {out_path} (passed: {out_data['passed']}/{out_data['total']})")


if __name__ == "__main__":
    main()
