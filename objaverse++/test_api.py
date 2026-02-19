#!/usr/bin/env python3
"""测试 Google Gemini / OpenAI GPT 图片输入

依赖: pip install google-genai openai
"""

import base64

GEMINI_API_KEY = "AIzaSyC23AFP3YHqYZvvea1HVzAif1GYHfUcS1Q"
OPENAI_API_KEY = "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"
GEMINI_MODEL = "gemini-2.5-flash"

TEST_IMAGE_PATH = "/home/user/SpatialGym/mental_rotation_output/20260218_161313_random_shape_seed40/after_rotation.png"
IMAGE_PROMPT = "请用一句话描述这张图片的内容。"


def test_gemini_image():
    """测试 Gemini 图片输入"""
    print("=" * 50)
    print("测试 Google Gemini API（图片输入）")
    print("=" * 50)
    try:
        from google import genai
        from google.genai import types
        with open(TEST_IMAGE_PATH, "rb") as f:
            image_bytes = f.read()
        print(f"模型: {GEMINI_MODEL}")
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                IMAGE_PROMPT,
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
            ],
        )
        text = response.text if hasattr(response, "text") and response.text else str(response)
        print(f"回复: {text}")
        print("Gemini 图片 API 测试通过 ✓")
        return True
    except Exception as e:
        print(f"Gemini 图片 API 测试失败: {e}")
        return False


def test_gpt_image():
    """测试 GPT 图片输入"""
    print("\n" + "=" * 50)
    print("测试 OpenAI GPT API（图片输入）")
    print("=" * 50)
    try:
        from openai import OpenAI
        with open(TEST_IMAGE_PATH, "rb") as f:
            image_bytes = f.read()
        b64 = base64.b64encode(image_bytes).decode("ascii")
        data_url = f"data:image/png;base64,{b64}"
        print(f"模型: gpt-4o-mini")
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": IMAGE_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            max_tokens=200,
        )
        text = response.choices[0].message.content
        print(f"回复: {text}")
        print("GPT 图片 API 测试通过 ✓")
        return True
    except Exception as e:
        print(f"GPT 图片 API 测试失败: {e}")
        return False


if __name__ == "__main__":
    ok_gemini = test_gemini_image()
    ok_gpt = test_gpt_image()
    print("\n" + "=" * 50)
    print(f"汇总: Gemini图={'通过' if ok_gemini else '失败'}, GPT图={'通过' if ok_gpt else '失败'}")
    print("=" * 50)
