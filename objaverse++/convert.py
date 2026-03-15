"""
根据 objaverse++/select_object_results.json 的筛选结果，将通过筛选（"pass": true）
的 Objaverse++ 物体：

1. 确保对应 GLB/USD 模型存在（若本地没有则通过 objaverse 下载到 downloaded_glbs）
2. 使用 omni.kit.asset_converter 转为 USD，保存到 objaverse++/select_objects/<image_id>.usd
3. 不再渲染新图片，而是从 render_images 中复制该物体的第一张视角图片到
   objaverse++/select_objects/<image_id>.png
"""

import argparse
import asyncio
import json
import os
import shutil
from typing import List, Optional, Tuple

from isaacsim import SimulationApp

try:
    import objaverse  # type: ignore
except Exception:
    objaverse = None  # type: ignore


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="根据筛选结果将 Objaverse++ 物体转为 USD，并从 render_images 复制第一张图片"
    )
    parser.add_argument(
        "--results-json",
        default=None,
        help="筛选结果 JSON 路径，默认 objaverse++/select_object_results.json",
    )
    parser.add_argument(
        "--glb-dir",
        default=None,
        help="存放 .glb/.usd 的目录，默认 objaverse++/downloaded_glbs",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help="渲染图片根目录，默认使用 JSON 里的 images_dir 字段",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="USD 和拷贝图片输出目录，默认 objaverse++/select_objects",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="无头模式运行（默认开启）",
    )
    parser.add_argument(
        "--no-headless",
        dest="headless",
        action="store_false",
        help="打开 GUI（一般不需要）",
    )
    return parser.parse_args()


ARGS = _parse_args()

# 路径设置
script_dir = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSON = os.path.abspath(
    ARGS.results_json or os.path.join(script_dir, "select_object_results.json")
)
GLB_DIR = os.path.abspath(ARGS.glb_dir or os.path.join(script_dir, "downloaded_glbs"))
OUT_DIR = os.path.abspath(ARGS.out_dir or os.path.join(script_dir, "select_objects"))
os.makedirs(OUT_DIR, exist_ok=True)


def _find_asset_path(image_id: str) -> Optional[str]:
    """根据 image_id 在 GLB_DIR 中寻找对应资产文件。"""
    candidates = [f"{image_id}{ext}" for ext in (".glb", ".usd", ".usda", ".usdc")]
    for fn in candidates:
        p = os.path.join(GLB_DIR, fn)
        if os.path.isfile(p):
            return p
    return None


def _ensure_asset_available(image_id: str) -> Optional[str]:
    """
    确保本地存在对应资产文件：
    1. 先在 GLB_DIR 中查找
    2. 如未找到且安装了 objaverse，则通过官方 API 下载并复制到 GLB_DIR
    """
    asset_path = _find_asset_path(image_id)
    if asset_path:
        return asset_path

    if objaverse is None:
        print(f"[警告] 找不到本地模型且未安装 objaverse，跳过: {image_id}")
        return None

    try:
        print(f"  本地未找到 {image_id}，尝试通过 objaverse 下载...")
        downloaded = objaverse.load_objects(
            uids=[image_id],
            download_processes=1,
        )
        if image_id not in downloaded:
            print(f"  objaverse 返回结果中没有 {image_id}，跳过。")
            return None
        local_path = downloaded[image_id]
        os.makedirs(GLB_DIR, exist_ok=True)
        filename = os.path.basename(local_path)
        dest_path = os.path.join(GLB_DIR, filename)
        shutil.copy2(local_path, dest_path)
        print(f"  已下载并保存到: {dest_path}")
    except Exception as e:
        print(f"  通过 objaverse 下载 {image_id} 失败: {e}")
        return None

    return _find_asset_path(image_id)


async def _convert_one_async(src: str, dst: str) -> bool:
    """使用 omni.kit.asset_converter 将单个资产转换为 USD。"""
    # 延迟导入，确保 SimulationApp 已经创建并初始化 Kit
    import omni.kit.asset_converter as asset_converter  # type: ignore

    mgr = asset_converter.get_instance()

    def _progress(step: int, total: int):
        if total > 0:
            print(f"    转换进度: {step}/{total}", end="\r")

    ctx = asset_converter.AssetConverterContext()
    ctx.embed_textures = True
    ctx.ignore_animations = True
    ctx.ignore_camera = False
    ctx.ignore_light = False

    task = mgr.create_converter_task(src, dst, _progress, ctx)
    success = await task.wait_until_finished()
    if not success:
        print(f"\n    转换失败: {task.get_error_message()}")
    else:
        print(f"\n    转换完成: {dst}")
    return success


def _convert_assets_to_usd(pairs: List[Tuple[str, str]]) -> None:
    """同步包装，将 (src, dst) 列表转换为 USD。"""
    if not pairs:
        return

    async def _runner():
        for src, dst in pairs:
            print(f"  [USD] {os.path.basename(src)} -> {dst}")
            if os.path.exists(dst):
                print("    已存在，跳过。")
                continue
            ok = await _convert_one_async(src, dst)
            if not ok:
                print(f"    警告：{src} 转换失败。")

    loop = asyncio.get_event_loop()
    loop.run_until_complete(_runner())


def _get_first_view_image_path(images_root: str, image_path_field: str) -> Optional[str]:
    """
    解析 JSON 中的 image_path 字段，返回第一张视角图片的真实路径。
    例如：
    - images_root = "/.../render_images"
    - image_path_field = "000074a3.../view0,view1,view2"
    则返回 "/.../render_images/000074a3.../view0.png"
    """
    if not image_path_field:
        return None
    try:
        folder, views_str = image_path_field.split("/", 1)
        first_view = views_str.split(",")[0]
        return os.path.join(images_root, folder, f"{first_view}.png")
    except Exception:
        return None


def main() -> None:
    if not os.path.isfile(RESULTS_JSON):
        print(f"未找到筛选结果 JSON: {RESULTS_JSON}")
        return

    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    if not isinstance(results, list):
        print("JSON 中的 'results' 字段格式不正确。")
        return

    # 确定渲染图片根目录
    images_root = ARGS.images_dir or data.get("images_dir")
    if not images_root:
        print("未在 JSON 中找到 images_dir 且未通过参数指定 --images-dir。")
        return
    images_root = os.path.abspath(images_root)

    selected = [r for r in results if r.get("pass") is True]
    print(f"总结果数: {len(results)}, 通过数: {len(selected)}")

    # 先确保模型并记录需要转换的 (src, dst)
    asset_pairs: List[Tuple[str, str]] = []
    copy_pairs: List[Tuple[str, str]] = []  # (src_img, dst_img)

    for r in selected:
        image_id = r.get("image_id")
        if not image_id:
            continue

        # 1) 模型文件
        asset_path = _ensure_asset_available(image_id)
        if not asset_path:
            print(f"[跳过] 无法获得资产文件，对应 image_id: {image_id}")
            continue
        usd_out = os.path.join(OUT_DIR, f"{image_id}.usd")
        asset_pairs.append((asset_path, usd_out))

        # 2) 第一张视角图片
        img_field = r.get("image_path", "")
        src_img = _get_first_view_image_path(images_root, img_field)
        if not src_img or not os.path.isfile(src_img):
            print(f"[警告] 找不到第一张视角图片，跳过拷贝: image_id={image_id}, path_field={img_field}")
        else:
            dst_img = os.path.join(OUT_DIR, f"{image_id}.png")
            copy_pairs.append((src_img, dst_img))

    if not asset_pairs and not copy_pairs:
        print("没有任何可处理的物体（模型或图片都缺失），退出。")
        return

    # 启动 Kit 用于 USD 转换（不渲染场景）
    simulation_app = SimulationApp({"headless": ARGS.headless})

    print("\n开始资产转换为 USD ...")
    _convert_assets_to_usd(asset_pairs)

    print("\n开始从 render_images 拷贝第一张图片 ...")
    os.makedirs(OUT_DIR, exist_ok=True)
    for src_img, dst_img in copy_pairs:
        try:
            if os.path.abspath(src_img) == os.path.abspath(dst_img):
                print(f"  已在目标位置: {dst_img}")
                continue
            shutil.copy2(src_img, dst_img)
            print(f"  {src_img} -> {dst_img}")
        except Exception as e:
            print(f"  拷贝失败 {src_img} -> {dst_img}: {e}")

    print(f"\n处理完成，USD 与图片保存在: {OUT_DIR}")
    simulation_app.close()


if __name__ == "__main__":
    main()

