"""
输出 normalized_usd/ 中每个 .usda 物体的包围盒（世界坐标）。
用法：
  python show_bbox.py [--usd-dir <path>] [--out <json_path>]
"""
import os
import sys
import argparse
import json
import numpy as np
from isaacsim import SimulationApp


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--usd-dir", default=None, help="normalized_usd 目录，默认自动推断")
    parser.add_argument("--out", default=None, help="结果保存为 JSON，不指定则只打印")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--no-headless", dest="headless", action="store_false")
    return parser.parse_args()

ARGS = _parse_args()
simulation_app = SimulationApp({"headless": ARGS.headless})

import omni.usd
from pxr import Usd, UsdGeom
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage

script_dir = os.path.dirname(os.path.abspath(__file__))
USD_DIR = os.path.abspath(ARGS.usd_dir or os.path.join(script_dir, "normalized_usd"))
PRIM_PATH = "/World/BBoxObj"


def _wait_for_stage_loaded(max_iters=2000):
    ctx = omni.usd.get_context()
    for _ in range(max_iters):
        _, _, pending = ctx.get_stage_loading_status()
        if pending == 0:
            return
        simulation_app.update()
    print("[warn] Stage 仍有资源未加载完成")


def _compute_bbox(prim_path: str) -> dict:
    """计算 prim 的世界包围盒，返回 min/max/center/size/max_extent。"""
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise RuntimeError(f"未找到 prim: {prim_path}")
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    bbox = bbox_cache.ComputeWorldBound(prim)
    box = bbox.GetBox()
    mn = box.GetMin()
    mx = box.GetMax()
    min_np = np.array([mn[0], mn[1], mn[2]])
    max_np = np.array([mx[0], mx[1], mx[2]])
    size = max_np - min_np
    center = (min_np + max_np) * 0.5
    return {
        "min":        [round(float(v), 6) for v in min_np],
        "max":        [round(float(v), 6) for v in max_np],
        "center":     [round(float(v), 6) for v in center],
        "size":       [round(float(v), 6) for v in size],
        "max_extent": round(float(np.max(size)), 6),
    }


def main():
    usd_files = sorted(
        os.path.join(USD_DIR, f)
        for f in os.listdir(USD_DIR)
        if f.lower().endswith((".usda", ".usdc", ".usd"))
    )
    if not usd_files:
        print(f"未在 {USD_DIR} 中找到 USD 文件")
        simulation_app.close()
        return

    print(f"共 {len(usd_files)} 个文件，开始计算 bbox...\n")
    world = World(stage_units_in_meters=1.0)
    world.reset()

    results = {}
    for i, usd_path in enumerate(usd_files):
        stem = os.path.splitext(os.path.basename(usd_path))[0]
        print(f"[{i+1}/{len(usd_files)}] {stem}")
        try:
            add_reference_to_stage(usd_path=usd_path, prim_path=PRIM_PATH)
            _wait_for_stage_loaded()

            # 驱动几帧让 bbox 数据稳定
            for _ in range(10):
                simulation_app.update()

            info = _compute_bbox(PRIM_PATH)
            results[stem] = info
            print(f"  min={info['min']}")
            print(f"  max={info['max']}")
            print(f"  center={info['center']}")
            print(f"  size={info['size']}")
            print(f"  max_extent={info['max_extent']}")
        except Exception as e:
            print(f"  [错误] {e}")
            results[stem] = {"error": str(e)}
        finally:
            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath(PRIM_PATH)
            if prim:
                stage.RemovePrim(PRIM_PATH)

    if ARGS.out:
        with open(ARGS.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到 {ARGS.out}")

    simulation_app.close()


if __name__ == "__main__":
    main()
