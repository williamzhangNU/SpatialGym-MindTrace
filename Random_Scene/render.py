import os
import sys
import argparse
import json
from collections import Counter
import numpy as np
import carb.settings
from isaacsim import SimulationApp


def _parse_args():
    parser = argparse.ArgumentParser(description="CLEVR 风格场景：Isaac Sim 中摆放物体并渲染（单场景）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--num-objects", type=int, default=None, help="物体数量，默认 3~10 随机")
    parser.add_argument("--out-dir", default="Random_Scene/render_images", help="输出图片目录")
    parser.add_argument("--save-scenes", action="store_true", help="是否保存场景 JSON")
    parser.add_argument("--headless", action="store_true", default=True, help="无头模式")
    parser.add_argument("--no-headless", dest="headless", action="store_false", help="打开 GUI")
    return parser.parse_args()


ARGS = _parse_args()
simulation_app = SimulationApp({"headless": ARGS.headless})

import omni.replicator.core as rep
from isaacsim.core.api import World
from PIL import Image

# 路径：保证项目根在 sys.path 以便 import Random_Scene
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
OUT_DIR = os.path.abspath(ARGS.out_dir if os.path.isabs(ARGS.out_dir) else os.path.join(parent_dir, ARGS.out_dir))
os.makedirs(OUT_DIR, exist_ok=True)

# 本包
from Random_Scene.scene_clevr import build_scene
from Random_Scene.create_clevr_objects import create_clevr_objects_in_world, remove_clevr_objects

# 物体贴地（base_height=0）；相机看向场景中心，拉远/抬高以摄入全部物体
BASE_HEIGHT = 0.0
LOOK_AT = (0.0, 0.0, 0.3)
# 相机在水平半径 R_XY、高度 Z_CAM 的圆上，保证能覆盖 PLACEMENT_BOUND=2 的摆放范围
R_XY = 6.0
Z_CAM = 5.0
AZIMUTHS = [np.pi / 4, np.pi / 4 + 2 * np.pi / 3, np.pi / 4 + 4 * np.pi / 3]
CAM_POSITIONS = [(float(R_XY * np.cos(a)), float(R_XY * np.sin(a)), Z_CAM) for a in AZIMUTHS]
NUM_VIEWS = len(CAM_POSITIONS)


def _setup_cameras_and_lights():
    cams = [rep.create.camera(position=pos, look_at=LOOK_AT) for pos in CAM_POSITIONS]
    rps = [rep.create.render_product(cam, (768, 768)) for cam in cams]
    rgb_annots = [rep.AnnotatorRegistry.get_annotator("rgb") for _ in range(NUM_VIEWS)]
    for i, ann in enumerate(rgb_annots):
        ann.attach(rps[i])
    rep.create.light(position=(4, 4, 4), intensity=500, color=(1.0, 1.0, 1.0))
    rep.create.light(position=(-3, 2, 3), intensity=200, color=(1, 1, 1.0))
    rep.create.light(position=(-2, -2, 2), intensity=200, color=(1, 1, 1))
    rep.create.light(position=(0, 0, 5), intensity=100, color=(1.0, 1.0, 1.0))
    rep.create.light(position=(3, -2, 3), intensity=200, color=(1.0, 1, 1))
    return cams, rps, rgb_annots


def _scene_struct_to_serializable(scene_struct):
    """将 scene_struct 转为可 JSON 序列化（numpy 转 list）。"""
    out = {"base_height": scene_struct["base_height"], "objects": [], "relationships": scene_struct["relationships"]}
    for o in scene_struct["objects"]:
        obj = {k: v for k, v in o.items() if k != "radius"}
        if "position" in obj:
            obj["position"] = list(obj["position"])
        if "3d_coords" in obj:
            obj["3d_coords"] = list(obj["3d_coords"])
        out["objects"].append(obj)
    return out


def main():
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    print("创建世界...")
    my_world = World(stage_units_in_meters=1.0)
    my_world.scene.add_default_ground_plane()
    my_world.reset()

    cams, rps, rgb_annots = _setup_cameras_and_lights()
    rep.orchestrator.preview()

    seed = ARGS.seed
    print(f"生成场景 seed={seed} ...")
    scene_struct = build_scene(seed=seed, num_objects=ARGS.num_objects, base_height=BASE_HEIGHT)
    # 打印形状与材质分布，确认随机生效
    shapes = Counter(o["shape"] for o in scene_struct["objects"])
    materials = Counter(o["material"] for o in scene_struct["objects"])
    print(f"  形状: cube={shapes.get('cube',0)}, sphere={shapes.get('sphere',0)}, cylinder={shapes.get('cylinder',0)}")
    print(f"  材质: rubber={materials.get('rubber',0)}, metal={materials.get('metal',0)}")

    created, _ = create_clevr_objects_in_world(my_world, scene_struct)

    for _ in range(200):
        my_world.step(render=False)
        simulation_app.update()
    for _ in range(50):
        my_world.step(render=False)
        simulation_app.update()

    rep.orchestrator.step(rt_subframes=4)
    os.makedirs(OUT_DIR, exist_ok=True)
    for v in range(NUM_VIEWS):
        rgb_data = rgb_annots[v].get_data()
        if hasattr(rgb_data, "cpu"):
            rgb_data = rgb_data.cpu().numpy()
        elif not isinstance(rgb_data, np.ndarray):
            rgb_data = np.array(rgb_data)
        img = Image.fromarray(rgb_data)
        img.save(os.path.join(OUT_DIR, f"view{v}.png"))
    print(f"  -> {OUT_DIR}/view0.png, view1.png, view2.png")

    if ARGS.save_scenes:
        with open(os.path.join(OUT_DIR, "scene.json"), "w", encoding="utf-8") as f:
            json.dump(_scene_struct_to_serializable(scene_struct), f, indent=2, ensure_ascii=False)

    remove_clevr_objects(my_world, created)
    print("渲染完成，图片保存在:", OUT_DIR)
    rep.orchestrator.wait_until_complete()
    simulation_app.close()


if __name__ == "__main__":
    main()
