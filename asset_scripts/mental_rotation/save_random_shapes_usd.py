import os
import sys
from datetime import datetime

from isaacsim import SimulationApp


def main():
    # 先初始化 Kit，再导入 isaacsim.core / omni 相关模块
    simulation_app = SimulationApp({"headless": True})
    import omni.usd
    from isaacsim.core.api import World

    # 允许从 Mental_Rotation 目录导入 create_objects（其内部也依赖 isaacsim.core）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from create_objects.random_shape import create_random_shape

    out_root = os.path.join(
        "/home/user/isaacsim/SpatialGym/mental_rotation_output",
        "random_shapes_usd",
    )
    os.makedirs(out_root, exist_ok=True)

    try:
        for difficulty in (1, 2, 3):
            for idx in range(3):
                # 为不同难度和样本构造确定性的 seed
                seed = 1000 * difficulty + idx

                # 为每个样本创建一个全新的 stage 和 world
                ctx = omni.usd.get_context()
                ctx.new_stage()
                my_world = World(stage_units_in_meters=1.0)
                my_world.scene.add_default_ground_plane()
                my_world.reset()

                base_height = 1.0
                print(
                    f"生成随机形状：difficulty={difficulty}, sample={idx}, seed={seed}"
                )
                random_shape_xform, n_cubes, rotation_center = create_random_shape(
                    my_world,
                    seed=seed,
                    cube_size=0.5,
                    base_height=base_height,
                    difficulty=difficulty,
                )
                print(f"  生成了 {n_cubes} 个方块，旋转中心: {rotation_center}")

                usd_name = f"d{difficulty}_sample{idx}.usd"
                usd_path = os.path.join(out_root, usd_name)
                stage = ctx.get_stage()
                # 关键：设置 defaultPrim，方便后续用 reference 引用该 usd
                default_prim = stage.GetPrimAtPath("/RandomShape")
                if default_prim and default_prim.IsValid():
                    stage.SetDefaultPrim(default_prim)
                stage.GetRootLayer().Export(usd_path)
                print(f"  已保存 USD: {usd_path}")

    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()

