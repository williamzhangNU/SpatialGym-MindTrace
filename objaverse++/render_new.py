import json
import os
import random
import shutil
import time
import objaverse
import argparse
import subprocess

TEMP_DIR = '/home/user/isaacsim/SpatialGym/objaverse++/temp_glbs'
RENDER_DIR = '/home/user/isaacsim/SpatialGym/objaverse++/render_images'
def _parse_args():
    parser = argparse.ArgumentParser(description="渲染 Objaverse++ 物体为单张图片")
    parser.add_argument(
        "--render_num",
        type=int,
        default=10,
        help="渲染数量，默认 2",
    )
    return parser.parse_args()

def main():
    args = _parse_args()
    render_num = args.render_num
    print(f"渲染数量: {render_num}")
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    print(script_dir)
    json_path = os.path.join(script_dir, 'annotated_800k.json')

    with open(json_path, 'r') as f:
        data = json.load(f)

    print(f"总数据量: {len(data)}")
    select_data = []

    for i in range(len(data)):
        item = data[i]
        uid = item['UID']
        style = item['style']
        score = item['score']
        is_multi_object = item['is_multi_object']
        is_scene = item['is_scene']
        is_figure = item['is_figure']
        is_transparent = item['is_transparent']
        is_single_color = item['is_single_color']
        density = item['density']
        
        if is_scene == 'false' and score>2 and is_multi_object == 'false':
            select_data.append(item)

    print(f"筛选后的数据量: {len(select_data)}")

    selected_items = select_data[:render_num]
    uids = [item['UID'] for item in selected_items]
    success = False
    while not success:
        try:
            downloaded_objects = objaverse.load_objects(
                uids=uids,
                download_processes=1,
            )
            success = True
            
        except Exception as e:
            print(f"下载失败: {e}")
            print("请检查网络或代理后重试。")
            time.sleep(1)
            continue
    print(f"下载完成！共下载 {len(downloaded_objects)} 个文件:")
    os.makedirs(TEMP_DIR, exist_ok=True)
    for uid, local_path in downloaded_objects.items():
        print(f"  ✓ {uid}: {local_path}")
        filename = os.path.basename(local_path)
        render_path = os.path.join(RENDER_DIR, uid)
        if os.path.exists(render_path):
            print(f"  已存在: {render_path}")
            continue
        dest_path = os.path.join(TEMP_DIR, filename)
        shutil.copy2(local_path, dest_path)
        print(f"    已复制到: {dest_path}")
        subprocess.run(["/home/user/isaacsim/kit/python/bin/python3", "/home/user/isaacsim/SpatialGym/objaverse++/render_convert.py", "--glb-dir", TEMP_DIR, "--out_dir", RENDER_DIR])
        os.remove(dest_path)

if __name__ == "__main__":
    main()