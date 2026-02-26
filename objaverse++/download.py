import json
import os
import random
import shutil
import time
# 仅使用 objaverse 官方 API 下载
try:
    import objaverse
except ImportError:
    print("错误: 请安装 objaverse，安装命令: pip install objaverse")
    exit(1)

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

# 随机选择5个对象
random.seed(42)  # 设置随机种子以便结果可复现
save_sum=1000
# selected_items = random.sample(select_data, min(save_sum, len(select_data)))

selected_items = select_data[:save_sum]
save_json_path = os.path.join(script_dir, f'select_data_800k_{save_sum}.json')
with open(save_json_path, 'w') as f:
    json.dump(selected_items, f, indent=4)

print(f"\n随机选择了 {len(selected_items)} 个对象:")
# for idx, item in enumerate(selected_items, 1):
#     print(f"{idx}. UID: {item['UID']}, score: {item['score']}, style: {item['style']}")

# 创建下载目录（在脚本所在目录下）
download_dir = os.path.join(script_dir, 'downloaded_glbs')
os.makedirs(download_dir, exist_ok=True)
print(download_dir)
# 提取UID列表
uids = [item['UID'] for item in selected_items]

# 下载对应的 glb 文件（仅 objaverse 官方 API）
print("\n开始下载 glb 文件（objaverse 官方 API）...")
success = False
while not success:
    try:
        downloaded_objects = objaverse.load_objects(
            uids=uids,
            download_processes=1,
        )
        success = True
        print(f"\n下载完成！共下载 {len(downloaded_objects)} 个文件:")
        for uid, local_path in downloaded_objects.items():
            print(f"  ✓ {uid}: {local_path}")
            filename = os.path.basename(local_path)
            dest_path = os.path.join(download_dir, filename)
            shutil.copy2(local_path, dest_path)
            print(f"    已复制到: {dest_path}")
    except Exception as e:
        print(f"下载失败: {e}")
        print("请检查网络或代理后重试。")
        time.sleep(1)
        continue

print(f"\n所有文件保存在: {os.path.abspath(download_dir)}")

