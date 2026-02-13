import json
import os
import random
import shutil

# 尝试使用objaverse官方API，如果不可用则使用huggingface_hub
try:
    import objaverse
    USE_OBJAVERSE_API = True
except ImportError:
    USE_OBJAVERSE_API = False
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("错误: 请安装 objaverse 或 huggingface_hub")
        print("安装命令: pip install objaverse 或 pip install huggingface_hub")
        exit(1)

# 获取脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))
json_path = os.path.join(script_dir, 'annotated_800k.json')

with open(json_path, 'r') as f:
    data = json.load(f)

print(f"总数据量: {len(data)}")
select_data = []

# 创建UID到索引的映射，用于确定文件路径
uid_to_index = {}

for i in range(len(data)):
    item = data[i]
    uid = item['UID']
    uid_to_index[uid] = i  # 记录每个UID在原始数据集中的索引
    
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
save_sum=30
# selected_items = random.sample(select_data, min(save_sum, len(select_data)))

selected_items = select_data[:save_sum]
save_json_path = os.path.join(script_dir, f'select_data_800k_{save_sum}.json')
with open(save_json_path, 'w') as f:
    json.dump(selected_items, f, indent=4)

print(f"\n随机选择了 {len(selected_items)} 个对象:")
for idx, item in enumerate(selected_items, 1):
    print(f"{idx}. UID: {item['UID']}, score: {item['score']}, style: {item['style']}")

# 创建下载目录（在脚本所在目录下）
download_dir = os.path.join(script_dir, 'downloaded_glbs')
os.makedirs(download_dir, exist_ok=True)

# 提取UID列表
uids = [item['UID'] for item in selected_items]

# 下载对应的glb文件
print("\n开始下载glb文件...")

if USE_OBJAVERSE_API:
    # 使用objaverse官方API（推荐方法）
    print("使用 objaverse 官方API下载...")
    try:
        downloaded_objects = objaverse.load_objects(
            uids=uids,
            download_processes=1
        )
        
        print(f"\n下载完成！共下载 {len(downloaded_objects)} 个文件:")
        # 将文件复制到指定目录
        for uid, local_path in downloaded_objects.items():
            print(f"  ✓ {uid}: {local_path}")
            # 复制文件到下载目录
            filename = os.path.basename(local_path)
            dest_path = os.path.join(download_dir, filename)
            shutil.copy2(local_path, dest_path)
            print(f"    已复制到: {dest_path}")
            
    except Exception as e:
        print(f"使用objaverse API下载失败: {e}")
        print("尝试使用huggingface_hub直接下载...")
        USE_OBJAVERSE_API = False

if not USE_OBJAVERSE_API:
    # 使用huggingface_hub直接下载
    print("使用 huggingface_hub 直接下载...")
    
    # 根据观察，目录结构是 glbs/XXX-YYY/[uid].glb
    # 其中XXX-YYY是基于对象在数据集中的索引
    # 目录格式: XXX = index // 1000, YYY = index % 1000
    
    for idx, item in enumerate(selected_items, 1):
        uid = item['UID']
        print(f"\n[{idx}/{len(selected_items)}] 下载 {uid}...")
        
        # 根据UID在数据集中的索引计算目录路径
        if uid in uid_to_index:
            obj_index = uid_to_index[uid]
            dir_xxx = obj_index // 1000
            dir_yyy = obj_index % 1000
            dir_name = f"{dir_xxx:03d}-{dir_yyy:03d}"
            glb_path = f"glbs/{dir_name}/{uid}.glb"
            
            print(f"  索引: {obj_index}, 目录: {dir_name}")
            print(f"  文件路径: {glb_path}")
            
            try:
                local_path = hf_hub_download(
                    repo_id="allenai/objaverse",
                    filename=glb_path,
                    repo_type="dataset",
                    local_dir=download_dir,
                    local_dir_use_symlinks=False
                )
                print(f"  ✓ 成功下载到: {local_path}")
            except Exception as e:
                print(f"  ✗ 下载失败: {e}")
                print(f"  提示: 如果路径不正确，请使用objaverse API:")
                print(f"     pip install objaverse")
                print(f"     import objaverse; objaverse.load_objects(uids=['{uid}'])")
        else:
            print(f"  ✗ 无法找到UID {uid} 在数据集中的索引")

print(f"\n所有文件保存在: {os.path.abspath(download_dir)}")

