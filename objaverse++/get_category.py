import os
import json

folder_path = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),  # SpatialGym 根目录
    "folder",
    "Layout_info",
)


def _iter_json_files(root_dir):
    """递归遍历 root_dir，返回所有 .json 文件的绝对路径。"""
    for dirpath, _, filenames in os.walk(root_dir):
        for name in filenames:
            if name.lower().endswith(".json"):
                yield os.path.join(dirpath, name)


def _collect_categories_from_file(json_path):
    """从单个 json 文件中提取所有 'category' 字段。"""
    cats = []
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[跳过] 读取失败 {json_path}: {e}")
        return cats

    # layout.json 的格式是 list[dict]，但这里做得更通用一点
    if isinstance(data, list):
        iterable = data
    else:
        iterable = [data]

    for item in iterable:
        if isinstance(item, dict) and "category" in item:
            cats.append(item["category"])
    return cats


def main():
    print(f"遍历目录: {folder_path}")
    all_categories = []

    for json_path in _iter_json_files(folder_path):
        print(f"  发现 JSON: {json_path}")
        cats = _collect_categories_from_file(json_path)
        all_categories.extend(cats)

    unique_categories = sorted(set(all_categories))
    print("\n====== 统计结果 ======")
    print(f"JSON 文件总数: {len(list(_iter_json_files(folder_path)))}")
    print(f"category 总条数: {len(all_categories)}")
    print(f"去重后类别数: {len(unique_categories)}")
    print("所有类别（去重后，按字典序）：")
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "category.json")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(unique_categories, f)
    for c in unique_categories:
        print(c)


if __name__ == "__main__":
    main()

