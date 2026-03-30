"""Upload generated asset archives to HuggingFace dataset repo.

Uploads clevr_objects, random_shapes, and scenes tar.gz archives
to spatialgym/assets with the following repo layout:

    assets/clevr_objects.tar.gz
    assets/random_shapes.tar.gz
    assets/scenes.tar.gz

Usage:
    HF_TOKEN=hf_xxx python upload_hf_assets.py
"""

import os

from huggingface_hub import HfApi


REPO_ID = "spatialgym/assets"
REPO_TYPE = "dataset"

# (local_path, path_in_repo)
UPLOADS = [
    ("/tmp/clevr_objects.tar.gz", "assets/clevr_objects.tar.gz"),
    ("/tmp/random_shapes.tar.gz", "assets/random_shapes.tar.gz"),
    ("/tmp/scenes.tar.gz", "assets/scenes.tar.gz"),
]


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("请先设置环境变量 HF_TOKEN")

    api = HfApi()

    for local_path, repo_path in UPLOADS:
        if not os.path.isfile(local_path):
            print(f"跳过 (文件不存在): {local_path}")
            continue
        print(f"上传 {local_path} → {repo_path}")
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=repo_path,
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            token=token,
            commit_message=f"Add {os.path.basename(local_path)}",
        )
        print(f"  ✓ {repo_path}")

    print("全部上传完成")


if __name__ == "__main__":
    main()
