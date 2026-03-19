import os

from huggingface_hub import HfApi


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("请先设置环境变量 HF_TOKEN")

    repo_id = "spatialgym/assets"
    repo_type = "dataset"

    api = HfApi()
    api.upload_file(
        path_or_fileobj="random_shapes_usd.tar.gz",
        path_in_repo="assets/random_shapes_usd.tar.gz",
        repo_id=repo_id,
        repo_type=repo_type,
        token=token,
        commit_message="Add random_shapes_usd.tar.gz",
    )
    api.upload_file(
        path_or_fileobj="select_objects.tar.gz",
        path_in_repo="assets/select_objects.tar.gz",
        repo_id=repo_id,
        repo_type=repo_type,
        token=token,
        commit_message="Add select_objects.tar.gz",
    )
    print("done")


if __name__ == "__main__":
    main()

