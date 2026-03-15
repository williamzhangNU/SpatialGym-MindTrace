from huggingface_hub import HfApi

# 你的配置
MY_TOKEN = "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"
LOCAL_PATH = "/home/user/isaacsim/SpatialGym/objaverse++/select_objects"
REPO_ID = "spatialgym/selected_objects"

api = HfApi(token=MY_TOKEN)

# 执行上传（删掉了 multi_commits）
api.upload_folder(
    folder_path=LOCAL_PATH,
    repo_id=REPO_ID,
    repo_type="dataset",
    # delete_patterns="*",
    commit_message="Mirror local select_objects directory (complete sync)"
)