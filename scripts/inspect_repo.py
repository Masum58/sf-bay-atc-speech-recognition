
from huggingface_hub import HfApi

REPO_ID = "Lbrusset/SF_bay_voice2traj_dataset"

api = HfApi()

files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset"
)

for file in files:
    print(file)
