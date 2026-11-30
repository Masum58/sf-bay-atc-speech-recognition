
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "Lbrusset/SF_bay_voice2traj_dataset"
FILENAME = "KOAK-App/shard_0000.h5"

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

downloaded_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=FILENAME,
    repo_type="dataset",
    local_dir=str(OUTPUT_DIR),
)

print("Download completed!")
print("File location:", downloaded_path)
