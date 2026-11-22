# Import the function to download an entire repository from Hugging Face
from huggingface_hub import snapshot_download

# Download the dataset repository and store its local file path
path = snapshot_download(
    repo_id="bigbio/bc5cdr", # dataset's repository ID
    repo_type="dataset",     # Clarify that the repo is a dataset (not a model)
    local_dir="data/raw/bc5cdr"   # local folder where files will be saved
)

print(f"Data downloaded to: {path}")

