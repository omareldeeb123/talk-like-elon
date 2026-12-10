"""Pre-download our GGUF from Hugging Face into the local cache (run by the devcontainer),
so that `uvicorn app.main:app` starts quickly. The app itself also downloads it if missing."""
from huggingface_hub import hf_hub_download

from app import config

if __name__ == "__main__":
    path = hf_hub_download(repo_id=config.HF_REPO_ID, filename=config.GGUF_FILENAME)
    print("model ready:", path)
