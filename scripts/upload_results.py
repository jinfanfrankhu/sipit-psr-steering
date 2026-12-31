"""Upload raw results, judged data and steering checkpoints to a private HF dataset repo.

These are too large for git (token_test.csv is ~150 MB). Run on the pod after the pipeline.
"""
import gzip
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = "jinfanfrankhu/sipit-psr-steering-results"
root = Path(__file__).resolve().parent.parent
api = HfApi()
api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)

for name in ("token_test.csv", "instruction_test.csv"):
    src = root / "results" / name
    if src.exists() and not (root / "results" / f"{name}.gz").exists():
        with src.open("rb") as f, gzip.open(root / "results" / f"{name}.gz", "wb") as g:
            shutil.copyfileobj(f, g)

api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(root / "results"), path_in_repo="results",
                  allow_patterns=["*.gz", "*.json", "*.png", "gate_full_vocab.csv", "dry/*"],
                  commit_message="raw results")
api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(root / "data" / "claude_judge"),
                  path_in_repo="claude_judge", commit_message="Claude-judged generations")
api.upload_folder(repo_id=REPO, repo_type="dataset",
                  folder_path=str(root / "data" / "experiments" / "persona_vectors_eval" / "llama-3.2-3b"),
                  path_in_repo="checkpoints/llama-3.2-3b", commit_message="steering checkpoints and eval records")
print("uploaded to", f"https://huggingface.co/datasets/{REPO}", file=sys.stderr)
