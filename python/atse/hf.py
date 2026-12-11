"""Hugging Face Hub helpers (optional dependency: huggingface_hub)."""
from __future__ import annotations

import os


def resolve_model_dir(repo_or_path: str, *, download: bool = False, revision: str | None = None) -> str:
    """Return a local directory for a model.

    ``repo_or_path`` may be a local directory or file, or a repo id such as
    ``"Qwen/Qwen3-0.6B-Base"``. Repo ids are looked up in the local HF cache;
    with ``download=True`` missing files are fetched from the Hub.
    """
    if os.path.isdir(repo_or_path) or os.path.isfile(repo_or_path):
        return repo_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_or_path, revision=revision, local_files_only=not download)
