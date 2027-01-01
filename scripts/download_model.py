"""Pre-download the model weights (optional — first run does this anyway).

Usage:
    python scripts/download_model.py                # distilgpt2 (~340 MB)
    FORGE_MODEL=Qwen/Qwen2.5-0.5B-Instruct python scripts/download_model.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forge.engine import DEFAULT_MODEL  # noqa: E402


def main() -> None:
    model_id = os.environ.get("FORGE_MODEL", DEFAULT_MODEL)
    from huggingface_hub import snapshot_download

    print(f"Downloading {model_id} ...")
    path = snapshot_download(model_id)
    print(f"Done. Cached at: {path}")


if __name__ == "__main__":
    main()
