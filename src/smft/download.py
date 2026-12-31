"""Explicit, opt-in download of the pinned base model.

Training and evaluation only load local files, so they cannot download anything
implicitly. Run this module only after approving the download.
"""

from __future__ import annotations

import argparse


def main() -> None:
    """Download only the files needed for local training and inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true", help="confirm the approximately 1 GB download")
    args = parser.parse_args()
    if not args.confirm:
        parser.error("pass --confirm to download the model (about 1 GB)")
    from huggingface_hub import snapshot_download

    from smft.config import BASE_DIR, MODEL_FILES, MODEL_ID, MODEL_REVISION

    snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=list(MODEL_FILES),
        local_dir=BASE_DIR,
    )


if __name__ == "__main__":
    main()
