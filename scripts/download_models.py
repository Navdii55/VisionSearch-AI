"""Prepare the pinned checkpoints and smoke-test image for offline use."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from backend.core.config import DetectionConfig, MODEL_ID, MODEL_REVISION
from backend.models.sam2 import config as sam2

IMAGE_REPO = "huggingface/documentation-images"
IMAGE_REVISION = "6c9281a0d8895d8236d4f47ea85cedade950b29e"
IMAGE_FILENAME = "coco_sample.png"
DINO_FILES = (
    "config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.txt", "model.safetensors",
)
CLIP_FILES = (
    "config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json",
    "special_tokens_map.json", "vocab.json", "merges.txt", "pytorch_model.bin",
)


def prepare_snapshot(model, revision, files, options):
    path = Path(snapshot_download(model, revision=revision, allow_patterns=files, **options))
    missing = [name for name in files if not (path / name).is_file() or (path / name).stat().st_size == 0]
    if missing:
        raise OSError(f"Incomplete snapshot for {model}: {', '.join(missing)}")
    print(f"Ready: {model}@{revision}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="store_true", help="Also prepare the optional OpenAI CLIP weights.")
    parser.add_argument("--sam2", action="store_true", help="Also prepare the pinned SAM 2.1 Tiny weights.")
    parser.add_argument("--check-only", action="store_true", help="Verify the existing cache without network access.")
    args = parser.parse_args()
    try:
        config = DetectionConfig.from_env()
        options = {"cache_dir": config.cache_dir, "local_files_only": args.check_only or config.offline,
                   "token": False}
        prepare_snapshot(MODEL_ID, MODEL_REVISION, DINO_FILES, options)
        hf_hub_download(IMAGE_REPO, filename=IMAGE_FILENAME, revision=IMAGE_REVISION,
                        repo_type="dataset", **options)
        print("Ready: pinned smoke-test image")
        if args.clip:
            from backend.models.clip.verifier import CLIP_ID, CLIP_REVISION

            prepare_snapshot(CLIP_ID, CLIP_REVISION, CLIP_FILES, options)
        if args.sam2:
            prepare_snapshot(sam2.MODEL_ID, sam2.MODEL_REVISION, sam2.MODEL_FILES, options)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Checkpoint preparation failed: {error}\n")


if __name__ == "__main__":
    main()
