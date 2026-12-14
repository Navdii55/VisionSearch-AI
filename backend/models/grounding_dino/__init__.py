from pathlib import Path

from backend.core.config import DetectionConfig, MODEL_ID, MODEL_REVISION
from backend.core.device import resolve_device


def cache_dir() -> Path:
    return DetectionConfig.from_env().cache_dir


def load_model(device, *, local_files_only: bool = False, config: DetectionConfig | None = None):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    config = config or DetectionConfig.from_env()
    offline = local_files_only or config.offline
    snapshot_options = {
        "repo_id": config.model_id,
        "revision": config.model_revision,
        "cache_dir": config.cache_dir,
        "token": False,
    }
    required_files = ("config.json", "preprocessor_config.json", "tokenizer_config.json",
                      "tokenizer.json", "model.safetensors")
    local_snapshot = None
    try:
        snapshot = Path(snapshot_download(**snapshot_options, local_files_only=True))
        if all((snapshot / name).is_file() for name in required_files):
            local_snapshot = snapshot
    except LocalEntryNotFoundError:
        pass
    if local_snapshot is None:
        if offline:
            raise OSError(f"No complete cached snapshot for {config.model_id}@{config.model_revision}.")
        local_snapshot = Path(snapshot_download(
            **snapshot_options, allow_patterns=["*.json", "*.safetensors", "vocab.txt"],
        ))

    # Using a local path also keeps Transformers' optional processor probes offline.
    options = {"local_files_only": True, "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(local_snapshot, use_fast=False, **options)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        local_snapshot, use_safetensors=True, disable_custom_kernels=True, **options
    )
    return processor, model.to(device).eval()
