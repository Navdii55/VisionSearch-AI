from dataclasses import dataclass
from pathlib import Path
from math import isfinite

MODEL_ID = "facebook/sam2.1-hiera-tiny"
MODEL_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
MODEL_FILES = ("config.json", "model.safetensors", "preprocessor_config.json",
               "processor_config.json", "video_preprocessor_config.json")


@dataclass(frozen=True)
class Sam2Settings:
    cache_dir: Path
    device: str = "auto"
    precision: str = "fp32"
    max_objects: int = 3
    history: int = 6
    mask_interval: float = .30
    redetect_interval: float = 2.
    stale_seconds: float = 1.5
    offload: bool = False

    def __post_init__(self):
        if self.device not in {"auto", "cpu", "cuda"} or self.precision not in {"fp32", "amp-fp16"}:
            raise ValueError("SAM device or precision is invalid.")
        if self.precision != "fp32" and self.device == "cpu":
            raise ValueError("SAM FP16 autocast requires CUDA.")
        if not 1 <= self.max_objects <= 8 or not 2 <= self.history <= 16:
            raise ValueError("SAM limits are 1–8 objects and 2–16 frames per predictor session.")
        if not all(isfinite(value) and value > 0 for value in
                   (self.mask_interval, self.redetect_interval, self.stale_seconds)):
            raise ValueError("SAM intervals must be finite and positive.")
