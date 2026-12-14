from dataclasses import dataclass, fields
import os
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "IDEA-Research/grounding-dino-tiny"
MODEL_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"


def project_path(value: str | Path) -> Path:
    if not str(value).strip():
        raise ValueError("Directory paths cannot be empty.")
    return PROJECT_ROOT / Path(value).expanduser()


def parse_bool(value: str) -> bool:
    value = value.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError("expected a boolean (true or false)")


@dataclass(frozen=True)
class DetectionConfig:
    model_id: str = MODEL_ID
    model_revision: str = MODEL_REVISION
    cache_dir: Path = PROJECT_ROOT / "checkpoints/huggingface"
    device: str = "auto"
    box_threshold: float = 0.40
    text_threshold: float = 0.30
    short_edge: int = 800
    long_edge: int = 1333
    max_detections: int = 100
    nms_iou: float | None = None
    phrase_scoring: bool = False
    output_dir: Path = PROJECT_ROOT / "outputs"
    offline: bool = False
    log_level: str = "INFO"
    precision: str = "fp32"
    max_image_pixels: int = 25_000_000

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", self.model_id, flags=re.ASCII):
            raise ValueError("model_id must be a Hub repository in owner/name format.")
        if not isinstance(self.model_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", self.model_revision):
            raise ValueError("model_revision must be a full 40-character lowercase commit SHA.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda.")
        for name in ("short_edge", "long_edge", "max_detections", "max_image_pixels"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer.")
        if not 32 <= self.short_edge <= self.long_edge <= 2048:
            raise ValueError("Resolution must satisfy 32 <= short_edge <= long_edge <= 2048.")
        if not 1 <= self.max_detections <= 900:
            raise ValueError("max_detections must be between 1 and 900.")
        if not 1 <= self.max_image_pixels <= 50_000_000:
            raise ValueError("max_image_pixels must be between 1 and 50000000.")
        for name in ("box_threshold", "text_threshold", "nms_iou"):
            value = getattr(self, name)
            if name == "nms_iou" and value is None:
                continue
            if type(value) not in {int, float} or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Invalid log_level. Use DEBUG, INFO, WARNING, ERROR, or CRITICAL.")
        if type(self.offline) is not bool or type(self.phrase_scoring) is not bool:
            raise ValueError("offline and phrase_scoring must be booleans.")
        if self.precision not in {"fp32", "amp-fp16"}:
            raise ValueError("precision must be fp32 or amp-fp16.")
        if self.precision == "amp-fp16" and self.device == "cpu":
            raise ValueError("amp-fp16 requires a CUDA device.")
        for name in ("cache_dir", "output_dir"):
            path = project_path(getattr(self, name))
            if path.exists() and not path.is_dir():
                raise ValueError(f"{name} must refer to a directory.")
            object.__setattr__(self, name, path)

    @classmethod
    def from_env(cls, **overrides):
        converters = {
            "cache_dir": project_path, "output_dir": project_path, "offline": parse_bool,
            "phrase_scoring": parse_bool,
            "box_threshold": float, "text_threshold": float, "nms_iou": float,
            "short_edge": int, "long_edge": int, "max_detections": int, "max_image_pixels": int,
            "log_level": str.upper, "device": str.lower, "precision": str.lower,
        }
        declared = fields(cls)
        unknown = overrides.keys() - {field.name for field in declared}
        if unknown:
            raise ValueError(f"Unknown configuration settings: {', '.join(sorted(unknown))}.")
        values = {}
        for field in declared:
            name = field.name
            key = f"VISIONSEARCH_{name.upper()}"
            if name in overrides:
                values[name] = overrides[name]
            elif key in os.environ:
                try:
                    values[name] = converters.get(name, str)(os.environ[key].strip())
                except ValueError as error:
                    raise ValueError(f"Invalid {key}: {error}") from error
        if parse_bool(os.environ.get("HF_HUB_OFFLINE", "0")):
            values["offline"] = True
        return cls(**values)
