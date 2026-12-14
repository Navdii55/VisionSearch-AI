from pathlib import Path
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps

FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}


def load_image(path: Path, max_pixels: int) -> Image.Image:
    if not path.is_file():
        raise ValueError(f"Image file does not exist: {path}")
    expected_format = FORMATS.get(path.suffix.lower())
    if expected_format is None:
        raise ValueError("Supported image extensions are JPG, JPEG, PNG, and WEBP.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as source:
                if source.format != expected_format:
                    raise ValueError(f"Image contents do not match the {path.suffix} extension.")
                if source.width * source.height > max_pixels:
                    raise ValueError(f"Image exceeds the configured {max_pixels:,}-pixel limit.")
                aligned = ImageOps.exif_transpose(source)
                return aligned.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError(f"Image exceeds Pillow's safe decoding limit: {path}") from error
    except (OSError, SyntaxError) as error:
        raise ValueError(f"Cannot decode image {path}: {error}") from error


def rgb_to_bgr(image: Image.Image) -> np.ndarray:
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def bgr_to_rgb(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
