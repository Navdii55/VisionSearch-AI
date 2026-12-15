from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from PIL import Image

from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.services.query_processor import phrase_key, prepare_query
from backend.utils.image_utils import load_image


@dataclass(frozen=True)
class DetectionRun:
    image: Image.Image
    result: dict


class DetectionService:
    def __init__(self, detector: GroundingDinoDetector, *, synonyms=False, verifier=None):
        self.detector = detector
        self.synonyms = synonyms
        self.verifier = verifier

    def detect(self, image_path: Path, text: str) -> DetectionRun:
        config = self.detector.config
        source = image_path.expanduser().absolute()
        query = prepare_query(text, synonyms=self.synonyms)
        started = perf_counter()
        image = load_image(source, config.max_image_pixels)
        decode_ms = (perf_counter() - started) * 1000
        inference = self.detector.detect(image, query)
        if self.verifier:
            inference = self.verifier.verify(image, query, inference)
        counts = Counter(phrase_key(detection.label) for detection in inference.detections)
        timings = replace(inference.timings,
                          preprocessing_ms=inference.timings.preprocessing_ms + decode_ms,
                          total_ms=inference.timings.total_ms + decode_ms)
        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "original_query": query.original,
            "normalized_query": query.normalized,
            "search_phrases": query.phrases,
            "source_image": {"path": str(source), "width": image.width, "height": image.height,
                             "coordinates": "exif_oriented_image_pixels_xyxy"},
            "model": {"id": config.model_id, "revision": config.model_revision},
            "device": str(self.detector.device),
            "precision": config.precision,
            "offline": config.offline,
            "thresholds": {"box": config.box_threshold, "text": config.text_threshold,
                           "nms_iou": config.nms_iou},
            "preprocessing": {"short_edge": config.short_edge, "long_edge": config.long_edge,
                              "tensor_shape_nchw": inference.tensor_shape_nchw},
            "max_detections": config.max_detections,
            "total_detections": len(inference.detections),
            "category_counts": dict(sorted(counts.items())),
            "detections": [asdict(detection) for detection in inference.detections],
            "timings": asdict(timings),
            "image_decode_ms": decode_ms,
            "model_load_ms": self.detector.model_load_ms,
            "cuda_memory": asdict(inference.cuda_memory) if inference.cuda_memory else None,
            "verification_ms": inference.verification_ms,
        }
        return DetectionRun(image, result)
