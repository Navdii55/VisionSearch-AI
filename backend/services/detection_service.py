from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from PIL import Image

from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.services.intelligent_search import color_evidence, evaluate_search
from backend.services.query_processor import phrase_key, prepare_query
from backend.utils.image_utils import load_image, rgb_to_bgr


@dataclass(frozen=True)
class DetectionRun:
    image: Image.Image
    result: dict
    instances: tuple = ()


class DetectionService:
    def __init__(self, detector: GroundingDinoDetector, *, synonyms=False, verifier=None):
        self.detector = detector
        self.synonyms = synonyms
        self.verifier = verifier

    def detect(self, image_path: Path, text: str, *, predictor=None) -> DetectionRun:
        config = self.detector.config
        source = image_path.expanduser().absolute()
        query = prepare_query(text, synonyms=self.synonyms)
        started = perf_counter()
        image = load_image(source, config.max_image_pixels)
        decode_ms = (perf_counter() - started) * 1000
        detector_query = query.detector_query()
        inference = self.detector.detect(image, detector_query)
        if self.verifier:
            inference = self.verifier.verify(image, detector_query, inference, ambiguous_only=query.plan is not None)
        counts = Counter(phrase_key(detection.label) for detection in inference.detections)
        timings = replace(inference.timings,
                          preprocessing_ms=inference.timings.preprocessing_ms + decode_ms,
                          total_ms=inference.timings.total_ms + decode_ms)
        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "original_query": query.original,
            "normalized_query": detector_query.normalized,
            "search_phrases": detector_query.phrases,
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
        run = DetectionRun(image, result)
        if predictor is not None:
            from backend.services.segmentation import segment_image
            run = replace(run, instances=segment_image(run, predictor))
        if query.plan is not None:
            geometry = {item.detection["detection_id"]: item for item in run.instances}
            rows = [{**row, "detector_box_xyxy": row["box_xyxy"],
                     "box_xyxy": geometry[row["detection_id"]].mask.box,
                     "mask_object_id": geometry[row["detection_id"]].object_id}
                    if row["detection_id"] in geometry else row for row in result["detections"]]
            masks = {item.detection["detection_id"]: item.mask.data for item in run.instances}
            areas = {item.detection["detection_id"]: item.mask.area for item in run.instances}
            evidence = color_evidence(rgb_to_bgr(image), rows, masks, 0) if not query.plan.unsupported else {}
            search = evaluate_search(query.plan, rows, image.size, evidence, masks, areas=areas)
            result["intelligent_search"] = {"plan": asdict(query.plan), **search}
            result["total_detections"] = search["matching_count"]
            result["detections"] = [row for row in search["objects"] if row["role"] in {"match", "reference"}]
            result["category_counts"] = dict(Counter(row["category"] for row in result["detections"]
                                                    if row["role"] == "match"))
        return run
