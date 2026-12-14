from dataclasses import dataclass
from math import isfinite

from backend.core.config import DetectionConfig
from backend.services.query_processor import SearchQuery, category_key, phrase_key


@dataclass(frozen=True)
class ModelEvidence:
    query_index: int
    label: str
    matching_score: float


@dataclass(frozen=True)
class Verification:
    status: str
    top_category: str | None = None
    candidate_similarity: float | None = None
    competing_similarity: float | None = None


@dataclass(frozen=True)
class Detection:
    detection_id: int
    label: str
    matching_score: float
    box_xyxy: tuple[float, float, float, float]
    image_size_wh: tuple[int, int]
    search_phrase: str | None
    model_evidence: ModelEvidence | None = None
    verification: Verification | None = None


def intersection_over_union(first, second) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(right - left, 0) * max(bottom - top, 0)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (area_first + area_second - intersection)


def finalize_detections(
    boxes, scores, labels, size: tuple[int, int], query: SearchQuery, config: DetectionConfig,
    *, evidence=None,
) -> tuple[Detection, ...]:
    width, height = size
    candidates = []
    entries = zip(boxes, scores, labels, strict=True)
    for index, (box, score, label) in enumerate(entries):
        label = " ".join(label.split())
        if not label or not config.box_threshold <= score <= 1 or not all(map(isfinite, box)):
            continue
        x1, y1, x2, y2 = box
        clipped = (max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2))
        if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
            original = evidence[index] if evidence is not None else None
            candidates.append((score, clipped, label, query.matched_phrase(label), original))
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)

    kept: list[Detection] = []
    by_phrase: dict[str, list[Detection]] = {}
    for score, box, label, search_phrase, original in candidates:
        name = search_phrase or label
        group = by_phrase.setdefault(category_key(name) if query.synonyms or evidence is not None else phrase_key(name), [])
        if config.nms_iou is not None and any(
            intersection_over_union(box, previous.box_xyxy) > config.nms_iou for previous in group
        ):
            continue
        detection = Detection(len(kept) + 1, label, score, box, size, search_phrase, original)
        group.append(detection)
        kept.append(detection)
        if len(kept) == config.max_detections:
            break
    return tuple(kept)
