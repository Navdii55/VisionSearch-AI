from dataclasses import dataclass
from datetime import datetime, timezone
from re import sub

import cv2
import numpy as np

from backend.models.sam2.config import MODEL_ID, MODEL_REVISION
from backend.models.sam2.predictor import Mask
from backend.services.query_processor import category_key
from backend.utils.visualization import SEARCH_COLORS, category_color

VIEWS = ("boxes", "masks", "both", "contours", "original")


def object_name(label, index):
    name = sub(r"[^a-z0-9]+", "_", category_key(label)).strip("_") or "object"
    return f"{name}_{index:03d}"


@dataclass(frozen=True)
class Instance:
    object_id: str
    detection: dict
    mask: Mask
    state: str = "confirmed"

    def metadata(self, sequence, generation):
        return {**self.detection, "object_id": self.object_id, "state": self.state,
                "mask_quality": self.mask.score, "mask_box_xyxy": self.mask.box,
                "mask_area_px": self.mask.area, "mask_file": f"mask_{self.object_id}.png",
                "source_frame_sequence": sequence, "query_generation": generation,
                "processing_timestamp": datetime.now(timezone.utc).isoformat()}


def paint_masks(bgr, instances, view="both", opacity=.40, *, labels=True, roles=None):
    if not 0 <= opacity <= 1:
        raise ValueError("Mask opacity must be between 0 and 1.")
    if view in {"boxes", "original"}:
        return bgr
    canvas = bgr.copy()
    for item in instances:
        role = roles.get(item.object_id, roles.get(item.detection.get("detection_id"))) if roles is not None else None
        if roles is not None and role is None:
            continue
        bitmap = item.mask.data
        if bitmap.shape != canvas.shape[:2]:
            raise ValueError("Mask does not match the displayed frame.")
        x, y, right, bottom = item.mask.box
        roi = canvas[y:bottom, x:right]
        bitmap = bitmap[y:bottom, x:right].astype(np.uint8)
        color = SEARCH_COLORS.get(role) or category_color(item.object_id)
        if view == "contours":
            contours, _ = cv2.findContours(bitmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))
            cv2.drawContours(canvas, contours, -1, color, 2)
        else:
            blended = cv2.addWeighted(roi, 1 - opacity, np.full_like(roi, color), opacity, 0)
            cv2.copyTo(blended, bitmap, roi)
        if labels:
            label = f"{item.object_id} {item.detection['label']} DINO {item.detection['matching_score']:.2f}"
            if item.mask.score is not None:
                label += f" SAM {item.mask.score:.2f}"
            label += f" {role or item.state}"
            cv2.putText(canvas, label.encode("ascii", "replace").decode(), (x, max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, .49, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, label.encode("ascii", "replace").decode(), (x, max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, .49, color, 1, cv2.LINE_AA)
    return canvas


def mask_artifacts(bgr, instances, opacity):
    return {"masks.png": paint_masks(bgr, instances, "masks", opacity, labels=False),
            **{f"mask_{item.object_id}.png": item.mask.data.astype(np.uint8) * 255 for item in instances}}


def segment_image(run, predictor):
    accepted = [item for item in run.result["detections"]
                if not item.get("verification") or item["verification"]["status"] == "verified"]
    output = predictor.image(run.image, [item["box_xyxy"] for item in accepted])
    objects = tuple(Instance(object_name(item["label"], index), item, mask)
                    for index, (item, mask) in enumerate(zip(accepted, output.masks, strict=True), 1) if mask is not None)
    run.result["segmentation"] = {
        "model": MODEL_ID, "revision": MODEL_REVISION, "device": str(predictor.device),
        "latency_ms": output.latency_ms, "allocated_peak_bytes": output.allocated,
        "reserved_peak_bytes": output.reserved,
        "objects": [item.metadata(0, 0) for item in objects],
    }
    return objects
