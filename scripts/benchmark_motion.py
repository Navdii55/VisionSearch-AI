import argparse
from dataclasses import asdict, replace
import json
from math import hypot
from pathlib import Path
from types import SimpleNamespace

import cv2
from PIL import Image

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.models.grounding_dino.postprocessing import intersection_over_union
from backend.services.motion_tracking import MotionFrame, TrackManager
from backend.services.query_processor import phrase_key, prepare_query
from backend.services.webcam_session import Frame
from backend.utils.image_utils import load_image, rgb_to_bgr, bgr_to_rgb
from scripts.benchmark_detector import latency_summary


def main():
    parser = argparse.ArgumentParser(description="Measure box lag on a controlled translation of a real model detection.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = DetectionConfig.from_env(device="auto", offline=True, short_edge=640, long_edge=1024,
                                     precision="fp32", phrase_scoring=False, nms_iou=None)
    detector = GroundingDinoDetector(config)
    image = load_image(args.image, config.max_image_pixels)
    image.thumbnail((640, 480), Image.Resampling.LANCZOS)
    width, height = image.size
    query = prepare_query("a cat and a remote control")
    source = rgb_to_bgr(image)
    result = detector.detect(image, query)
    left_cat = min((item for item in result.detections if phrase_key(item.label) == "cat"),
                   key=lambda item: item.box_xyxy[0])
    history, frames = [], []
    for index in range(34):
        offset = 2.5 * index
        matrix = cv2.getRotationMatrix2D((0., 0.), 0., 1.)
        matrix[:, 2] = (offset, .45 * index)
        frame = Frame(index + 1, index / 30., cv2.warpAffine(source, matrix, (width, height)))
        frames.append(frame)
        history.append(MotionFrame.from_frame(frame))
    dino = SimpleNamespace(frame=frames[0], inference=replace(result, detections=(left_cat,)))
    tracker = TrackManager(confirmations=1, strong_score=1., stale_seconds=1.5)
    samples = []
    for index in range(18, 34):
        dx, dy = 2.5 * index, .45 * index
        expected = tuple(value + (dx if dim % 2 == 0 else dy) for dim, value in enumerate(left_cat.box_xyxy))
        view = tracker.update(history[:index + 1], dino, frames[index].captured_at)
        if not view.tracks:
            continue
        moved = view.tracks[0].box_xyxy
        lag = hypot((moved[0] + moved[2] - expected[0] - expected[2]) / 2,
                    (moved[1] + moved[3] - expected[1] - expected[3]) / 2)
        samples.append({"frame": index + 1, "static_overlay_center_error_px": hypot(dx, dy),
                        "flow_center_error_px": lag,
                        "static_iou": intersection_over_union(left_cat.box_xyxy, expected),
                        "flow_iou": intersection_over_union(moved, expected)})
    temporal = TrackManager(confirmations=2, strong_score=1., stale_seconds=1.5)
    first = temporal.update(history[:19], dino, .60)
    second_raw = detector.detect(bgr_to_rgb(frames[15].bgr), query)
    second_cat = min((item for item in second_raw.detections if phrase_key(item.label) == "cat"),
                     key=lambda item: item.box_xyxy[0])
    second = temporal.update(history, SimpleNamespace(frame=frames[15],
                             inference=replace(second_raw, detections=(second_cat,))), 1.10)
    payload = {
        "source": str(args.image.resolve()), "source_detection": asdict(left_cat),
        "actual_first_detector_ms": result.timings.total_ms,
        "fixture": {"fps": 30, "dx_per_frame": 2.5, "dy_per_frame": .45, "assigned_ai_delay_s": .60},
        "attempted_frames": 16, "tracked_frames": len(samples),
        "static_center_error_px": latency_summary([row["static_overlay_center_error_px"] for row in samples]),
        "flow_center_error_px": latency_summary([row["flow_center_error_px"] for row in samples]),
        "static_iou": latency_summary([row["static_iou"] for row in samples]),
        "flow_iou": latency_summary([row["flow_iou"] for row in samples]),
        "temporal": {"at_first_update": [track.state for track in first.tracks], "first_at_s": .60,
                     "at_second_update": [track.state for track in second.tracks], "second_at_s": 1.10},
        "samples": samples,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
