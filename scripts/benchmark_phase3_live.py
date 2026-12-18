import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, perf_counter

import cv2
import numpy as np

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.models.sam2.config import Sam2Settings
from backend.models.sam2.predictor import Sam2Predictor
from backend.services.mask_tracking import MaskTracking
from backend.services.intelligent_search import color_evidence, evaluate_search
from backend.services.query_processor import prepare_query
from backend.services.webcam_session import WebcamSession
from backend.utils.image_utils import bgr_to_rgb, load_image, rgb_to_bgr
from backend.utils.video_capture import ReplaySource
from scripts.benchmark_detector import latency_summary
from scripts.benchmark_preview import peak_working_set
from scripts.detect_webcam import preview_canvas, run_preview, screenshot


def make_replay(path, image):
    width, height = image.size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24., image.size)
    try:
        if not writer.isOpened():
            raise OSError("Cannot create local replay fixture.")
        bgr = rgb_to_bgr(image)
        for index in range(480):
            dx = int(18 * np.sin(index / 36))
            writer.write(cv2.warpAffine(bgr, np.float32([[1, 0, dx], [0, 1, 0]]), (width, height)))
    finally:
        writer.release()


def measure_conditions(image):
    bgr = rgb_to_bgr(image)
    text = "Find the remote control between two cats"
    plan = prepare_query(text).plan
    # The fixed regions exercise CPU costs independently of detector outcomes.
    rows = [{"detection_id": index, "label": label, "matching_score": 1., "box_xyxy": box}
            for index, (label, box) in enumerate((
                ("cat", (342, 23, 636, 374)), ("cat", (12, 52, 317, 472)),
                ("remote control", (187, 92, 266, 155)),
            ))]
    masks = {}
    for row in rows:
        x1, y1, x2, y2 = row["box_xyxy"]
        bitmap = np.zeros(bgr.shape[:2], bool)
        bitmap[y1:y2, x1:x2] = True
        masks[row["detection_id"]] = bitmap
    colors = color_evidence(bgr, rows, masks)
    actions = {
        "parse_ms": lambda: prepare_query(text),
        "color_three_masks_ms": lambda: color_evidence(bgr, rows, masks),
        "spatial_filter_ms": lambda: evaluate_search(plan, rows, image.size, colors),
    }
    timings = {}
    for name, action in actions.items():
        action()
        samples = []
        for _ in range(300):
            started = perf_counter()
            action()
            samples.append((perf_counter() - started) * 1000)
        timings[name] = latency_summary(samples)
    return timings


def measure(session, output, duration, preview):
    data = {}
    def sample():
        deadline = monotonic() + 60.
        while not session.stopped.wait(.02):
            status = session.summary()
            if status["inferences_completed"] >= 2 and (not session.mask_engine or status["events"].get("mask_propagations", 0)):
                break
            if status["inference_error"] or status["segmentation_error"] or monotonic() > deadline:
                session.stopped.set()
                return
        if session.stopped.is_set():
            return
        before = session.summary()
        start = monotonic()
        last_frame = None
        aligned_ages = []
        evidence_ages = []
        aligned_counts = []
        ids = set()
        previous_ids = frozenset()
        visibility_changes = 0
        while monotonic() - start < duration and not session.stopped.wait(.01):
            view = session.view()
            if view.frame is None or view.frame.sequence == last_frame:
                continue
            last_frame = view.frame.sequence
            if not preview:
                preview_canvas(view, session.mask_view, session.mask_opacity, False, str(session.detector.device))
                session.record_display()
            if session.mask_engine:
                items = view.mask_instances or ()
                aligned_counts.append(len(items))
                if items:
                    aligned_ages.append((monotonic() - view.frame.captured_at) * 1000)
                    evidence_ages.append((monotonic() - view.detection.frame.captured_at) * 1000)
                current_ids = frozenset(item.object_id for item in items)
                visibility_changes += previous_ids != current_ids
                ids.update(current_ids)
                previous_ids = current_ids
        elapsed = monotonic() - start
        after = session.summary()
        masks = [row for row in after["mask_samples"]
                 if row["frame"] > (before["mask_samples"][-1]["frame"] if before["mask_samples"] else 0)]
        if session.mask_engine:
            saved = screenshot(session, output)
            data["screenshot"] = str(saved) if saved else None
        data.update({
            "duration_s": elapsed,
            "capture_fps": (after["frames_captured"] - before["frames_captured"]) / elapsed,
            "display_fps": (after["frames_displayed"] - before["frames_displayed"]) / elapsed,
            "display_method": "OpenCV window" if preview else "headless render",
            "dino_fps": (after["inferences_completed"] - before["inferences_completed"]) / elapsed,
            "mask_fps": len(masks) / elapsed, "propagation_fps": sum(row["propagated"] for row in masks) / elapsed,
            "flow_fps": (after["tracking_updates"] - before["tracking_updates"]) / elapsed,
            "mask_latency_ms": latency_summary([row["latency_ms"] for row in masks]) if masks else None,
            "mask_publication_age_ms": latency_summary([row["age_ms"] for row in masks]) if masks else None,
            "aligned_frame_age_ms": latency_summary(aligned_ages) if aligned_ages else None,
            "visible_sam_evidence_age_ms": latency_summary(evidence_ages) if evidence_ages else None,
            "aligned_mask_counts": {count: aligned_counts.count(count) for count in set(aligned_counts)},
            "visible_ids": sorted(ids), "visibility_changes": visibility_changes,
            "resident_peak_bytes": peak_working_set(),
        })
    def monitor():
        try:
            sample()
        finally:
            session.stopped.set()

    watcher = Thread(target=monitor, daemon=True)
    try:
        if preview:
            watcher.start()
            run_preview(session, output)
        else:
            session.start()
            monitor()
    finally:
        session.stop(timeout=15)
        if preview:
            watcher.join(3)
    return {**data, "session": session.summary()}


def exercise_loss(tracker, detector, image):
    """Controlled images; record model outcomes instead of assuming reacquisition."""
    detector.load()
    tracker.predictor.load()
    source = rgb_to_bgr(image)
    width, height = image.size
    partial = source.copy()
    partial[180:290, 175:320] = 30
    fast = cv2.warpAffine(source, np.float32([[1, 0, 100], [0, 1, 0]]), (width, height))
    leave = np.full_like(source, 30)
    scenes = [("entry", source), ("partial_occlusion", partial), ("fast_motion", fast),
              ("full_occlusion", leave), ("exit", leave), ("reentry", source), ("visible_again", source)]
    query = prepare_query("a cat and a remote control")
    start = monotonic()
    rows = []
    try:
        for name, frame in scenes:
            rgb = bgr_to_rgb(frame)
            _, detected, update = tracker.step(rgb, 0, True, lambda: detector.detect(rgb, query))
            rows.append({"scene": name, "elapsed_s": monotonic() - start, "redetected": detected,
                         "objects": [(item.object_id, item.state, item.mask.area) for item in update.instances] if update else [],
                         "lost": update.lost if update else None, "failure": tracker.failure})
        return {"scenes": rows, "loss_transitions": tracker.identities.losses,
                "reacquisitions": tracker.identities.reacquired, "expired": tracker.identities.removed}
    finally:
        tracker.predictor.close()


def main():
    parser = argparse.ArgumentParser(description="Compare detection and SAM 2 using a public image replay.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=8.)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--loss", action="store_true")
    parser.add_argument("--objects", type=int, choices=(2, 3), default=2)
    parser.add_argument("--precision", choices=("fp32", "amp-fp16"), default="amp-fp16")
    parser.add_argument("--query", default="a cat and a remote control")
    args = parser.parse_args()
    config = DetectionConfig.from_env(device="cuda", offline=True, short_edge=640, long_edge=1024,
                                      precision=args.precision)
    detector = GroundingDinoDetector(config)
    sam = Sam2Settings(config.cache_dir, "cuda", args.precision, max_objects=args.objects,
                       history=4 if args.objects == 2 else 6, mask_interval=.45 if args.objects == 2 else .30)
    image = load_image(args.image, config.max_image_pixels)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.loss:
        report = exercise_loss(MaskTracking(Sam2Predictor(sam, video=True)), detector, image)
        name = "loss.json"
    else:
        with TemporaryDirectory() as folder:
            clip = Path(folder) / "public_replay.avi"
            make_replay(clip, image)
            query = args.query
            baseline = WebcamSession(ReplaySource(clip), detector, query=query, min_interval=.10, tracking=True)
            candidate = WebcamSession(ReplaySource(clip), detector, query=query, min_interval=.10,
                                      mask_engine=MaskTracking(Sam2Predictor(sam, video=True)), segment=True,
                                      mask_tracking=True, warmup=True)
            baseline.mask_view, baseline.mask_opacity = "both", .40
            candidate.mask_view, candidate.mask_opacity = "both", .40
            report = {"baseline": measure(baseline, args.output_dir, args.seconds, args.preview),
                      "sam2": measure(candidate, args.output_dir, args.seconds, args.preview)}
            if prepare_query(query).plan is not None:
                report["intelligent_search_microbench"] = measure_conditions(image)
            name = "replay.json"
    (args.output_dir / name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output_dir / name)


if __name__ == "__main__":
    main()
