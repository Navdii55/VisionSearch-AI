import argparse
from collections import Counter
from contextlib import suppress
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import cv2

from backend.core.config import DetectionConfig
from backend.core.device import resolve_device
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.models.sam2.config import MODEL_ID as SAM_MODEL, MODEL_REVISION as SAM_REVISION
from backend.models.sam2.predictor import Sam2Predictor
from backend.services.intelligent_search import evaluate_search
from backend.services.mask_tracking import MaskTracking
from backend.services.segmentation import VIEWS, mask_artifacts, paint_masks
from backend.services.query_processor import phrase_key
from backend.services.webcam_session import Telemetry, WebcamSession
from backend.utils.result_exporter import export_result
from backend.utils.video_capture import BACKENDS, CameraSettings, CameraSource
from backend.utils.visualization import draw_boxes
from backend.utils.webcam_overlay import render_webcam
from scripts.sam_arguments import add_sam_arguments, sam_settings

WINDOW = "VisionSearch AI | Live detection"
LOGGER = logging.getLogger(__name__)
PRESETS = {"fast": (480, 800), "balanced": (640, 1024), "quality": (800, 1333)}
THRESHOLD_KEYS = {"[": ("box_threshold", -.05), "]": ("box_threshold", .05),
                  "-": ("text_threshold", -.05), "=": ("text_threshold", .05)}


def add_live_arguments(parser):
    parser.add_argument("--query", help="Initial search. Press N in the preview to enter another.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--preset", choices=PRESETS, default="balanced")
    parser.add_argument("--precision", choices=("fp32", "amp-fp16"))
    parser.add_argument("--short-edge", type=int)
    parser.add_argument("--long-edge", type=int)
    parser.add_argument("--box-threshold", type=float)
    parser.add_argument("--text-threshold", type=float)
    parser.add_argument("--nms-iou", type=float)
    parser.add_argument("--phrase-scoring", action="store_true", default=None)
    parser.add_argument("--synonyms", action="store_true")
    parser.add_argument("--tracking", action="store_true")
    parser.add_argument("--confirm-updates", type=int, default=2)
    parser.add_argument("--strong-score", type=float, default=.65)
    parser.add_argument("--clip-device", choices=("cpu", "cuda"), help="Optional local CLIP verification.")
    parser.add_argument("--offline", action="store_true", default=None)
    parser.add_argument("--min-interval", type=float, default=.5, metavar="SECONDS")
    parser.add_argument("--stale-seconds", type=float, help="Default is 1.5 on CUDA and 10 on CPU.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--backend", choices=("auto", *BACKENDS), default="auto")
    add_sam_arguments(parser)
    parser.add_argument("--mask-inset", action="store_true", help="Show the original SAM result in an inset.")


def live_config(args, **extra):
    options = dict(extra)
    for name in ("device", "precision", "box_threshold", "text_threshold", "offline", "nms_iou", "phrase_scoring"):
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    for name, default in zip(("short_edge", "long_edge"), PRESETS[args.preset], strict=True):
        value = getattr(args, name)
        if value is not None or f"VISIONSEARCH_{name.upper()}" not in os.environ:
            options[name] = default if value is None else value
    config = DetectionConfig.from_env(**options)
    if (args.segment and args.precision is None and "VISIONSEARCH_PRECISION" not in os.environ
            and resolve_device(config.device).type == "cuda"):
        config = replace(config, precision="amp-fp16")
    return config


def camera_settings(args):
    return CameraSettings(args.camera, args.width, args.height, args.camera_fps, args.backend)


def create_session(args, source, detector):
    stale = args.stale_seconds
    if stale is None:
        stale = 1.5 if detector.device.type == "cuda" else 10.
    verifier = None
    if args.clip_device:
        from backend.models.clip.verifier import ClipVerifier
        verifier = ClipVerifier(detector.config.cache_dir, args.clip_device)
    engine = MaskTracking(Sam2Predictor(sam_settings(args, detector, stale=stale, live=True), video=True))
    session = WebcamSession(source, detector, query=args.query, min_interval=args.min_interval,
                         stale_seconds=stale, synonyms=args.synonyms, tracking=args.tracking,
                         confirmations=args.confirm_updates, strong_score=args.strong_score, verifier=verifier,
                         mask_engine=engine, segment=args.segment, mask_tracking=args.tracking, warmup=True)
    session.mask_view = args.mask_view
    session.mask_opacity = args.mask_opacity
    session.mask_inset = args.mask_inset
    return session


def overlay_detections(view):
    if view.detection and view.detection.segmentation is not None:
        return [{**item.detection, "box_xyxy": item.mask.box, "detection_id": item.object_id,
                 "state": item.state, "origin": "SAM+flow" if view.mask_instances is not None and
                 view.frame.sequence != view.detection.frame.sequence else "SAM"}
                for item in (view.detection.segmentation.instances if view.mask_instances is None else view.mask_instances)]
    if view.tracking is not None:
        return [{**asdict(track.detection), "box_xyxy": track.box_xyxy, "detection_id": track.track_id,
                 "source_detection_id": track.detection.detection_id,
                 "state": track.state, "origin": track.origin, "source_sequence": track.source_sequence,
                 "source_monotonic_s": track.source_time, "frame_sequence": track.frame_sequence}
                for track in view.tracking.tracks]
    return [asdict(item) for item in view.detection.inference.detections
            if item.verification is None or item.verification.status != "rejected"] if view.detection else []


def search_view(view, rows, instances, frame):
    query = view.search.query
    if query is None or query.plan is None:
        return None
    detection = view.detection
    evidence = (detection.colors or {}) if detection else {}
    if view.tracking is not None:
        evidence = {row["detection_id"]: evidence.get(row["source_detection_id"]) for row in rows
                    if detection and row["source_sequence"] == detection.frame.sequence}
    masks = {item.object_id: item.mask.data for item in instances}
    areas = {item.object_id: item.mask.area for item in instances}
    size = frame.bgr.shape[1::-1] if frame is not None else (1, 1)
    result = evaluate_search(query.plan, rows, size, evidence, masks, areas=areas)
    class_uncertain = detection and any(item.verification and item.verification.status == "uncertain"
                                      for item in detection.inference.detections)
    if not query.plan.unsupported and (detection is None or (
        detection.segmentation is not None and
        len(rows) < sum(item.verification is None or item.verification.status == "verified"
                        for item in detection.inference.detections)
    )):
        result["status"] = "uncertain"
        result["issues"].append("waiting for fresh geometry" if not detection else "some detections lack aligned masks")
        if query.plan.rank or query.plan.references:
            for row in result["objects"]:
                if row["role"] == "match":
                    row["role"] = "candidate"
            result["matching_count"] = 0
    if class_uncertain and not query.plan.unsupported and "target color or category uncertain" not in result["issues"]:
        result["status"] = "uncertain"
        result["issues"].append("CLIP classification uncertain")
        if query.plan.rank or query.plan.references:
            for row in result["objects"]:
                if row["role"] == "match":
                    row["role"] = "candidate"
            result["matching_count"] = 0
    result["geometry_frame_sequence"] = frame.sequence if frame is not None and detection else None
    return result


def search_overlays(search, rows):
    return [row for row in search["objects"] if row["role"] in {"match", "reference"}] if search else rows


def screenshot(session, output_dir):
    view = session.view()
    detection = view.detection
    masks = detection.segmentation if detection else None
    aligned = bool(masks and view.mask_instances and not getattr(session, "mask_inset", False))
    frame = detection.frame if detection and (masks is not None or view.tracking is None) else view.frame
    if aligned:
        frame = view.frame
    elif masks is not None:
        view = replace(view, mask_instances=None)
    if frame is None:
        return None
    if detection:
        view = replace(view, telemetry=Telemetry.from_result(detection.inference))
    detections = overlay_detections(view)
    images = None
    instances = (view.mask_instances if aligned else masks.instances) if masks is not None else ()
    search = search_view(view, detections, instances, frame)
    detections = search_overlays(search, detections)
    roles = {row["detection_id"]: row["role"] for row in detections} if search else None
    if masks is not None:
        mode, opacity = session.mask_view, session.mask_opacity
        images = mask_artifacts(frame.bgr, instances, opacity)
        painted = replace(frame, bgr=paint_masks(frame.bgr, instances, mode, opacity, roles=roles))
        canvas = frame.bgr if mode == "original" else render_webcam(
            painted, view, detections if mode in {"boxes", "both"} else [],
            str(session.detector.device), synchronized=True, search=search)
    else:
        canvas = render_webcam(frame, view, detections, str(session.detector.device),
                               synchronized=detection is not None, search=search)
    config = session.detector.config
    metadata = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "capture_sequence": frame.sequence,
        "capture_monotonic_s": frame.captured_at,
        "capture_size_wh": (frame.bgr.shape[1], frame.bgr.shape[0]),
        "query_generation": view.search.generation,
        "query": asdict(view.search.query) if view.search.query else None,
        "thresholds": {"box": view.search.box_threshold, "text": view.search.text_threshold},
        "device": str(session.detector.device), "precision": config.precision,
        "model": config.model_id, "revision": config.model_revision,
        "detection_frame_sequence": frame.sequence if detections or (detection and view.tracking is None) else None,
        "ai_source_sequence": masks.anchor_sequence if masks else detection.frame.sequence if detection else None,
        "ai_candidates": [asdict(item) for item in detection.inference.detections] if detection else [],
        "detection_completed_monotonic_s": detection.completed_at if detection else None,
        "detection_age_s": view.tracking.age_s if view.tracking is not None else view.detection_age_s if detection else None,
        "total_detections": len(detections), "detections": detections,
        "category_counts": dict(Counter(phrase_key(row["label"]) for row in detections
                                        if row["state"] == "confirmed")) if view.tracking is not None else (
            dict(Counter(phrase_key(row["label"]) for row in detections)) if masks is not None else
            detection.category_counts if detection else {}
        ),
        "timings_ms": asdict(detection.inference.timings) if detection else None,
        "verification_ms": view.telemetry.verification_ms if view.telemetry else None,
    }
    if masks is not None:
        metadata["segmentation"] = {"model": SAM_MODEL, "revision": SAM_REVISION,
                                    "propagated": masks.propagated, "latency_ms": masks.latency_ms,
                                    "sam_frame_sequence": detection.frame.sequence,
                                    "flow_projected": frame.sequence != detection.frame.sequence,
                                    "objects": [item.metadata(frame.sequence, view.search.generation)
                                                for item in instances]}
    if search is not None:
        metadata["intelligent_search"] = search
        metadata["total_detections"] = search["matching_count"]
        metadata["category_counts"] = dict(Counter(row["category"] for row in detections if row["role"] == "match"))
    return export_result(output_dir / "screenshots", metadata, canvas, images=images)


def result_inset(frame, source, instances, rows, mode, opacity, roles=None):
    preview = paint_masks(source, instances, mode, opacity, roles=roles) if instances else source
    height, width = preview.shape[:2]
    if mode in {"boxes", "both"}:
        preview = preview.copy()
        draw_boxes(preview, rows, (0, 0, width, height), .50)
    canvas = frame.bgr.copy()
    cols = max(1, canvas.shape[1] * 2 // 5)
    rows = min(max(1, round(height * cols / width)), canvas.shape[0])
    canvas[:rows, -cols:] = cv2.resize(preview, (cols, rows))
    return replace(frame, bgr=canvas)


def preview_canvas(view, mode, opacity, inset, device, **hud):
    frame = view.frame
    detection = view.detection
    masks = detection.segmentation if detection else None
    plan = view.search.query.plan if view.search.query else None
    source = bool(detection and ((masks is not None and inset) or
                                  (plan and masks is None and view.tracking is None)))
    if source:
        view = replace(view, mask_instances=None, mask_inset=True)
    elif masks is not None and view.mask_instances is None:
        view = replace(view, mask_instances=())
    instances = (masks.instances if source else view.mask_instances or ()) if masks is not None else ()
    drawn = overlay_detections(view)
    search = search_view(view, drawn, instances, detection.frame if source else frame)
    drawn = search_overlays(search, drawn)
    roles = {row["detection_id"]: row["role"] for row in drawn} if search else None
    if source:
        if mode != "original" or masks is None:
            frame = result_inset(frame, detection.frame.bgr, instances, drawn, mode if masks else "boxes", opacity, roles)
        drawn = []
    elif masks is not None:
        if instances and mode != "original":
            frame = replace(frame, bgr=paint_masks(frame.bgr, instances, mode, opacity,
                                                   labels=mode != "both", roles=roles))
        if mode not in {"boxes", "both"}:
            drawn = []
    return render_webcam(frame, view, drawn, device, search=search, **hud)


def run_preview(session, output_dir):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    device = str(session.detector.device)
    editor = None
    notice = ""
    next_hud = 0.
    last_frame = None
    last_render = None
    try:
        cv2.resizeWindow(WINDOW, 1100, 720)
        session.start()
        while not session.stopped.is_set():
            view = session.view()
            sequence = view.frame.sequence if view.frame else None
            signal = (sequence, view.search.generation, view.detection.update_index if view.detection else None,
                      view.detection.frame.sequence if view.detection else None, editor, notice)
            now = monotonic()
            if signal != last_render or now >= next_hud:
                canvas = preview_canvas(view, session.mask_view, session.mask_opacity,
                                        getattr(session, "mask_inset", False), device, editor=editor, notice=notice)
                cv2.imshow(WINDOW, canvas)
                if sequence is not None and sequence != last_frame:
                    session.record_display()
                last_frame, last_render = sequence, signal
                next_hud = now + .1
            key = cv2.waitKeyEx(5)
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
            if key == -1:
                continue
            if editor is not None:
                if key == 27:
                    editor, notice = None, ""
                elif key in (10, 13):
                    try:
                        session.set_query(editor)
                        editor, notice = None, ""
                    except ValueError as error:
                        notice = str(error)
                elif key in (8, 127):
                    editor = editor[:-1]
                elif 32 <= key < 127 and len(editor) < 512:
                    editor += chr(key)
                continue
            command = chr(key).lower() if 32 <= key < 127 else ""
            if key == 27 or command == "q":
                break
            if command == "n":
                editor, notice = "", ""
            elif command == " ":
                session.toggle_pause()
                notice = ""
            elif command == "r":
                session.set_query(None)
                notice = "Query cleared. Press N for a new search."
            elif command in THRESHOLD_KEYS:
                session.adjust_threshold(*THRESHOLD_KEYS[command])
                notice = ""
            elif command == "m" and session.mask_engine is not None:
                session.change_segmentation(toggle=True)
                notice = "Segmentation mode toggled."
            elif command == "t" and session.mask_engine is not None:
                session.change_segmentation(tracking=True)
                notice = "Temporal SAM 2 tracking toggled."
            elif command == "x" and session.mask_engine is not None:
                session.change_segmentation()
                notice = "Tracking state reset."
            elif command == "v" and session.mask_engine is not None:
                session.mask_view = VIEWS[(VIEWS.index(session.mask_view) + 1) % len(VIEWS)]
                notice = f"Mask view: {session.mask_view}."
            elif command == "i" and session.mask_engine is not None:
                session.mask_inset = not getattr(session, "mask_inset", False)
                notice = "Delayed SAM inset." if session.mask_inset else "Frame-aligned masks on the main feed."
            elif command in {",", "."} and session.mask_engine is not None:
                session.mask_opacity = min(1., max(0., session.mask_opacity + (.1 if command == "." else -.1)))
                notice = f"Mask opacity: {session.mask_opacity:.0%}."
            elif command == "s":
                try:
                    path = screenshot(session, output_dir)
                    notice = f"Saved screenshot {path.name}" if path else "Camera frame not available yet."
                    if path:
                        LOGGER.info("Saved screenshot to %s", path)
                except (OSError, cv2.error) as error:
                    notice = f"Could not save screenshot: {error}"
    finally:
        with suppress(cv2.error):
            cv2.destroyWindow(WINDOW)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search a webcam feed with an asynchronous Grounding DINO worker.")
    add_live_arguments(parser)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    session = output_dir = None
    exit_error = None
    try:
        config = live_config(args, **({"output_dir": args.output_dir} if args.output_dir is not None else {}))
        logging.basicConfig(level=config.log_level, format="%(levelname)s %(message)s")
        settings = camera_settings(args)
        session = create_session(args, CameraSource(settings), GroundingDinoDetector(config))
        config.output_dir.mkdir(parents=True, exist_ok=True)
        output_dir = Path(mkdtemp(prefix="webcam-", dir=config.output_dir))
        run_preview(session, output_dir)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        exit_error = str(error)
    finally:
        if session is not None:
            session.stop(timeout=15 if session.view().search.segment else 5)
            report = session.summary()
            exit_error = exit_error or report["capture_error"] or (
                "Worker shutdown timed out." if report["workers_pending_shutdown"] else None
            )
            if output_dir is not None:
                screenshots = output_dir / "screenshots"
                report.update(
                    model=config.model_id, revision=config.model_revision, precision=config.precision,
                    offline=config.offline, preset=args.preset, requested_capture=asdict(settings),
                    model_size_short_long=(config.short_edge, config.long_edge),
                    stale_seconds=session.stale_seconds, min_interval=session.min_interval,
                    tracking=args.tracking, confirmations=args.confirm_updates, strong_score=args.strong_score,
                    synonyms=args.synonyms, phrase_scoring=config.phrase_scoring, clip_device=args.clip_device,
                    exit_error=exit_error, screenshots=sorted(path.name for path in screenshots.glob("detection-*")),
                )
                try:
                    (output_dir / "session.json").write_text(
                        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
                    )
                    LOGGER.info("Session report saved to %s", output_dir / "session.json")
                except (OSError, ValueError) as error:
                    LOGGER.error("Could not save session report: %s", error)
                    exit_error = exit_error or str(error)
    if exit_error:
        LOGGER.error("%s", exit_error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
