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
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.services.query_processor import phrase_key
from backend.services.webcam_session import Telemetry, WebcamSession
from backend.utils.result_exporter import export_result
from backend.utils.video_capture import BACKENDS, CameraSettings, CameraSource
from backend.utils.webcam_overlay import render_webcam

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
    return DetectionConfig.from_env(**options)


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
    return WebcamSession(source, detector, query=args.query, min_interval=args.min_interval,
                         stale_seconds=stale, synonyms=args.synonyms, tracking=args.tracking,
                         confirmations=args.confirm_updates, strong_score=args.strong_score, verifier=verifier)


def overlay_detections(view):
    if view.tracking is not None:
        return [{**asdict(track.detection), "box_xyxy": track.box_xyxy, "detection_id": track.track_id,
                 "state": track.state, "origin": track.origin, "source_sequence": track.source_sequence,
                 "source_monotonic_s": track.source_time, "frame_sequence": track.frame_sequence}
                for track in view.tracking.tracks]
    return [asdict(item) for item in view.detection.inference.detections
            if item.verification is None or item.verification.status != "rejected"] if view.detection else []


def screenshot(session, output_dir):
    view = session.view()
    detection = view.detection
    frame = detection.frame if detection and view.tracking is None else view.frame
    if frame is None:
        return None
    if detection:
        view = replace(view, telemetry=Telemetry.from_result(detection.inference))
    detections = overlay_detections(view)
    canvas = render_webcam(frame, view, detections, str(session.detector.device),
                           synchronized=detection is not None)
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
        "ai_source_sequence": detection.frame.sequence if detection else None,
        "ai_candidates": [asdict(item) for item in detection.inference.detections] if detection else [],
        "detection_completed_monotonic_s": detection.completed_at if detection else None,
        "detection_age_s": view.tracking.age_s if view.tracking is not None else view.detection_age_s if detection else None,
        "total_detections": len(detections), "detections": detections,
        "category_counts": dict(Counter(phrase_key(row["label"]) for row in detections
                                        if row["state"] == "confirmed")) if view.tracking is not None else (
            detection.category_counts if detection else {}
        ),
        "timings_ms": asdict(detection.inference.timings) if detection else None,
        "verification_ms": view.telemetry.verification_ms if view.telemetry else None,
    }
    return export_result(output_dir / "screenshots", metadata, canvas)


def run_preview(session, output_dir):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    device = str(session.detector.device)
    editor = None
    notice = ""
    next_hud = 0.
    last_frame = None
    last_render = None
    last_detection = None
    drawn = []
    try:
        cv2.resizeWindow(WINDOW, 1100, 720)
        session.start()
        while not session.stopped.is_set():
            view = session.view()
            sequence = view.frame.sequence if view.frame else None
            signal = (sequence, view.search.generation, view.detection is not None, editor, notice)
            now = monotonic()
            if signal != last_render or now >= next_hud:
                if view.tracking is not None:
                    drawn = overlay_detections(view)
                elif not view.detection:
                    drawn = []
                elif last_render is None or last_detection is not view.detection:
                    drawn = overlay_detections(view)
                canvas = render_webcam(view.frame, view, drawn, device, editor=editor, notice=notice)
                cv2.imshow(WINDOW, canvas)
                if sequence is not None and sequence != last_frame:
                    session.record_display()
                last_frame, last_render = sequence, signal
                last_detection = view.detection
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
            session.stop()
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
