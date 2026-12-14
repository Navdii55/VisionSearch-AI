import argparse
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np

from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.utils.image_utils import load_image, rgb_to_bgr
from backend.utils.video_capture import CameraSource, ReplaySource
from scripts.benchmark_detector import latency_summary
from scripts.detect_webcam import add_live_arguments, camera_settings, create_session, live_config


def write_fixture(path, image_path, settings, max_pixels):
    image = load_image(image_path, max_pixels)
    image.thumbnail((settings.width, settings.height))
    bgr = rgb_to_bgr(image)
    canvas = np.full((settings.height, settings.width, 3), 24, dtype=np.uint8)
    left, top = (settings.width - image.width) // 2, (settings.height - image.height) // 2
    canvas[top:top + image.height, left:left + image.width] = bgr
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), settings.fps,
                             (settings.width, settings.height))
    try:
        if not writer.isOpened():
            raise OSError("OpenCV could not encode the local MJPEG replay fixture.")
        for _ in range(settings.fps):
            writer.write(canvas)
    finally:
        writer.release()


def benchmark(session, duration, warmup, warmup_timeout):
    try:
        session.start()
        startup_deadline = monotonic() + warmup_timeout
        while not session.stopped.is_set():
            stats = session.summary()
            if stats["inference_error"]:
                raise RuntimeError(stats["inference_error"])
            if stats["frames_captured"] and stats["inferences_completed"] >= warmup:
                break
            if monotonic() >= startup_deadline:
                raise TimeoutError("The warm-up did not complete within the configured timeout.")
            session.stopped.wait(.05)
        initial = session.summary()
        start = monotonic()
        session.stopped.wait(duration)
        end = monotonic()
        final = session.summary()
        if final["capture_error"] or final["inference_error"] or session.stopped.is_set():
            raise RuntimeError(final["capture_error"] or final["inference_error"] or "Capture ended early.")
        samples = session.inference_samples(start, end)
        elapsed = end - start
        periods = {
            "measured_seconds": elapsed,
            "capture_frames": final["frames_captured"] - initial["frames_captured"],
            "inferences_completed": len(samples),
            "capture_fps": (final["frames_captured"] - initial["frames_captured"]) / elapsed,
            "inference_fps": len(samples) / elapsed,
            "forward_ms": latency_summary([sample.inference_ms for sample in samples]) if samples else None,
            "detector_ms": latency_summary([sample.total_ms for sample in samples]) if samples else None,
            "tensor_shapes_nchw": sorted({sample.tensor_shape_nchw for sample in samples}),
            "peak_allocated_bytes": max((sample.allocated_peak_bytes for sample in samples
                                         if sample.allocated_peak_bytes is not None), default=None),
            "peak_reserved_bytes": max((sample.reserved_peak_bytes for sample in samples
                                        if sample.reserved_peak_bytes is not None), default=None),
        }
    finally:
        session.stop()
    return {"measured": periods, "session": session.summary()}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure headless camera/replay throughput and inference separately.")
    add_live_arguments(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--physical-camera", action="store_true",
                        help="Explicitly opt in to opening the camera selected by --camera.")
    source.add_argument("--replay", type=Path, help="Pace OpenCV file decoding at the file's encoded FPS.")
    source.add_argument("--replay-image", type=Path, help="Create a temporary MJPEG loop from a local image.")
    parser.add_argument("--seconds", type=float, default=12.)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--warmup-timeout", type=float, default=90.)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not all(isfinite(value) and value > 0 for value in (args.seconds, args.warmup_timeout)) or args.warmup < 1:
        parser.error("Measurement and warm-up durations must be positive, with at least one warm-up inference.")
    if not args.query:
        parser.error("--query is required for inference benchmarking.")
    try:
        config = live_config(args)
        settings = camera_settings(args)
        detector = GroundingDinoDetector(config)
        with TemporaryDirectory() as directory:
            if args.replay_image:
                replay = Path(directory) / "fixture.avi"
                write_fixture(replay, args.replay_image, settings, config.max_image_pixels)
                frames = ReplaySource(replay)
            else:
                frames = CameraSource(settings) if args.physical_camera else ReplaySource(args.replay)
            session = create_session(args, frames, detector)
            report = benchmark(session, args.seconds, args.warmup, args.warmup_timeout)
        report.update(precision=config.precision, model=config.model_id, revision=config.model_revision,
                      offline=config.offline, warmup_inferences=args.warmup, min_interval=args.min_interval,
                      stale_seconds=session.stale_seconds,
                      replay_image=str(args.replay_image.resolve()) if args.replay_image else None)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
        print(json.dumps(report["measured"], indent=2), flush=True)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
