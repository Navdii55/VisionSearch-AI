import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.services.webcam_session import WebcamSession
from backend.utils.video_capture import CameraSettings, ReplaySource
from backend.utils.webcam_overlay import render_webcam
from scripts.benchmark_detector import latency_summary
from scripts.benchmark_webcam import write_fixture
from scripts.detect_webcam import overlay_detections

PROFILES = [(480, 800, "fp32"), (480, 800, "amp-fp16"), (640, 1024, "fp32"),
            (640, 1024, "amp-fp16"), (800, 1333, "fp32")]
INTERVALS = (0., .10, .25, .50)


def sample(session, seconds):
    deadline = monotonic() + 45
    while session.summary()["inferences_completed"] < 2:
        view = session.view()
        if view.error or session.stopped.wait(.01) or monotonic() >= deadline:
            raise RuntimeError(view.error or "Matrix warm-up did not complete.")
        if view.frame:
            render_webcam(view.frame, view, overlay_detections(view), str(session.detector.device))
    before = session.summary()
    first = monotonic()
    target = first + seconds
    renders = 0
    last_frame = None
    ages = []
    while monotonic() < target and not session.stopped.is_set():
        view = session.view()
        if view.error:
            raise RuntimeError(view.error)
        if view.frame and view.frame.sequence != last_frame:
            render_webcam(view.frame, view, overlay_detections(view), str(session.detector.device))
            last_frame = view.frame.sequence
            renders += 1
            age = view.tracking.age_s if view.tracking else view.detection_age_s
            if age is not None and (view.detection or (view.tracking and view.tracking.tracks)):
                ages.append(age * 1000)
        session.stopped.wait(.002)
    end = monotonic()
    after = session.summary()
    samples = session.inference_samples(first, end)
    elapsed = end - first
    return {
        "duration_s": elapsed, "capture_fps": (after["frames_captured"] - before["frames_captured"]) / elapsed,
        "headless_render_fps": renders / elapsed, "inference_fps": len(samples) / elapsed,
        "tracking_fps": (after["tracking_updates"] - before["tracking_updates"]) / elapsed,
        "samples": len(samples),
        "detector_ms": latency_summary([sample.total_ms for sample in samples]) if samples else None,
        "evidence_age_ms": latency_summary(ages) if ages else None,
        "peak_allocated_bytes": max((sample.allocated_peak_bytes for sample in samples
                                     if sample.allocated_peak_bytes is not None), default=None),
        "peak_reserved_bytes": max((sample.reserved_peak_bytes for sample in samples
                                    if sample.reserved_peak_bytes is not None), default=None),
        "tensor_shapes_nchw": sorted({sample.tensor_shape_nchw for sample in samples}),
        "capture_error": after["capture_error"],
    }


def main():
    parser = argparse.ArgumentParser(description="Compare phase 2.1 CUDA inference profiles on paced file replay.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=5.)
    args = parser.parse_args()
    detector = GroundingDinoDetector(DetectionConfig.from_env(device="cuda", offline=True, precision="fp32"))
    detector.load()
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        clip = Path(directory) / "replay.avi"
        write_fixture(clip, args.image, CameraSettings(), detector.config.max_image_pixels)
        for short, long, precision in PROFILES:
            detector.config = replace(detector.config, short_edge=short, long_edge=long, precision=precision)
            for interval in INTERVALS:
                session = WebcamSession(ReplaySource(clip), detector, query="Find a cat and a remote control",
                                        min_interval=interval, tracking=True, confirmations=1)
                try:
                    session.start()
                    report = sample(session, args.seconds)
                finally:
                    if session.stop(timeout=15):
                        raise RuntimeError("Benchmark worker did not stop.")
                row = {"short_edge": short, "long_edge": long, "precision": precision,
                       "min_interval_s": interval, **report}
                results.append(row)
                args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                print(short, long, precision, interval, report["samples"], flush=True)


if __name__ == "__main__":
    main()
