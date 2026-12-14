import argparse
import ctypes
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.services.webcam_session import WebcamSession
from backend.utils.video_capture import CameraSettings, ReplaySource
from scripts.benchmark_webcam import write_fixture
from scripts.detect_webcam import run_preview, screenshot


def peak_working_set():
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    class ProcessMemory(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
            )
        ]

    counters = ProcessMemory(size=ctypes.sizeof(ProcessMemory))
    current_process = ctypes.windll.kernel32.GetCurrentProcess
    current_process.restype = wintypes.HANDLE
    read_counters = ctypes.windll.psapi.GetProcessMemoryInfo
    read_counters.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD)
    return counters.peak_working_set if read_counters(current_process(), ctypes.byref(counters), counters.size) else None


def measure(session, output, seconds, save):
    result = {}

    def monitor():
        try:
            deadline = monotonic() + 40
            while session.summary()["inferences_completed"] < 3:
                if session.stopped.wait(.03) or monotonic() > deadline:
                    return
            before = session.summary()
            start = monotonic()
            if session.stopped.wait(seconds):
                return
            elapsed = monotonic() - start
            after = session.summary()
            result.update({name: (after[key] - before[key]) / elapsed for name, key in (
                ("capture_fps", "frames_captured"), ("display_fps", "frames_displayed"),
                ("inference_fps", "inferences_completed"), ("tracking_fps", "tracking_updates"),
            )})
            if save:
                directory = screenshot(session, output)
                result["screenshot"] = str(directory) if directory else None
        finally:
            session.stopped.set()

    observer = Thread(target=monitor, daemon=True)
    observer.start()
    try:
        run_preview(session, output)
    finally:
        session.stop(timeout=15)
        observer.join(2)
    if not result:
        raise RuntimeError("The native preview closed before a measurement was captured.")
    return {**result, "session": session.summary()}


def main():
    parser = argparse.ArgumentParser(description="Measure native display FPS using paced replay without camera access.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=6.)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detector = GroundingDinoDetector(DetectionConfig.from_env(
        device="cuda", offline=True, short_edge=640, long_edge=1024, precision="fp32", phrase_scoring=False,
    ))
    with TemporaryDirectory() as directory:
        clip = Path(directory) / "preview.avi"
        write_fixture(clip, args.image, CameraSettings(), detector.config.max_image_pixels)
        query = "Find a cat and a remote control"
        before = WebcamSession(ReplaySource(clip), detector, query=query, min_interval=.5)
        baseline = measure(before, args.output_dir, args.seconds, False)
        detector.config = replace(detector.config, short_edge=480, long_edge=800, precision="amp-fp16",
                                  phrase_scoring=True, box_threshold=.40, text_threshold=.40, nms_iou=.5)
        after = WebcamSession(ReplaySource(clip), detector, query=query, synonyms=True,
                              min_interval=.1, tracking=True)
        optimized = measure(after, args.output_dir, args.seconds, True)
    output = {"baseline": baseline, "optimized": optimized, "peak_process_working_set_bytes": peak_working_set()}
    (args.output_dir / "measurement.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for name, row in (("baseline", baseline), ("optimized", optimized)):
        print(name, {key: value for key, value in row.items() if key != "session"}, flush=True)


if __name__ == "__main__":
    main()
