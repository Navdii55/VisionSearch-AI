from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest

from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import torch

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.detector import GroundingDinoDetector, InferenceResult, Timings
from backend.services.webcam_session import WebcamSession
from backend.utils.image_utils import rgb_to_bgr
from scripts.detect_webcam import screenshot
from tests.test_grounding_dino_smoke import IMAGE_REPO, IMAGE_REVISION


class TestSource:
    def __init__(self, frame=None, interval=.01, fail_open=False):
        self.frame = frame
        self.interval = interval
        self.count = 0
        self.released = Event()
        self.fail_open = fail_open

    def __enter__(self):
        if self.fail_open:
            raise OSError("Test capture could not open.")
        return self

    def __exit__(self, *_):
        self.released.set()

    def describe(self):
        return {"source": "test"}

    def read(self, stop):
        if stop.wait(self.interval):
            return None
        self.count += 1
        if self.frame is not None:
            return self.frame.copy()
        return np.full((72, 128, 3), self.count % 250, dtype=np.uint8)


class ControlledDetector:
    def __init__(self, gate=None):
        self.config = DetectionConfig()
        self.device = torch.device("cpu")
        self.model_load_ms = 0.
        self.calls = []
        self.gate = gate

    def detect(self, image, query, *, thresholds):
        self.calls.append((image.getpixel((0, 0))[0], query.normalized, thresholds, monotonic()))
        if len(self.calls) == 1 and self.gate is not None and not self.gate.wait(5):
            raise RuntimeError("Test timed out waiting for its inference gate.")
        return InferenceResult((), (1, 3, 72, 128), Timings(1., 2., 1., 4.), None)


def wait_for(predicate, timeout=5):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        value = predicate()
        if value:
            return value
        sleep(.005)
    raise AssertionError("Asynchronous condition was not reached before the deadline.")


class AsyncWebcamTest(unittest.TestCase):
    def start(self, source, detector, **settings):
        session = WebcamSession(source, detector, **settings)
        self.addCleanup(session.stop)
        session.start()
        return session

    def test_capture_advances_in_flight_and_latest_frame_replaces_backlog(self):
        gate = Event()
        source = TestSource()
        detector = ControlledDetector(gate)
        session = self.start(source, detector, query="Find a cup", min_interval=.15, stale_seconds=2)
        self.addCleanup(gate.set)
        wait_for(lambda: detector.calls)
        reading_before = session.view().frame.sequence
        newest = wait_for(lambda: (view := session.view()).frame.sequence >= reading_before + 8 and view.frame.sequence)
        self.assertEqual(len(detector.calls), 1)
        gate.set()
        wait_for(lambda: len(detector.calls) >= 2)
        self.assertGreaterEqual(detector.calls[1][0], newest)
        self.assertGreaterEqual(detector.calls[1][3] - detector.calls[0][3], .145)
        self.assertEqual(session.stop(), ())
        self.assertTrue(source.released.is_set())

    def test_query_generation_thresholds_pause_and_reset(self):
        gate = Event()
        detector = ControlledDetector(gate)
        session = self.start(TestSource(), detector, query="Find a cup", min_interval=.03, stale_seconds=2)
        self.addCleanup(gate.set)
        wait_for(lambda: detector.calls)
        session.set_query("Find a book")
        session.adjust_threshold("box_threshold", .1)
        self.assertIsNone(session.view().detection)
        gate.set()
        result = wait_for(lambda: session.view().detection)
        self.assertEqual(result.search.query.normalized, "a book.")
        self.assertEqual(detector.calls[1][2], (.5, .3))
        self.assertEqual(session.summary()["events"]["discarded_outdated"], 1)

        session.toggle_pause()
        held = session.view().frame.sequence
        wait_for(lambda: session.summary()["frames_captured"] >= held + 4)
        self.assertEqual(session.view().frame.sequence, held)
        self.assertIsNone(session.view().detection)
        session.toggle_pause()
        self.assertGreater(wait_for(lambda: session.view().detection).frame.sequence, held)
        session.set_query(None)
        self.assertIsNone(session.view().search.query)
        self.assertIsNone(session.view().detection)

    def test_stale_completion_and_visible_result_expiration(self):
        gate = Event()
        session = self.start(TestSource(), ControlledDetector(gate), query="a cup",
                             min_interval=.5, stale_seconds=.075)
        self.addCleanup(gate.set)
        wait_for(lambda: session.view().inference_busy)
        sleep(.10)
        gate.set()
        wait_for(lambda: session.summary()["events"].get("discarded_stale"))
        self.assertIsNone(session.view().detection)
        wait_for(lambda: session.view().detection)
        wait_for(lambda: session.view().detection is None)
        self.assertGreaterEqual(session.view().detection_age_s, .075)

    def test_camera_failure_and_idle_shutdown(self):
        broken = self.start(TestSource(fail_open=True), ControlledDetector())
        self.assertTrue(broken.stopped.wait(2))
        self.assertIn("could not open", broken.summary()["capture_error"])
        self.assertEqual(broken.stop(), ())
        source = TestSource()
        idle = self.start(source, ControlledDetector())
        wait_for(lambda: idle.view().frame)
        self.assertEqual(idle.stop(), ())
        self.assertTrue(source.released.is_set())

    def test_screenshot_uses_exact_detection_frame(self):
        session = self.start(TestSource(), ControlledDetector(), query="a cup",
                             min_interval=3., stale_seconds=2.)
        detection = wait_for(lambda: session.view().detection)
        wait_for(lambda: session.view().frame.sequence > detection.frame.sequence + 3)
        with TemporaryDirectory() as directory:
            output = screenshot(session, Path(directory))
            metadata = json.loads((output / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["capture_sequence"], detection.frame.sequence)
            self.assertEqual(metadata["capture_sequence"], metadata["detection_frame_sequence"])
            with Image.open(output / "annotated.png") as image:
                self.assertEqual(image.getpixel((image.width // 2, image.height - 1)),
                                 (detection.frame.sequence % 250,) * 3)
            session.set_query(None)
            output = screenshot(session, Path(directory))
            metadata = json.loads((output / "result.json").read_text(encoding="utf-8"))
            self.assertIsNone(metadata["detection_frame_sequence"])
            self.assertFalse(metadata["detections"])

    def test_real_offline_detector_runs_in_background(self):
        config = replace(DetectionConfig.from_env(), offline=True, short_edge=640, long_edge=1024)
        fixture = hf_hub_download(repo_id=IMAGE_REPO, filename="coco_sample.png",
                                  repo_type="dataset", revision=IMAGE_REVISION,
                                  cache_dir=config.cache_dir, local_files_only=True, token=False)
        with Image.open(fixture) as image:
            source = TestSource(rgb_to_bgr(image), interval=.03)
        session = self.start(source, GroundingDinoDetector(config), query="a cat and a remote control",
                             min_interval=.05, stale_seconds=60)
        result = wait_for(lambda: session.view().detection, timeout=60)
        self.assertEqual(result.category_counts, {"cat": 2, "remote control": 1})
        self.assertGreater(session.view().frame.sequence, result.frame.sequence)
        self.assertTrue(result.frame.bgr.flags.writeable is False)
        self.assertTrue(session.inference_samples(0., monotonic()))
        self.assertEqual(session.stop(timeout=15), ())
        self.assertTrue(source.released.is_set())
