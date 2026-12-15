from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.postprocessing import Detection
from backend.models.sam2.config import MODEL_ID, MODEL_REVISION, Sam2Settings
from backend.models.sam2.predictor import MaskBatch, Sam2Error, Sam2Predictor, make_mask, prompts_for
from backend.services.mask_tracking import MaskFlow, MaskTracking, MaskUpdate
from backend.services.motion_tracking import MotionFrame
from backend.services.object_identity import ObjectIdentities
from backend.services.segmentation import Instance, mask_artifacts
from backend.services.webcam_session import Frame, LiveDetection, LiveView, WebcamSession
from scripts.detect_webcam import screenshot
from tests.test_webcam_session import ControlledDetector, TestSource, wait_for


def example_mask(x=10):
    data = np.zeros((40, 60), dtype=bool)
    data[10:25, x:x + 15] = True
    return make_mask(data, (60, 40), .9)


class SamTests(unittest.TestCase):
    def test_config_and_prompt_clipping(self):
        with self.assertRaises(ValueError):
            Sam2Settings(Path("."), "cpu", "amp-fp16")
        with self.assertRaises(ValueError):
            Sam2Settings(Path("."), history=100)
        self.assertEqual(prompts_for([(-4, 3, 77, 80), (9, 7, 9, 22), (float("nan"), 1, 9, 9)], (60, 40)),
                         [(0, (0., 3, 60., 40.))])

    def test_empty_invalid_and_binary_mask(self):
        self.assertIsNone(make_mask(np.zeros((40, 60)), (60, 40)))
        with self.assertRaises(Sam2Error):
            make_mask(np.zeros((60, 40)), (60, 40))
        mask = example_mask()
        self.assertEqual((mask.area, mask.box), (225, (10, 10, 25, 25)))
        item = Instance("cat_001", {"label": "cat", "matching_score": .8}, mask)
        blob = mask_artifacts(np.zeros((40, 60, 3), np.uint8), [item], .4)["mask_cat_001.png"]
        self.assertEqual(set(np.unique(blob)), {0, 255})
        self.assertEqual(item.metadata(17, 3)["source_frame_sequence"], 17)

    def test_missing_checkpoint_and_gpu_error(self):
        predictor = Sam2Predictor(Sam2Settings(Path("."), "cpu"))
        with patch("backend.models.sam2.predictor.snapshot_download", side_effect=OSError("missing")):
            with self.assertRaisesRegex(Sam2Error, "Cannot load pinned SAM"):
                predictor.load()
        predictor.model = object()
        with self.assertRaisesRegex(Sam2Error, "exhausted CUDA"):
            predictor._run(lambda: (_ for _ in ()).throw(torch.OutOfMemoryError("test OOM")))
        self.assertIsNone(predictor.model)

    def test_identity_loss_reacquisition_and_reset(self):
        service = ObjectIdentities(2, expire=2.)
        det = {"label": "cat", "matching_score": .5}
        first = service.associate([det, det], [example_mask(), example_mask(35)], 0.)
        self.assertEqual([item.state for item in first], ["tentative", "tentative"])
        self.assertNotEqual(first[0].object_id, first[1].object_id)
        keys = [item.object_id for item in first]
        self.assertEqual(len(service.update_masks(keys, [example_mask(11), None], .2)), 1)
        self.assertEqual(service.records[keys[1]].state, "lost")
        found = service.associate([det], [example_mask(35)], .5)
        self.assertEqual((found[0].object_id, found[0].state), (keys[1], "reacquiring"))
        service.reset()
        self.assertFalse(service.records)
        self.assertNotIn(service.associate([det], [example_mask()], .6)[0].object_id, keys)

    def test_tracking_failure_falls_back_without_retry(self):
        settings = Sam2Settings(Path("."), "cpu")
        predictor = Sam2Predictor(settings, video=True)
        tracker = MaskTracking(predictor)
        det = Detection(1, "cat", .9, (10, 10, 25, 25), (60, 40), "cat")
        result = SimpleNamespace(detections=(det,))
        with patch.object(predictor, "stream", side_effect=Sam2Error("out of memory")) as stream:
            for _ in range(2):
                inference, detected, masks = tracker.step(Image.new("RGB", (60, 40)), 1, True, lambda: result)
                self.assertIs(inference, result)
                self.assertTrue(detected)
                self.assertIsNone(masks)
            self.assertEqual(stream.call_count, 1)

    def test_periodic_redetection_and_loss_use_one_sam_pass_per_frame(self):
        image = Image.new("RGB", (60, 40))
        predictor = Sam2Predictor(Sam2Settings(Path("."), "cpu"), video=True)
        predictor.session, predictor.size = object(), image.size
        tracker = MaskTracking(predictor)
        tracker.generation = 0
        det = Detection(1, "cat", .9, (10, 10, 25, 25), (60, 40), "cat")
        good = MaskBatch((example_mask(),), 1., None, None)
        empty = replace(good, masks=(None,))
        with patch.object(predictor, "stream", side_effect=[good, good, empty, good]) as stream:
            def step(sequence):
                return tracker.step(image, 0, True, lambda: SimpleNamespace(detections=(det,)), sequence=sequence)

            _, detected, first = step(1)
            self.assertTrue(detected)
            tracker.due = 0.
            _, detected, reseeded = step(2)
            self.assertTrue(detected)
            self.assertEqual(reseeded.instances[0].object_id, first.instances[0].object_id)
            _, detected, lost = step(3)
            self.assertFalse(detected)
            self.assertFalse(lost.instances)
            self.assertTrue(step(4)[1])
            self.assertEqual(stream.call_count, 4)

    def test_optical_flow_moves_mask_to_preview_then_drops_unreliable_projection(self):
        rng = np.random.default_rng(5)
        bgr = np.zeros((40, 60, 3), np.uint8)
        bgr[10:25, 10:25] = rng.integers(40, 256, (15, 15, 1), dtype=np.uint8)
        first = Frame(1, 1., bgr)
        translated = Frame(2, 1.04, cv2.warpAffine(bgr, np.float32([[1, 0, 3], [0, 1, 2]]), (60, 40)))
        occluded = Frame(3, 1.08, np.zeros_like(bgr))
        item = Instance("cat_001", {"label": "cat", "matching_score": .8}, example_mask())
        result = SimpleNamespace(frame=first, segmentation=MaskUpdate((item,), 50., None, None, True, 0))
        flow = MaskFlow()
        history = tuple(MotionFrame.from_frame(frame) for frame in (first, translated, occluded))
        aligned, changed = flow.update(result, translated, history[:2])
        self.assertTrue(changed)
        self.assertEqual(aligned[0].object_id, item.object_id)
        self.assertEqual(aligned[0].mask.box, (13, 12, 28, 27))
        self.assertEqual(aligned[0].mask.data.sum(), 225)
        self.assertFalse(flow.update(result, translated, history[:2])[1])
        self.assertEqual(flow.update(result, occluded, history), ((), False))
        self.assertEqual(flow.update(None, occluded, history), ((), False))

    def test_stale_sam_evidence_cannot_be_projected(self):
        predictor = Sam2Predictor(Sam2Settings(Path("."), "cpu"), video=True)
        session = WebcamSession(TestSource(), ControlledDetector(), query="cat",
                                 mask_engine=MaskTracking(predictor), segment=True)
        now = monotonic()
        bgr = np.zeros((40, 60, 3), np.uint8)
        session._frame = Frame(2, now, bgr)
        item = Instance("cat_001", {"label": "cat", "matching_score": .8}, example_mask())
        session._result = LiveDetection(Frame(1, now - 2., bgr), session.view().search, now, None, {},
                                        segmentation=MaskUpdate((item,), 50., None, None, True, 0))
        self.assertIsNone(session.view().detection)
        self.assertEqual(session.view().mask_instances, ())

    def test_screenshot_uses_exact_mask_frame(self):
        detector = ControlledDetector()
        session = WebcamSession(TestSource(), detector)
        view = session.view()
        older = Frame(4, 0., np.full((40, 60, 3), 30, np.uint8))
        newest = Frame(9, 1., np.full((40, 60, 3), 80, np.uint8))
        inference = detector.detect(Image.new("RGB", (60, 40)), SimpleNamespace(normalized="cat"),
                                    thresholds=(.4, .3))
        item = Instance("cat_001", {"label": "cat", "matching_score": .8}, example_mask())
        result = LiveDetection(older, view.search, 1., inference, {"cat": 1},
                               segmentation=MaskUpdate((item,), 50., None, None, True, 0))
        session.mask_view, session.mask_opacity = "both", .4
        with TemporaryDirectory() as folder, patch.object(session, "view", return_value=replace(
            view, frame=newest, detection=result
        )):
            path = screenshot(session, Path(folder))
            data = json.loads((path / "result.json").read_text())
            self.assertEqual(data["capture_sequence"], 4)
            self.assertEqual(data["segmentation"]["objects"][0]["source_frame_sequence"], 4)
            self.assertEqual(cv2.imread(str(path / "mask_cat_001.png"), cv2.IMREAD_GRAYSCALE).shape, (40, 60))
        aligned = replace(item, mask=example_mask(15))
        with TemporaryDirectory() as folder, patch.object(session, "view", return_value=replace(
            view, frame=newest, detection=result, mask_instances=(aligned,)
        )):
            path = screenshot(session, Path(folder))
            data = json.loads((path / "result.json").read_text())
            self.assertEqual(data["capture_sequence"], 9)
            self.assertEqual(data["segmentation"]["sam_frame_sequence"], 4)
            self.assertTrue(data["segmentation"]["flow_projected"])
            bitmap = cv2.imread(str(path / "mask_cat_001.png"), cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(bitmap > 0, aligned.mask.data)

    def test_changed_query_discards_inflight_masks_and_stop_cleans_worker(self):
        gate = Event()
        detector = ControlledDetector(gate)
        predictor = Sam2Predictor(Sam2Settings(Path("."), "cpu", mask_interval=.01))
        engine = MaskTracking(predictor)
        camera = TestSource(interval=.01)
        session = WebcamSession(camera, detector, query="a cup", mask_engine=engine, segment=True, stale_seconds=2.)
        try:
            session.start()
            wait_for(lambda: detector.calls)
            session.set_query("a cat")
            gate.set()
            result = wait_for(lambda: session.view().detection)
            self.assertEqual(result.search.query.normalized, "a cat.")
            self.assertIsNotNone(result.segmentation)
            self.assertEqual(session.summary()["events"]["discarded_outdated"], 1)
            session.change_segmentation()
            self.assertIsNone(session.view().detection)
        finally:
            gate.set()
            self.assertEqual(session.stop(), ())
            self.assertTrue(camera.released.is_set())


class LocalModelTest(unittest.TestCase):
    def test_offline_image_and_bounded_video(self):
        cache = DetectionConfig.from_env().cache_dir
        directory = cache / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots" / MODEL_REVISION
        if not (directory / "model.safetensors").is_file():
            self.skipTest("Optional SAM 2.1 checkpoint is not cached.")
        photo = next(cache.rglob("coco_sample.png"), None)
        if photo is None:
            self.skipTest("Cached COCO fixture is absent.")
        with Image.open(photo) as source:
            image = source.convert("RGB")
        boxes = [(342., 23., 636., 374.), (12., 52., 317., 472.)]
        settings = Sam2Settings(cache, "auto", history=2)
        predictor = Sam2Predictor(settings)
        self.addCleanup(predictor.close)
        result = predictor.image(image, boxes)
        self.assertEqual(len(result.masks), 2)
        self.assertTrue(all(m is not None and m.data.shape == (480, 640) for m in result.masks))
        predictor.close()
        video = Sam2Predictor(settings, video=True)
        self.addCleanup(video.close)
        self.assertEqual(len(video.stream(image, boxes).masks), 2)
        self.assertTrue(any(mask is not None for mask in video.stream(image).masks))
        self.assertFalse(video.session_active)
        with self.assertRaises(ValueError):
            video.stream(image)
        video.reset()
        self.assertIsNone(video.session)
