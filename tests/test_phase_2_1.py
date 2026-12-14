from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
from huggingface_hub import hf_hub_download
import numpy as np
import torch

from backend.core.config import DetectionConfig
from backend.models.clip.verifier import CLIP_ID, CLIP_REVISION, ClipVerifier, classify_crop
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.models.grounding_dino.phrase_scoring import PromptSpan, score_phrases
from backend.models.grounding_dino.postprocessing import Detection, finalize_detections
from backend.services.motion_tracking import HISTORY_LIMIT, MotionFrame, TrackManager, move_box, move_boxes
from backend.services.query_processor import prepare_query
from backend.services.webcam_session import Frame, WebcamSession
from backend.utils.image_utils import load_image
from scripts.detect_webcam import screenshot
from tests.test_grounding_dino_smoke import IMAGE_REPO, IMAGE_REVISION
from tests.test_webcam_session import ControlledDetector, TestSource, wait_for


class AccuracyTest(unittest.TestCase):
    def test_synonyms_are_opt_in_and_preserve_requested_category(self):
        query = prepare_query("Find a mobile phone and a black backpack.", synonyms=True)
        self.assertEqual(query.original, "Find a mobile phone and a black backpack.")
        self.assertEqual(query.matched_phrase("cell phone"), "a mobile phone")
        self.assertEqual(query.matched_phrase("black backpack"), "a black backpack")
        self.assertIsNone(query.matched_phrase("backpack"))
        self.assertIsNone(prepare_query("a mobile phone").matched_phrase("cell phone"))
        self.assertEqual(prepare_query("a bottle", synonyms=True).matched_phrase("water bottle"), "a bottle")
        self.assertIsNone(prepare_query("a water bottle", synonyms=True).matched_phrase("bottle"))

    def test_phrase_scores_preserve_original_box_query_and_label(self):
        query = prepare_query("a mobile phone and a bottle")
        logits = torch.logit(torch.tensor([[.1, .63, .71, .15], [.1, .15, .18, .83], [.1, .1, .2, .2]]))
        raw = {"boxes": torch.tensor([[0., 0., 40., 40.], [50., 0., 90., 40.]]),
               "scores": torch.tensor([.71, .83]), "text_labels": ["a phone bottle", "bottle"]}
        spans = [PromptSpan("a mobile phone", ((1,), (2,))), PromptSpan("a bottle", ((3,),))]
        detections = score_phrases(raw, logits, spans, query, DetectionConfig(), (100, 100))
        first, second = detections
        self.assertEqual(first.box_xyxy, (50, 0, 90, 40))
        self.assertEqual(first.model_evidence.query_index, 1)
        self.assertEqual(second.label, "a mobile phone")
        self.assertEqual(second.model_evidence.label, "a phone bottle")
        self.assertAlmostEqual(second.model_evidence.matching_score, .71, places=4)

    def test_nms_merges_aliases_and_retains_other_category(self):
        query = prepare_query("a mobile phone and a water bottle", synonyms=True)
        result = finalize_detections([[1, 1, 50, 50]] * 3, [.8, .7, .65],
                                     ["a mobile phone", "cell phone", "water bottle"],
                                     (100, 100), query, DetectionConfig(nms_iou=.5))
        self.assertEqual([item.label for item in result], ["a mobile phone", "water bottle"])

    def test_clip_rejects_competitor_and_retains_ambiguity(self):
        self.assertEqual(classify_crop("phone", {"phone": .26, "bottle": .25}).status, "uncertain")
        self.assertEqual(classify_crop("phone", {"phone": .14, "bottle": .19}).status, "uncertain")
        self.assertEqual(classify_crop("phone", {"phone": .24, "bottle": .31}).status, "rejected")
        self.assertEqual(classify_crop("phone", {"phone": .31, "bottle": .24}).status, "verified")

    def test_real_offline_clip_keeps_model_evidence(self):
        config = DetectionConfig.from_env(device="auto", offline=True, phrase_scoring=True,
                                          precision="fp32", short_edge=640, long_edge=1024)
        directory = config.cache_dir / ("models--" + CLIP_ID.replace("/", "--")) / "snapshots" / CLIP_REVISION
        if not (directory / "pytorch_model.bin").is_file():
            self.skipTest("Optional CLIP checkpoint is not cached.")
        fixture = hf_hub_download(repo_id=IMAGE_REPO, filename="coco_sample.png", repo_type="dataset",
                                  revision=IMAGE_REVISION, cache_dir=config.cache_dir,
                                  token=False, local_files_only=True)
        image = load_image(Path(fixture), 1_000_000)
        query = prepare_query("a cat and a remote control")
        detector = GroundingDinoDetector(config)
        result = detector.detect(image, query)
        self.assertTrue(result.detections)
        verified = ClipVerifier(config.cache_dir, str(detector.device)).verify(image, query, result)
        self.assertGreater(verified.verification_ms, 0)
        for before, after in zip(result.detections, verified.detections, strict=True):
            self.assertEqual(before, replace(after, verification=None))
            self.assertIsNotNone(after.model_evidence)
            self.assertIn(after.verification.status, ("verified", "uncertain", "rejected"))


class TrackingTest(unittest.TestCase):
    def setUp(self):
        texture = np.full((100, 140), 45, dtype=np.uint8)
        for row, y in enumerate(range(27, 74, 9)):
            for column, x in enumerate(range(22, 93, 9)):
                point = (x + row * column % 3, y + (row + 2 * column) % 5)
                cv2.circle(texture, point, 2 + (row + column) % 2, 100 + 7 * row + 6 * column, -1)
        self.first = MotionFrame(1, 0., texture, (140, 100))
        affine = np.float32([[1., 0., 8.], [0., 1., 3.]])
        self.second = MotionFrame(2, .04, cv2.warpAffine(texture, affine, (140, 100)), (140, 100))
        self.item = Detection(1, "a cat", .6, (15., 20., 95., 75.), (140, 100), "a cat")

    def result(self, frame, item):
        return SimpleNamespace(frame=frame, inference=SimpleNamespace(detections=(item,)))

    def test_catch_up_from_exact_anchor_and_temporal_confirmation(self):
        tracker = TrackManager(2, .75, 1.5)
        first = tracker.update((self.first, self.second), self.result(self.first, self.item), .04).tracks[0]
        self.assertEqual(first.frame_sequence, 2)
        self.assertEqual(first.source_sequence, 1)
        self.assertEqual(first.state, "tentative")
        self.assertAlmostEqual(first.box_xyxy[0], 23., delta=1.)
        fresh = replace(self.item, box_xyxy=(23., 23., 103., 78.))
        second = tracker.update((self.first, self.second), self.result(self.second, fresh), .05).tracks[0]
        self.assertEqual(second.track_id, first.track_id)
        self.assertEqual(second.state, "confirmed")
        expired = tracker.update((self.first, self.second), None, 1.6)
        self.assertFalse(expired.tracks)
        self.assertEqual(expired.expired, 1)

    def test_flow_loss_and_fresh_recovery(self):
        blank = MotionFrame(3, .08, np.zeros((100, 140), np.uint8), (140, 100))
        self.assertIsNone(move_box(self.item.box_xyxy, self.second, blank))
        tracker = TrackManager(1, .75, 1.5)
        tracker.update((self.first,), self.result(self.first, self.item), 0.)
        lost = tracker.update((self.first, blank), None, .08)
        self.assertFalse(lost.tracks)
        self.assertEqual(lost.lost, 1)
        self.assertEqual(len(tracker.update((self.first, blank), self.result(blank, self.item), .09).tracks), 1)

    def test_batched_flow_keeps_boxes_in_order(self):
        small = (40., 28., 90., 72.)
        boxes = move_boxes([self.item.box_xyxy, None, small], self.first, self.second)
        self.assertIsNone(boxes[1])
        self.assertAlmostEqual(boxes[0][0], 23., delta=1.)
        self.assertAlmostEqual(boxes[2][0], 48., delta=1.)

    def test_unrelated_label_cannot_take_over_a_confirmed_track(self):
        tracker = TrackManager(1, .75, 1.5)
        tracker.update((self.first,), self.result(self.first, self.item), 0.)
        other_label = replace(self.item, label="a bottle", box_xyxy=(23., 23., 103., 78.))
        switched = tracker.update((self.first, self.second), self.result(self.second, other_label), .04)
        self.assertFalse(switched.tracks)
        self.assertEqual(switched.lost, 1)

    def test_bounded_history_reset_and_screenshot_waiting_for_detection(self):
        source = TestSource(interval=.001)
        session = WebcamSession(source, ControlledDetector(), tracking=True)
        self.addCleanup(session.stop)
        session.start()
        wait_for(lambda: session.summary()["frames_captured"] > HISTORY_LIMIT + 5)
        self.assertEqual(len(session._history), HISTORY_LIMIT)
        session.set_query("a new query")
        self.assertFalse(session.view().tracking.tracks)
        session.set_query(None)
        with TemporaryDirectory() as folder:
            directory = screenshot(session, Path(folder))
            self.assertTrue((directory / "result.json").is_file())
