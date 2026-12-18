import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from backend.models.grounding_dino.postprocessing import Detection, Verification
from backend.models.sam2.predictor import make_mask
from backend.services.intelligent_search import color_evidence, estimate_color, evaluate_search
from backend.services.mask_tracking import MaskUpdate
from backend.services.query_processor import prepare_query
from backend.services.segmentation import Instance
from backend.services.webcam_session import Frame, LiveDetection, WebcamSession
from scripts.detect_webcam import screenshot
from tests.test_webcam_session import ControlledDetector, TestSource, wait_for


SIZE = (160, 100)
PHONE = (20, 35, 40, 60)
BOTTLE = (55, 35, 70, 65)
LAPTOP = (91, 29, 121, 63)


def row(oid, label, box, score=.8):
    return {"detection_id": oid, "label": label, "matching_score": score, "box_xyxy": box}


def rectangle(box):
    mask = np.zeros(SIZE[::-1], dtype=bool)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    return mask


def search(text, rows, colors=None, masks=None, areas=None):
    return evaluate_search(prepare_query(text).plan, rows, SIZE, colors or {}, masks, areas=areas)


class IntelligentSearchTest(unittest.TestCase):
    def test_parser_preserves_simple_queries_and_separates_prompts(self):
        simple = prepare_query("Find a mobile phone and a laptop.")
        self.assertIsNone(simple.plan)
        self.assertIs(simple.detector_query(), simple)
        query = prepare_query("Find the black phone beside the white laptop")
        self.assertEqual(query.detector_query().phrases, ("a mobile phone", "a laptop"))
        self.assertEqual(query.plan.targets[0].colors, ("black",))
        self.assertEqual(query.plan.references[0].colors, ("white",))
        self.assertEqual(query.plan.relation, "beside")
        self.assertEqual(prepare_query("How many blue bottles are visible?").plan.targets[0].category, "bottle")
        self.assertEqual(prepare_query("Find the smallest visible phone").plan.rank, "smallest")

    def test_mask_colors_and_background(self):
        expected = {"black": (22, 22, 22), "white": (248, 248, 248), "grey": (122, 122, 122),
                    "red": (0, 0, 240), "blue": (230, 0, 0), "green": (0, 218, 0),
                    "yellow": (0, 230, 230), "orange": (0, 132, 245), "brown": (24, 55, 125),
                    "purple": (220, 0, 165), "pink": (198, 172, 255)}
        frame = np.full((*SIZE[::-1], 3), 235, dtype=np.uint8)
        mask = rectangle(PHONE)
        for color, bgr in expected.items():
            with self.subTest(color=color):
                frame[mask] = bgr
                self.assertEqual(estimate_color(frame, (0, 0, 160, 100), mask)["colors"], (color,))
        frame[mask] = (240, 0, 0)
        frame[rectangle((20, 35, 30, 60))] = (0, 0, 240)
        self.assertEqual(set(estimate_color(frame, PHONE, mask)["colors"]), {"blue", "red"})
        self.assertEqual(estimate_color(frame, PHONE)["status"], "uncertain")
        self.assertEqual(estimate_color(np.zeros_like(frame), PHONE, mask)["status"], "uncertain")

    def test_count_exclusions_duplicates_and_unknown(self):
        rows = [row(1, "water bottle", BOTTLE), row(2, "bottle", (56, 35, 71, 65), .7),
                row(3, "bottle", LAPTOP), row(4, "bottle", PHONE)]
        frame = np.full((*SIZE[::-1], 3), 15, np.uint8)
        frame[rectangle(BOTTLE)] = (220, 0, 0)
        frame[rectangle(LAPTOP)] = (0, 0, 220)
        colors = color_evidence(frame, rows, {3: rectangle(LAPTOP), 1: rectangle(BOTTLE)})
        colors.pop(4)
        plain = search("How many bottles are visible?", rows)
        self.assertEqual(plain["matching_count"], 3)
        blue = search("How many blue bottles are visible?", rows, colors)
        self.assertEqual((blue["matching_count"], blue["status"]), (1, "uncertain"))
        negative = search("Find all bottles except the red one", rows, colors)
        self.assertEqual([item["object_id"] for item in negative["objects"] if item["role"] == "match"], [1])

    def test_spatial_filters_and_reference_ambiguity(self):
        phone, bottle = row(1, "mobile phone", PHONE), row(2, "bottle", BOTTLE)
        for relation in ("left of", "on the left of", "near", "beside"):
            self.assertEqual(search(f"Find the phone {relation} the bottle", [phone, bottle])["matching_count"], 1)
        self.assertEqual(search("Find the bottle right of the phone", [phone, bottle])["matching_count"], 1)
        lower = {**bottle, "box_xyxy": (55, 65, 70, 95)}
        self.assertEqual(search("Find the phone above the bottle", [phone, lower])["matching_count"], 1)
        self.assertEqual(search("Find the bottle below the phone", [phone, lower])["matching_count"], 1)
        missing = search("Find the phone beside the laptop", [phone, bottle])
        self.assertEqual((missing["matching_count"], missing["status"]), (0, "uncertain"))
        extra = row(3, "bottle", LAPTOP)
        self.assertEqual(search("Find the phone beside the bottle", [phone, bottle, extra])["status"], "uncertain")
        laptops = [row(4, "laptop", PHONE), row(5, "laptop", LAPTOP)]
        self.assertEqual(search("Find the bottle between two laptops", [bottle, *laptops])["matching_count"], 1)
        self.assertEqual(search("Find the bottle between two laptops", [bottle, laptops[0]])["status"], "uncertain")

    def test_masks_refine_overlap_and_area(self):
        phone = row(1, "phone", (25, 30, 40, 50))
        case = row(2, "case", (20, 25, 65, 70))
        self.assertEqual(search("Find the phone inside the case", [phone, case])["matching_count"], 1)
        masks = {1: rectangle(phone["box_xyxy"]), 2: rectangle((41, 40, 65, 70))}
        self.assertEqual(search("Find the phone overlapping the case", [phone, case], masks=masks,
                                areas={1: 300, 2: 720})["matching_count"], 0)
        small_box, large_box = row(1, "bottle", BOTTLE), row(2, "bottle", LAPTOP)
        largest = search("Find the largest bottle", [small_box, large_box], areas={1: 400, 2: 100})
        self.assertEqual([item["object_id"] for item in largest["objects"] if item["role"] == "match"], [1])
        smallest = search("Find the smallest bottle", [small_box, large_box])
        self.assertEqual([item["object_id"] for item in smallest["objects"] if item["role"] == "match"], [1])
        self.assertEqual(search("Find the phone smaller than the case", [phone, case])["matching_count"], 1)
        self.assertEqual(search("Find the largest bottle", [small_box, large_box],
                                areas={1: 100, 2: 103})["status"], "uncertain")

    def test_combined_and_unsupported_are_explained(self):
        rows = [row(1, "phone", PHONE), row(2, "laptop", BOTTLE)]
        frame = np.full((*SIZE[::-1], 3), 220, np.uint8)
        frame[rectangle(PHONE)] = 30
        result = search("Find the black phone beside the white laptop", rows, color_evidence(frame, rows, {}))
        self.assertEqual([item["role"] for item in result["objects"]], ["match", "reference"])
        self.assertEqual(result["objects"][0]["relationship"]["reference_ids"], [2])
        unsupported = search("Find the black phone behind the laptop", rows)
        self.assertEqual((unsupported["matching_count"], unsupported["status"]), (0, "unsupported"))
        self.assertIn("behind", unsupported["issues"])
        self.assertIn("missing spatial reference", prepare_query("Find the phone above").plan.unsupported)
        verified = [{**rows[0], "verification": {"status": Verification("uncertain").status}}, rows[1]]
        self.assertEqual(search("Find the phone beside the laptop", verified)["status"], "uncertain")

    def test_query_switch_discards_inflight_evidence(self):
        detector = ControlledDetector(Event())
        session = WebcamSession(TestSource(), detector, query="Find the blue bottle", stale_seconds=2, min_interval=.02)
        session.start()
        try:
            wait_for(lambda: detector.calls)
            session.set_query("Find the red phone")
            detector.gate.set()
            result = wait_for(lambda: session.view().detection)
            self.assertEqual(result.search.query.plan.targets[0].colors, ("red",))
            self.assertEqual(result.search.generation, 1)
            self.assertEqual(detector.calls[0][1], "a bottle.")
            self.assertEqual(detector.calls[-1][1], "a mobile phone.")
            self.assertEqual(session.summary()["events"]["discarded_outdated"], 1)
        finally:
            detector.gate.set()
            self.assertEqual(session.stop(), ())

    def test_aligned_export_uses_projected_geometry_and_original_color_evidence(self):
        session = WebcamSession(TestSource(), ControlledDetector(), query="Find a black phone beside a white laptop")
        view = session.view()
        source_bgr = np.full((*SIZE[::-1], 3), 230, np.uint8)
        source_bgr[rectangle(PHONE)] = 30
        rows = [row("phone_001", "phone", PHONE), row("laptop_002", "laptop", BOTTLE)]
        masks = {item["detection_id"]: rectangle(item["box_xyxy"]) for item in rows}
        evidence = color_evidence(source_bgr, rows, masks, 4)
        instances = tuple(Instance(item["detection_id"], item, make_mask(masks[item["detection_id"]], SIZE))
                          for item in rows)
        moved = (23, 35, 43, 60)
        aligned = (replace(instances[0], mask=make_mask(rectangle(moved), SIZE)), instances[1])
        detector = session.detector
        inference = replace(detector.detect(Image.new("RGB", SIZE), view.search.query, thresholds=(.4, .3)),
                            detections=(Detection(1, "phone", .8, PHONE, SIZE, "phone"),
                                        Detection(2, "laptop", .8, BOTTLE, SIZE, "laptop")))
        result = LiveDetection(Frame(4, 1., source_bgr), view.search, 1.1, inference, {},
                               segmentation=MaskUpdate(instances, 20., None, None, False, 0, 4), colors=evidence)
        session.mask_view, session.mask_opacity = "both", .4
        with TemporaryDirectory() as folder, patch.object(session, "view", return_value=replace(
            view, frame=Frame(8, 1.2, source_bgr), detection=result, mask_instances=aligned
        )):
            path = screenshot(session, Path(folder))
            metadata = json.loads((path / "result.json").read_text())
            found = metadata["intelligent_search"]["objects"][0]
            self.assertEqual(found["box_xyxy"], list(moved))
            self.assertEqual(found["estimated_color"]["source_frame_sequence"], 4)
            self.assertEqual(metadata["intelligent_search"]["geometry_frame_sequence"], 8)
            self.assertEqual(metadata["total_detections"], 1)
            saved = cv2.imread(str(path / "mask_phone_001.png"), cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(saved > 0, rectangle(moved))
