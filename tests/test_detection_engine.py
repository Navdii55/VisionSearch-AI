from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
import torch

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.detector import DetectionError, GroundingDinoDetector
from backend.models.grounding_dino.postprocessing import finalize_detections
from backend.services.detection_service import DetectionService
from backend.services.query_processor import prepare_query
from tests.test_grounding_dino_smoke import IMAGE_REPO, IMAGE_REVISION


class PostprocessingTest(unittest.TestCase):
    def test_clipping_filtering_count_limit_and_phrase_aware_nms(self):
        query = prepare_query("a cat and a remote control")
        size = (20, 20)
        boxes = [(-5, -1, 80, 70), (1, 1, 19, 19), (0, 0, 20, 20),
                 (0, 0, 20, 20), (4, 5, 3, 1), (float("nan"), 0, 20, 20)]
        scores = [.9, .6, .85, .39, .8, .8]
        labels = ["a cat", "cat", "remote control", "cat", "cat", "cat"]
        without_nms = finalize_detections(boxes, scores, labels, size, query, DetectionConfig())
        self.assertEqual(len(without_nms), 3)
        detections = finalize_detections(
            boxes, scores, labels, size, query, DetectionConfig(nms_iou=.5),
        )
        capped = finalize_detections(boxes, scores, labels, size, query, DetectionConfig(max_detections=1))
        self.assertEqual(capped, detections[:1])
        self.assertEqual([item.label for item in detections], ["a cat", "remote control"])
        self.assertEqual(detections[0].box_xyxy, (0., 0., 20., 20.))
        self.assertEqual(detections[0].image_size_wh, (20, 20))
        self.assertEqual(detections[1].search_phrase, "a remote control")
        self.assertEqual(tuple(item.detection_id for item in detections), (1, 2))

    def test_no_matches(self):
        self.assertEqual(finalize_detections(
            [], [], [], (100, 100), prepare_query("a cat"), DetectionConfig()
        ), ())

    def test_missing_offline_checkpoint_error(self):
        with TemporaryDirectory() as directory:
            detector = GroundingDinoDetector(
                DetectionConfig(device="cpu", cache_dir=Path(directory), offline=True)
            )
            with self.assertRaisesRegex(DetectionError, "No complete cached snapshot"):
                detector.load()


class RealDetectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = Path(hf_hub_download(
            repo_id=IMAGE_REPO, repo_type="dataset", filename="coco_sample.png",
            revision=IMAGE_REVISION, cache_dir=DetectionConfig.from_env().cache_dir,
            local_files_only=True, token=False,
        ))

    def exercise(self, device):
        detector = GroundingDinoDetector(DetectionConfig.from_env(
            device=device, offline=True, short_edge=800, long_edge=1333,
        ))
        service = DetectionService(detector)
        matched = service.detect(self.image, "Detect a cat and a remote control.").result
        self.assertEqual(matched["device"], device if device == "cpu" else "cuda:0")
        self.assertTrue(matched["offline"])
        self.assertEqual(matched["category_counts"], {"cat": 2, "remote control": 1})
        self.assertEqual(matched["total_detections"], 3)
        self.assertEqual(matched["preprocessing"]["tensor_shape_nchw"], (1, 3, 800, 1066))
        self.assertGreater(matched["timings"]["inference_ms"], 0)
        for item in matched["detections"]:
            self.assertIsNotNone(item["search_phrase"])
            width, height = item["image_size_wh"]
            left, top, right, bottom = item["box_xyxy"]
            self.assertTrue(0 <= left < right <= width and 0 <= top < bottom <= height)
        loaded = detector._loaded
        with TemporaryDirectory() as directory:
            blank = Path(directory) / "blank scene.png"
            Image.new("RGB", (640, 480), "white").save(blank)
            missed = service.detect(blank, "Find a giraffe.").result
        self.assertIs(detector._loaded, loaded)
        self.assertEqual(missed["total_detections"], 0)
        self.assertEqual(missed["category_counts"], {})
        if device == "cuda":
            self.assertGreater(matched["cuda_memory"]["allocated_peak_bytes"], 0)
            with TemporaryDirectory() as directory, Image.open(self.image) as source:
                path = Path(directory) / "mirrored COCO.webp"
                ImageOps.mirror(source).save(path, lossless=True)
                mirrored = service.detect(path, "Show me a cat.").result
                self.assertGreaterEqual(mirrored["category_counts"].get("cat", 0), 1)
                self.assertIs(detector._loaded, loaded)

    def test_cpu_offline(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_offline(self):
        self.exercise("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_autocast(self):
        config = DetectionConfig.from_env(
            device="cuda", offline=True, short_edge=640, long_edge=1024, precision="amp-fp16",
        )
        service = DetectionService(GroundingDinoDetector(config))
        result = service.detect(self.image, "Find a cat and a remote control.").result
        self.assertEqual(result["category_counts"], {"cat": 2, "remote control": 1})
        self.assertEqual(result["precision"], "amp-fp16")
