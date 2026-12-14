import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from backend.services.detection_service import DetectionRun
from backend.utils.result_exporter import export_result
from backend.utils.visualization import render_detection


class ExportTest(unittest.TestCase):
    def test_no_matches_and_unicode_query_export_to_unique_folders(self):
        image = Image.new("RGB", (240, 120), "red")
        result = {"original_query": "Find a café mug.", "total_detections": 0, "category_counts": {},
                  "detections": [], "device": "cpu", "timings": {"inference_ms": 12.5}}
        canvas = render_detection(DetectionRun(image, result))
        self.assertEqual(image.getpixel((10, 10)), (255, 0, 0))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = export_result(root, result, canvas)
            second = export_result(root, result, canvas)
            self.assertNotEqual(first, second)
            self.assertEqual(json.loads((first / "result.json").read_text(encoding="utf-8")), result)
            with Image.open(first / "annotated.png") as annotated:
                annotated.verify()
