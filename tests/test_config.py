import os
from pathlib import Path
import unittest
from unittest.mock import patch

from backend.core.config import DetectionConfig, PROJECT_ROOT
from backend.core.device import resolve_device


class ConfigTest(unittest.TestCase):
    def test_defaults_and_cli_precedence(self):
        with patch.dict(os.environ, {"VISIONSEARCH_DEVICE": "cpu", "VISIONSEARCH_CACHE_DIR": "checkpoints/custom",
                                     "VISIONSEARCH_BOX_THRESHOLD": ".51"}, clear=True):
            config = DetectionConfig.from_env(device="cuda")
        self.assertEqual(config.device, "cuda")
        self.assertEqual(config.box_threshold, .51)
        self.assertEqual(config.text_threshold, .30)
        self.assertEqual(config.cache_dir, PROJECT_ROOT / Path("checkpoints/custom"))

    def test_hub_offline_setting_is_honored(self):
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "yes"}, clear=True):
            self.assertTrue(DetectionConfig.from_env(offline=False).offline)

    def test_auto_fallback_and_explicit_cuda_failure(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(str(resolve_device("auto")), "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                resolve_device("cuda")

    def test_validation(self):
        for options in (
            {"device": "mps"}, {"model_id": "bad"}, {"model_revision": "main"},
            {"box_threshold": float("nan")}, {"text_threshold": 1.1}, {"nms_iou": -.1},
            {"short_edge": 900, "long_edge": 800}, {"max_detections": 0}, {"max_image_pixels": 0},
            {"log_level": "VERBOSE"}, {"precision": "fp16"}, {"offline": "true"},
            {"device": "cpu", "precision": "amp-fp16"},
            {"model_id": None}, {"box_threshold": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                DetectionConfig(**options)
        with patch.dict(os.environ, {"VISIONSEARCH_OFFLINE": "maybe"}, clear=True):
            with self.assertRaisesRegex(ValueError, "VISIONSEARCH_OFFLINE"):
                DetectionConfig.from_env()
        with self.assertRaisesRegex(ValueError, "Unknown configuration settings"):
            DetectionConfig.from_env(unsupported=True)
