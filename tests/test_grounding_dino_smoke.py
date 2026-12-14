import json
from math import isfinite
import os
from time import perf_counter
import unittest

from backend.models.grounding_dino import (
    MODEL_ID,
    MODEL_REVISION,
    cache_dir,
    load_model,
    resolve_device,
)

IMAGE_REPO = "huggingface/documentation-images"
IMAGE_REVISION = "6c9281a0d8895d8236d4f47ea85cedade950b29e"
PROMPT = ["a cat", "a remote control"]
BOX_THRESHOLD = 0.4
TEXT_THRESHOLD = 0.3


class GroundingDinoSmokeTest(unittest.TestCase):
    def test_grounded_detections_on_coco_photo(self):
        import torch
        from huggingface_hub import hf_hub_download
        from PIL import Image

        device = resolve_device(os.environ.get("VISIONSEARCH_DEVICE", "auto"))
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        image_path = hf_hub_download(
            repo_id=IMAGE_REPO,
            repo_type="dataset",
            filename="coco_sample.png",
            revision=IMAGE_REVISION,
            cache_dir=cache_dir(),
            local_files_only=offline,
            token=False,
        )
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        started = perf_counter()
        processor, model = load_model(device, local_files_only=offline)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        load_ms = (perf_counter() - started) * 1_000

        started = perf_counter()
        inputs = processor(images=image, text=[PROMPT], return_tensors="pt").to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_started = perf_counter()
        with torch.inference_mode():
            outputs = model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_ms = (perf_counter() - forward_started) * 1_000

        result, = processor.post_process_grounded_object_detection(
            outputs,
            threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[(image.height, image.width)],
        )
        detections = [
            {"label": label, "score": score, "box_xyxy": box}
            for label, score, box in zip(
                result["text_labels"], result["scores"].tolist(), result["boxes"].tolist(), strict=True
            )
        ]
        total_ms = (perf_counter() - started) * 1_000
        print(json.dumps({
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
            "image_size_wh": image.size,
            "prompt": PROMPT,
            "box_threshold": BOX_THRESHOLD,
            "text_threshold": TEXT_THRESHOLD,
            "model_load_ms": round(load_ms, 2),
            "forward_ms": round(forward_ms, 2),
            "preprocess_forward_postprocess_ms": round(total_ms, 2),
            "detections": detections,
        }, indent=2, allow_nan=False), flush=True)

        self.assertTrue(detections, "The model returned no detections above the threshold.")
        self.assertIn("a cat", {detection["label"] for detection in detections})
        for detection in detections:
            self.assertIn(detection["label"], PROMPT)
            self.assertTrue(BOX_THRESHOLD <= detection["score"] <= 1.0)
            x_min, y_min, x_max, y_max = detection["box_xyxy"]
            self.assertTrue(all(map(isfinite, (x_min, y_min, x_max, y_max))))
            self.assertLess(x_min, x_max)
            self.assertLess(y_min, y_max)
            self.assertGreater(min(x_max, image.width) - max(x_min, 0), 0)
            self.assertGreater(min(y_max, image.height) - max(y_min, 0), 0)


if __name__ == "__main__":
    unittest.main()
