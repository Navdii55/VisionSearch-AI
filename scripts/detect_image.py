import argparse
import logging
from pathlib import Path

import cv2

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.services.detection_service import DetectionService
from backend.utils.result_exporter import export_result
from backend.utils.visualization import preview_image, render_detection

LOGGER = logging.getLogger("visionsearch")


def add_inference_arguments(parser):
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--box-threshold", type=float)
    parser.add_argument("--text-threshold", type=float)
    parser.add_argument("--precision", choices=("fp32", "amp-fp16"),
                        help="FP32 by default. CUDA-only FP16 autocast is opt-in.")
    parser.add_argument("--offline", action="store_true", default=None)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Find objects in a local image using natural language.")
    add_inference_arguments(parser)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--query")
    prompt.add_argument("--interactive", action="store_true")
    parser.add_argument("--short-edge", type=int)
    parser.add_argument("--long-edge", type=int)
    parser.add_argument("--max-detections", type=int)
    parser.add_argument("--nms-iou", type=float)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args(argv)
    options = vars(args).copy()
    for name in ("image", "query", "interactive", "preview"):
        options.pop(name)
    try:
        config = DetectionConfig.from_env(**{key: value for key, value in options.items() if value is not None})
        service = DetectionService(GroundingDinoDetector(config))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    logging.basicConfig(level=config.log_level, format="%(levelname)s %(message)s")

    while True:
        query = args.query
        if args.interactive:
            try:
                query = input("Search (blank to quit): ")
            except (EOFError, KeyboardInterrupt):
                return 0
            if not query.strip():
                return 0
        try:
            run = service.detect(args.image, query)
            canvas = render_detection(run)
            output = export_result(config.output_dir, run.result, canvas)
            count = run.result["total_detections"]
            label = "detection" if count == 1 else "detections"
            print(f"{count} {label} on {run.result['device']}. Saved to {output}", flush=True)
            if args.preview:
                try:
                    preview_image(canvas)
                except cv2.error as error:
                    LOGGER.warning("Preview window unavailable. Saved files are in %s. %s", output, error)
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            LOGGER.error("%s", error)
            if not args.interactive:
                return 1
        if not args.interactive:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
