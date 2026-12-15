import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.models.sam2.config import Sam2Settings
from backend.models.sam2.predictor import Sam2Predictor
from backend.models.grounding_dino.postprocessing import intersection_over_union
from backend.services.query_processor import prepare_query
from backend.utils.image_utils import bgr_to_rgb, load_image, rgb_to_bgr
from scripts.benchmark_detector import latency_summary
from scripts.benchmark_preview import peak_working_set

FIXTURE_BOXES = ((342., 23., 636., 374.), (12., 52., 317., 472.))


def measure(args, image, config):
    detector = None
    settings = Sam2Settings(config.cache_dir, args.device, args.precision, max_objects=args.objects,
                            history=args.history, offload=args.offload)
    predictor = Sam2Predictor(settings, video=args.video)
    boxes = FIXTURE_BOXES[:args.objects]
    dino_ms = None
    dino_memory = None
    detections = []
    dino_warm = []
    if args.dino:
        detector = GroundingDinoDetector(config)
        result = detector.detect(image, prepare_query("a cat and a remote control"))
        boxes = tuple(item.box_xyxy for item in result.detections[:args.objects])
        dino_ms = result.timings.total_ms
        dino_memory = result.cuda_memory
        for _ in range(args.frames):
            warmed = detector.detect(image, prepare_query("a cat and a remote control"))
            dino_warm.append(warmed.timings.total_ms)
            detections = [{"label": item.label, "box": item.box_xyxy, "score": item.matching_score}
                          for item in warmed.detections[:args.objects]]
        if len(boxes) != args.objects:
            raise RuntimeError("Fixture did not produce the requested number of seed boxes.")
    bgr = rgb_to_bgr(image)
    samples = []
    bitmaps = []
    try:
        for index in range(args.frames):
            position = index % args.history if args.video else 0
            matrix = np.float32([[1, 0, -2 * position], [0, 1, position]])
            frame = bgr_to_rgb(cv2.warpAffine(bgr, matrix, image.size)) if args.video else image
            started = perf_counter()
            batch = predictor.stream(frame, boxes if not position else None) if args.video else predictor.image(frame, boxes)
            sizes = [mask.area if mask is not None else 0 for mask in batch.masks]
            bitmaps.append([mask.data if mask is not None else np.zeros(bgr.shape[:2], bool)
                            for mask in batch.masks])
            samples.append({"frame": index, "offset": position, "latency_ms": batch.latency_ms,
                            "elapsed_ms": (perf_counter() - started) * 1000, "areas": sizes,
                            "allocated": batch.allocated, "reserved": batch.reserved,
                            "process_peak_bytes": peak_working_set()})
        times = [row["latency_ms"] for row in samples[1:] or samples]
        mask_iou = None
        if args.compare_fp32:
            with np.load(args.output.with_suffix(".npz")) as reference:
                baseline = reference["masks"]
                current = np.asarray(bitmaps)
                if baseline.shape != current.shape:
                    raise ValueError("Repeat the FP32 run with the same frame and object counts.")
                axes = (-2, -1)
                union = (baseline | current).sum(axis=axes)
                mask_iou = np.divide((baseline & current).sum(axis=axes), union,
                                     out=np.zeros_like(union, dtype=float), where=union > 0).tolist()
        else:
            np.savez_compressed(args.output.with_suffix(".npz"), masks=bitmaps)
        reference_rows = json.loads(args.output.read_text(encoding="utf-8"))["detections"] if args.compare_fp32 else []
        box_iou = [intersection_over_union(old["box"], new["box"]) if old["label"] == new["label"] else 0.
                   for old, new in zip(reference_rows, detections, strict=bool(reference_rows))]
        return {"settings": {**vars(args), "image": str(args.image), "output": str(args.output),
                             "sam": {**asdict(settings), "cache_dir": str(settings.cache_dir)}},
                "model_load_ms": predictor.load_ms, "dino_ms": dino_ms, "detections": detections,
                "warm_dino_ms": latency_summary(dino_warm) if dino_warm else None,
                "mask_iou_vs_fp32": mask_iou, "box_iou_vs_fp32": box_iou,
                "first_dino_plus_sam_ms": None if dino_ms is None else dino_ms + samples[0]["latency_ms"],
                "warm_latency_ms": latency_summary(times),
                "warm_mask_fps": 1000 * len(times) / sum(times),
                "peak_allocated": max([s["allocated"] for s in samples if s["allocated"] is not None] +
                                      ([dino_memory.allocated_peak_bytes] if dino_memory else []), default=None),
                "peak_reserved": max([s["reserved"] for s in samples if s["reserved"] is not None] +
                                     ([dino_memory.reserved_peak_bytes] if dino_memory else []), default=None),
                "samples": samples}
    finally:
        predictor.close()


def main():
    parser = argparse.ArgumentParser(description="Benchmark official SAM 2.1 Tiny on the cached COCO cats photo.")
    parser.add_argument("--image", type=Path, required=True, help="The pinned 640x480 COCO cats fixture.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("fp32", "amp-fp16"), default="fp32")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--dino", action="store_true", help="Measure DINO CUDA and SAM in a single process.")
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--objects", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--dino-precision", choices=("fp32", "amp-fp16"), default="fp32")
    parser.add_argument("--compare-fp32", action="store_true",
                        help="Compare against the existing FP32 output and save a separate AMP report.")
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--history", type=int, default=6)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least 2.")
    if args.objects == 3 and not args.dino:
        parser.error("Three-object runs require --dino.")
    config = DetectionConfig.from_env(device="cuda" if args.dino else args.device, offline=True,
                                      short_edge=640, long_edge=1024, precision=args.dino_precision)
    image = load_image(args.image, config.max_image_pixels)
    if image.size != (640, 480):
        parser.error("Expected the 640x480 COCO cats photo.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = measure(args, image, config)
    output = args.output.with_name(args.output.stem + "-amp.json") if args.compare_fp32 else args.output
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["warm_latency_ms"], report["peak_allocated"], report["peak_reserved"])


if __name__ == "__main__":
    main()
