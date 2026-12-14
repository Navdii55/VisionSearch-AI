import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import platform
import statistics

import torch

from backend.core.config import DetectionConfig
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.models.grounding_dino.postprocessing import intersection_over_union
from backend.services.query_processor import prepare_query
from backend.utils.image_utils import load_image
from scripts.detect_image import add_inference_arguments


def resolution_arg(value):
    try:
        short, long = map(int, value.lower().split("x"))
        if not 32 <= short <= long <= 2048:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("Use SHORTxLONG and 32 <= SHORT <= LONG <= 2048.") from None
    return short, long


def latency_summary(values):
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p95": sorted(values)[math.ceil(.95 * len(values)) - 1],
    }


def compare_detections(reference, sample):
    remaining = list(sample)
    pairs = []
    for original in reference:
        candidates = [(intersection_over_union(original.box_xyxy, other.box_xyxy), index)
                      for index, other in enumerate(remaining) if other.label == original.label]
        overlap, index = max(candidates, default=(0., -1))
        if overlap >= .5:
            pairs.append((overlap, abs(original.matching_score - remaining.pop(index).matching_score)))
    return {
        "reference_count": len(reference), "sample_count": len(sample), "matched": len(pairs),
        "mean_iou": statistics.mean(pair[0] for pair in pairs) if pairs else None,
        "max_absolute_matching_score_delta": max((pair[1] for pair in pairs), default=None),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark cached Grounding DINO on one local image.")
    add_inference_arguments(parser)
    parser.add_argument("--query", required=True)
    parser.add_argument("--resolution", action="append", type=resolution_arg, metavar="SHORTxLONG")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.warmup < 1 or args.iterations < 1:
        parser.error("--warmup and --iterations must be positive.")
    try:
        config = DetectionConfig.from_env(**{
            name: value for name in ("device", "box_threshold", "text_threshold", "precision", "offline")
            if (value := getattr(args, name)) is not None
        })
        logging.basicConfig(level=config.log_level, format="%(levelname)s %(message)s")
        query = prepare_query(args.query)
        image = load_image(args.image, config.max_image_pixels)
        detector = GroundingDinoDetector(config)
        detector.load()
        results = []
        first_by_resolution = []
        for resolution in args.resolution or [(config.short_edge, config.long_edge)]:
            logging.info("Benchmarking %s at %sx%s", detector.device, *resolution)
            first = detector.detect(image, query, resolution=resolution)
            first_by_resolution.append(first)
            memory = [first.cuda_memory] if first.cuda_memory else []
            for _ in range(args.warmup):
                warm = detector.detect(image, query, resolution=resolution)
                if warm.cuda_memory:
                    memory.append(warm.cuda_memory)
            runs = [detector.detect(image, query, resolution=resolution) for _ in range(args.iterations)]
            memory.extend(run.cuda_memory for run in runs if run.cuda_memory)
            results.append({
                "short_edge": resolution[0], "long_edge": resolution[1],
                "tensor_shape_nchw": first.tensor_shape_nchw,
                "first_image_timings_ms": asdict(first.timings),
                "warmed_ms": {
                    field: latency_summary([getattr(run.timings, field) for run in runs])
                    for field in asdict(first.timings)
                },
                "peak_cuda_memory": {
                    field: max(getattr(peak, field) for peak in memory)
                    for field in asdict(memory[0])
                } if memory else None,
                "first_detections": [asdict(detection) for detection in first.detections],
                "warmed_samples": [
                    {"timings": asdict(run.timings),
                     "consistency": compare_detections(first.detections, run.detections)}
                    for run in runs
                ],
            })
        reference = max(range(len(results)), key=lambda index: (
            results[index]["short_edge"], results[index]["long_edge"]
        ))
        for summary, first in zip(results, first_by_resolution, strict=True):
            summary["comparison_to_largest_resolution"] = compare_detections(
                first_by_resolution[reference].detections, first.detections
            )
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "torch_version": str(torch.__version__),
            "cpu_threads": torch.get_num_threads(),
            "device": str(detector.device),
            "device_name": torch.cuda.get_device_name(detector.device) if detector.device.type == "cuda" else "CPU",
            "image": str(args.image.absolute()), "image_size_wh": image.size,
            "query": asdict(query), "model": config.model_id, "revision": config.model_revision,
            "offline": config.offline, "precision": config.precision,
            "box_threshold": config.box_threshold, "text_threshold": config.text_threshold,
            "nms_iou": config.nms_iou, "max_detections": config.max_detections,
            "warmup_iterations": args.warmup, "measured_iterations": args.iterations,
            "cold_model_loading_ms": detector.model_load_ms,
            "cold_model_loading_cuda_memory": asdict(detector.model_load_cuda_memory)
            if detector.model_load_cuda_memory else None,
            "resolutions": results,
        }
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
            print(args.output)
        else:
            print(payload, end="")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
