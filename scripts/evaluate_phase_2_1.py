import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from backend.core.config import DetectionConfig
from backend.models.clip.verifier import ClipVerifier
from backend.models.grounding_dino.detector import GroundingDinoDetector
from backend.models.grounding_dino.postprocessing import intersection_over_union
from backend.services.query_processor import category_key, prepare_query
from backend.utils.image_utils import load_image
from scripts.benchmark_detector import latency_summary

BOX = (.40, .45, .50, .55, .60)
TEXT = (.30, .35, .40)
PAIRS = ("mobile phone and water bottle", "a person and a backpack", "a laptop and a keyboard and a computer mouse",
         "a pen and a mobile phone")


def cases(manifest, images):
    photos = {}
    for entry in manifest:
        image = load_image(images / f"{entry['id']}.jpg", 25_000_000)
        w, h = image.size
        boxes = [(item["category"], tuple(value * scale for value, scale in
                                         zip(item["xyxy_normalized"], (w, h, w, h), strict=True)))
                 for item in entry["boxes"]]
        photos[entry["id"]] = image, boxes
        names = {category for category, _ in boxes}
        index = (0 if names & {"smartphone", "water bottle"} else
                 1 if names & {"person", "backpack"} and not names & {"keyboard", "laptop"} else
                 3 if "pen" in names else 2)
        yield entry["id"], image, boxes, PAIRS[index], "multiple"
        if names & {"smartphone", "water bottle"}:
            label = "mobile phone" if "smartphone" in names else "water bottle"
            yield entry["id"] + "_single", image, boxes, label, "single"
    phone, boxes = photos["5185966a8046f472"]
    yield "dim_phone", ImageEnhance.Brightness(phone).enhance(.42), boxes, PAIRS[0], "multiple"
    yield "negative_phone", phone, boxes, "water bottle", "negative"
    board = Image.new("RGB", (960, 540), (213, 210, 206))
    annotations = []
    for key, slot in (("5185966a8046f472", 0), ("3f68d660d5fd07e5", 480)):
        image, boxes = photos[key]
        tile = image.copy()
        tile.thumbnail((440, 480))
        ox, oy = slot + (480 - tile.width) // 2, (540 - tile.height) // 2
        board.paste(tile, (ox, oy))
        for label, (x1, y1, x2, y2) in boxes:
            box = (ox + x1 * tile.width / image.width, oy + y1 * tile.height / image.height,
                   ox + x2 * tile.width / image.width, oy + y2 * tile.height / image.height)
            annotations.append((label, box))
            if label == "smartphone":
                left, top, right, bottom = box
                ImageDraw.Draw(board).rectangle((left, top + .43 * (bottom - top), right,
                                                 top + .59 * (bottom - top)), fill=(104, 105, 106))
    yield "phone_and_bottle_occluded", board, annotations, PAIRS[0], "multiple"
    yield "empty", Image.new("RGB", (640, 480), (192, 192, 192)), [], PAIRS[0], "negative"


def evaluate_predictions(detections, boxes, query):
    requested = {category_key(phrase) for phrase in query.phrases}
    truth = [(label, box) for label, box in boxes if label in requested]
    unmatched = set(range(len(truth)))
    spatial = set(unmatched)
    counter = Counter(ground_truth=len(truth), predictions=len(detections))
    overlaps = []
    confusion = []
    for detection in sorted(detections, key=lambda d: d.matching_score, reverse=True):
        label = category_key(detection.label)
        eligible = [(index, intersection_over_union(detection.box_xyxy, box))
                    for index, (_, box) in enumerate(truth)]
        index, similarity = max((pair for pair in eligible if pair[0] in spatial),
                                key=lambda pair: pair[1], default=(-1, 0.))
        if similarity >= .5:
            spatial.remove(index)
            counter["localized"] += 1
            if truth[index][0] == label:
                counter["correct_label"] += 1
            else:
                confusion.append((truth[index][0], label))
        index, similarity = max((pair for pair in eligible if pair[0] in unmatched and truth[pair[0]][0] == label),
                                key=lambda pair: pair[1], default=(-1, 0.))
        if similarity >= .5:
            unmatched.remove(index)
            overlaps.append(similarity)
            counter["tp"] += 1
        else:
            counter["fp"] += 1
    counter["fn"] = len(unmatched)
    return {**counter, "tp": counter["tp"], "fp": counter["fp"], "fn": counter["fn"],
            "iou": overlaps, "classification_confusions": confusion}


def aggregate(rows):
    totals = Counter()
    ious = []
    confusion = Counter()
    for row in rows:
        totals.update({key: value for key, value in row.items() if isinstance(value, int)})
        ious.extend(row["iou"])
        confusion.update(tuple(pair) for pair in row["classification_confusions"])
    return {**totals, "mean_matched_iou": sum(ious) / len(ious) if ious else None,
            "label_accuracy_among_geometric_matches": totals["correct_label"] / totals["localized"]
            if totals["localized"] else None,
            "confusions": [{"truth": a, "prediction": b, "count": count} for (a, b), count in confusion.items()]}


def main():
    parser = argparse.ArgumentParser(description="Evaluate labeled Open Images scenes and fixed transformations.")
    parser.add_argument("--manifest", type=Path, default=Path("test_images/phase2_1_manifest.json"))
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--short-edge", type=int, default=640)
    parser.add_argument("--long-edge", type=int, default=1024)
    parser.add_argument("--precision", choices=("fp32", "amp-fp16"), default="fp32")
    parser.add_argument("--clip-device", choices=("cuda", "cpu"), action="append", default=[])
    args = parser.parse_args()
    baseline = DetectionConfig.from_env(device=args.device, offline=True, short_edge=args.short_edge,
                                        long_edge=args.long_edge, precision=args.precision,
                                        nms_iou=None, phrase_scoring=False)
    detector = GroundingDinoDetector(baseline)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    scenes = list(cases(manifest, args.images))
    all_rows = []
    selected = replace(baseline, box_threshold=.45, text_threshold=.30, nms_iou=.50, phrase_scoring=True)
    for name, image, boxes, text, group in scenes:
        row = {"case": name, "group": group, "query": text, "results": {}, "examples": {}}
        for synonyms in (False, True):
            query = prepare_query(text, synonyms=synonyms)
            options = {
                f"{pipeline}{'-syn' if synonyms else ''}@{box:.2f}/{threshold:.2f}/{nms}":
                    replace(baseline, box_threshold=box, text_threshold=threshold,
                            nms_iou=.50 if nms else None, phrase_scoring=pipeline == "scoped")
                for pipeline in ("legacy", "scoped") for box in BOX for threshold in TEXT for nms in (0, 1)
            }
            decoded = detector.evaluate(image, query, options)
            for key, detections in decoded.items():
                row["results"][key] = evaluate_predictions(detections, boxes, query)
                if key in ("legacy@0.40/0.30/0", "scoped@0.45/0.30/1", "scoped-syn@0.45/0.30/1"):
                    row["examples"][key] = [asdict(detection) for detection in detections]
        all_rows.append(row)
        print(f"Evaluated {name}", flush=True)
    results = {setting: {
        group: aggregate(row["results"][setting] for row in all_rows if group == "all" or row["group"] == group)
        for group in ("all", "single", "multiple", "negative")
    } for setting in all_rows[0]["results"]}
    payload = {"profile": {"short_edge": args.short_edge, "long_edge": args.long_edge,
                           "precision": args.precision}, "settings": results, "cases": all_rows, "clip": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    detector.config = selected
    clip_scenes = [scene for scene in scenes if scene[0] in {
        "5185966a8046f472", "5825bc5eb83d4152", "3f68d660d5fd07e5", "7408fef212a5d3bc",
        "negative_phone", "phone_and_bottle_occluded", "empty",
    }]
    for device in args.clip_device:
        verifier = ClipVerifier(baseline.cache_dir, device)
        verification, dino_only, verified_only, timing, combined, peaks = [], [], [], [], [], []
        try:
            verifier.load()
            for name, image, boxes, text, _ in clip_scenes:
                query = prepare_query(text)
                raw = detector.detect(image, query)
                verified = verifier.verify(image, query, raw)
                dino_only.append(evaluate_predictions(raw.detections, boxes, query))
                promoted = [item for item in verified.detections if item.verification.status == "verified"]
                verified_only.append(evaluate_predictions(promoted, boxes, query))
                if raw.detections:
                    timing.append(verified.verification_ms)
                    combined.append(verified.verification_ms + verified.timings.total_ms)
                if verified.cuda_memory:
                    peaks.append(asdict(verified.cuda_memory))
                verification.append({"case": name, "detections": [asdict(item) for item in verified.detections]})
            payload["clip"][device] = {
                "before": aggregate(dino_only), "verified_only": aggregate(verified_only),
                "verification_ms_nonempty": latency_summary(timing) if timing else None,
                "combined_ms_nonempty": latency_summary(combined) if combined else None,
                "peak_cuda": {key: max(peak[key] for peak in peaks) for key in peaks[0]} if peaks else None,
                "examples": verification,
            }
        except (OSError, ValueError, RuntimeError) as error:
            payload["clip"][device] = {"error": str(error)}
        del verifier
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"CLIP {device}: {payload['clip'][device].get('error', 'complete')}", flush=True)


if __name__ == "__main__":
    main()
