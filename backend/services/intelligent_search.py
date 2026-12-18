from itertools import islice, product
from math import hypot

import cv2
import numpy as np

from backend.models.grounding_dino.postprocessing import intersection_over_union
from backend.services.query_processor import category_key


def _crop(box, size):
    width, height = size
    x1, y1, x2, y2 = map(round, box)
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def estimate_color(bgr, box, mask=None):
    x1, y1, x2, y2 = _crop(box, bgr.shape[1::-1])
    if mask is None:
        # The central crop is a weaker signal and requires greater consensus.
        dx, dy = (x2 - x1) // 4, (y2 - y1) // 4
        x1, x2, y1, y2 = x1 + dx, x2 - dx, y1 + dy, y2 - dy
    source = "mask" if mask is not None else "box"
    unknown = {"colors": (), "fractions": {}, "source": source, "status": "uncertain"}
    if x2 - x1 < 4 or y2 - y1 < 4:
        return unknown
    size = (min(64, x2 - x1), min(64, y2 - y1))
    pixels = cv2.resize(bgr[y1:y2, x1:x2], size, interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    if mask is not None:
        foreground = cv2.resize(mask[y1:y2, x1:x2].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        hsv = hsv[foreground != 0]
    h, s, v = hsv.reshape(-1, 3).T
    if h.size < 24:
        return unknown
    if np.median(v) < 18 and np.percentile(bgr[::24, ::24].max(axis=2), 75) < 75:
        return unknown
    neutral = s < 48
    chromatic = (s >= 60) & (v >= 58)
    orange = chromatic & (h >= 8) & (h < 23)
    rose = chromatic & ((h >= 164) | (h < 8)) & (s < 165) & (v >= 150)
    votes = {
        "black": v < 53,
        "white": neutral & (v >= 190),
        "grey": neutral & (v >= 53) & (v < 190),
        "red": chromatic & ((h < 8) | (h >= 172)) & ~rose,
        "orange": orange & (v >= 155),
        "brown": orange & (v < 155),
        "yellow": chromatic & (h >= 23) & (h < 35),
        "green": chromatic & (h >= 35) & (h < 85),
        "blue": chromatic & (h >= 90) & (h < 132),
        "purple": chromatic & (h >= 132) & (h < 164),
        "pink": rose | (chromatic & (h >= 164) & (h < 172)),
    }
    fractions = {name: float(np.count_nonzero(values) / h.size) for name, values in votes.items()}
    ranked = sorted(fractions, key=fractions.get, reverse=True)
    if mask is not None:
        colors = tuple(name for name in ranked if fractions[name] >= .22)
        if not colors or sum(fractions[name] for name in colors) < .60:
            colors = ()
    else:
        colors = (ranked[0],) if fractions[ranked[0]] >= .80 else ()
    return {"colors": colors, "fractions": {name: round(value, 3) for name, value in fractions.items() if value},
            "source": source, "status": "estimated" if colors else "uncertain"}


def color_evidence(bgr, rows, masks, sequence=None):
    return {row["detection_id"]: {**estimate_color(bgr, row["box_xyxy"], masks.get(row["detection_id"])),
                                  "source_frame_sequence": sequence}
            for row in rows}


def _category(text):
    key = category_key(text)
    return {"phone": "smartphone", "water bottle": "bottle"}.get(key, key)


def _fits(row, spec):
    if _category(row.get("search_phrase") or row["label"]) != _category(spec.category):
        return False
    if (row.get("verification") or {}).get("status") == "uncertain":
        return None
    if not spec.colors:
        return True
    estimate = row["estimated_color"]
    if not estimate or estimate["status"] == "uncertain":
        return None
    if all(color in estimate["colors"] for color in spec.colors):
        return True
    if any(estimate["fractions"].get(color, 0) >= .10 for color in spec.colors):
        return None
    return False


def _area(box):
    return max(0., box[2] - box[0]) * max(0., box[3] - box[1])


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _relation(name, target, refs, size, masks):
    box, other = target["box_xyxy"], refs[0]["box_xyxy"]
    x, y = _center(box)
    u, v = _center(other)
    dx, dy = (x - u) / size[0], (y - v) / size[1]
    if name in {"left of", "right of", "above", "below"}:
        return {"left of": dx < -.025, "right of": dx > .025,
                "above": dy < -.025, "below": dy > .025}[name]
    if name in {"near", "beside"}:
        return hypot(dx, dy) <= .25 and (name == "near" or abs(dx) > .025 and abs(dy) <= .10)
    if name == "between":
        a, b = _center(refs[1]["box_xyxy"])
        ax, ay = (a - u) / size[0], (b - v) / size[1]
        length = hypot(ax, ay)
        if length < .06:
            return None
        position = (dx * ax + dy * ay) / length**2
        offset = abs(dx * ay - dy * ax) / length
        return .10 <= position <= .90 and offset <= min(.12, .35 * length)
    if name in {"larger than", "smaller than"}:
        use_masks = all(row["area_source"] == "mask" for row in (target, *refs))
        first, second = (row["apparent_area_px"] if use_masks else _area(row["box_xyxy"])
                         for row in (target, *refs))
        if abs(first - second) <= .05 * max(first, second):
            return None
        return first > second if name == "larger than" else first < second
    intersection = (max(box[0], other[0]), max(box[1], other[1]),
                    min(box[2], other[2]), min(box[3], other[3]))
    overlap = _area(intersection)
    denominator = _area(box) if name == "inside" else min(_area(box), _area(other))
    first, second = (masks.get(row["detection_id"]) for row in (target, *refs))
    if overlap and first is not None and second is not None:
        x1, y1, x2, y2 = _crop(intersection, size)
        overlap = np.count_nonzero(first[y1:y2, x1:x2] & second[y1:y2, x1:x2])
        denominator = (target["apparent_area_px"] if name == "inside" else
                       min(target["apparent_area_px"], refs[0]["apparent_area_px"]))
    return bool(denominator and overlap / denominator >= (.90 if name == "inside" else .05))


def evaluate_search(plan, candidates, size, colors, masks=None, *, areas=None):
    """Apply the plan to one geometry frame. Color evidence can come from an earlier SAM/AI frame."""
    masks, areas = masks or {}, areas or {}
    rows = []
    for row in sorted(candidates, key=lambda item: item["matching_score"], reverse=True):
        key = _category(row.get("search_phrase") or row["label"])
        if (row.get("verification") or {}).get("status") == "rejected" or any(
            key == previous["category"] and (row["detection_id"] == previous["detection_id"] or
            intersection_over_union(row["box_xyxy"], previous["box_xyxy"]) >= .75) for previous in rows
        ):
            continue
        oid = row["detection_id"]
        matched = []
        rows.append({**row, "object_id": oid, "category": key, "estimated_color": colors.get(oid),
                     "apparent_area_px": areas.get(oid, _area(row["box_xyxy"])),
                     "area_source": "mask" if oid in areas else "box", "role": "candidate",
                     "matching_conditions": matched, "uncertain_conditions": []})
    issues = list(plan.unsupported)
    matches = []
    if not issues:
        for row in rows:
            if any(_fits(row, ref) is True for ref in plan.references):
                row["role"] = "reference"
        for row in rows:
            conditions, uncertainty = row["matching_conditions"], row["uncertain_conditions"]
            fits = [_fits(row, target) for target in plan.targets]
            if not any(fits):
                if None in fits:
                    uncertainty.append("target color or category uncertain")
                continue
            conditions.append("target category")
            if any(fit and target.colors for fit, target in zip(fits, plan.targets, strict=True)):
                conditions.append("target color")
            if plan.exclude:
                excluded = _fits(row, plan.exclude)
                if excluded is None:
                    uncertainty.append("exclusion uncertain")
                if excluded is not False:
                    continue
                conditions.append("passes exclusion")
            if plan.references:
                groups = [[ref for ref in rows if ref is not row and _fits(ref, spec) is True]
                          for spec in plan.references]
                ambiguous = any(_fits(ref, spec) is None for spec in plan.references for ref in rows if ref is not row)
                if len(groups) == 2 and plan.references[0] == plan.references[1]:
                    options = [tuple(groups[0])] if len(groups[0]) == 2 else []
                else:
                    distinct = (pair for pair in product(*groups)
                                if len({ref["object_id"] for ref in pair}) == len(pair))
                    options = list(islice(distinct, 2))
                if ambiguous or len(options) != 1:
                    uncertainty.append("missing, uncertain or ambiguous reference")
                    continue
                refs = options[0]
                verdict = _relation(plan.relation, row, refs, size, masks)
                row["relationship"] = {"type": plan.relation, "reference_ids": [ref["object_id"] for ref in refs],
                                       "matches": verdict}
                if verdict is None:
                    uncertainty.append("relationship uncertain")
                if not verdict:
                    continue
                conditions.append(plan.relation)
            matches.append(row)
        if plan.rank and matches:
            use_masks = all(row["area_source"] == "mask" for row in matches)
            ranked = sorted(matches, key=lambda row: row["apparent_area_px"] if use_masks else _area(row["box_xyxy"]),
                            reverse=plan.rank == "largest")
            best = ranked[0]
            first = best["apparent_area_px"] if use_masks else _area(best["box_xyxy"])
            next_area = (ranked[1]["apparent_area_px"] if use_masks else _area(ranked[1]["box_xyxy"])) if len(ranked) > 1 else None
            if any(row["uncertain_conditions"] for row in rows) or (
                next_area is not None and abs(first - next_area) <= .05 * max(first, next_area)
            ):
                best["uncertain_conditions"].append("size ranking uncertain")
                matches = []
            else:
                best["matching_conditions"].append(plan.rank)
                best["size_comparison_source"] = "mask" if use_masks else "box"
                matches = [best]
    for row in matches:
        row["role"] = "match"
    issues.extend(dict.fromkeys(issue for row in rows for issue in row["uncertain_conditions"]))
    return {"matching_count": len(matches), "count_requested": plan.count,
            "status": "unsupported" if plan.unsupported else "uncertain" if issues else "evaluated",
            "issues": issues, "objects": rows}
