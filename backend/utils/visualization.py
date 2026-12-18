from colorsys import hsv_to_rgb
from contextlib import suppress
import hashlib
import textwrap

import cv2
import numpy as np

from backend.services.query_processor import phrase_key
from backend.services.detection_service import DetectionRun
from backend.utils.image_utils import rgb_to_bgr

FONT = cv2.FONT_HERSHEY_SIMPLEX
PALE = (239, 241, 246)
DARK = (28, 24, 23)
SEARCH_COLORS = {"match": (126, 225, 134), "reference": (246, 196, 88)}


def category_color(label: str) -> tuple[int, int, int]:
    hue = int.from_bytes(hashlib.blake2s(phrase_key(label).encode(), digest_size=2).digest()) / 65536
    return tuple(round(component * 255) for component in reversed(hsv_to_rgb(hue, .52, 1)))


def draw_text(canvas, text, point, scale, color=PALE, thickness=1):
    cv2.putText(canvas, text, point, FONT, scale, color, thickness, cv2.LINE_AA)


def render_detection(run: DetectionRun, *, image=None, boxes=True) -> np.ndarray:
    image = rgb_to_bgr(run.image) if image is None else image
    height, width = image.shape[:2]
    result = run.result
    canvas_width = max(640, width)
    scale = max(.55, min(2., canvas_width / 1100))
    line_height = round(30 * scale) + 8
    thickness = max(1, round(scale))
    original = " ".join(result["original_query"].split()).encode("ascii", "replace").decode()
    counts = "  |  ".join(f"{key}: {count}" for key, count in result["category_counts"].items())
    counts = counts.encode("ascii", "replace").decode()
    chars = max(28, int((canvas_width - 42) / (13 * scale)))
    query_lines = textwrap.wrap(original, chars)
    count_lines = textwrap.wrap(counts, chars) or ["No matches"]
    search = result.get("intelligent_search")
    if search and search["issues"]:
        count_lines += textwrap.wrap(", ".join(search["issues"]), chars)
    header = (len(query_lines) + len(count_lines) + 1) * line_height + 18
    canvas = np.full((height + header, canvas_width, 3), DARK, dtype=np.uint8)
    offset = (canvas_width - width) // 2
    canvas[header:, offset:offset + width] = image
    count = result["total_detections"]
    timing = result["timings"]["inference_ms"]
    draw_text(canvas, f"{count} {'object' if count == 1 else 'objects'}  |  "
              f"{result['device']}  |  {timing:.1f} ms inference", (17, line_height), scale,
              (225, 221, 155), thickness)
    for index, line in enumerate([*query_lines, *count_lines], start=2):
        draw_text(canvas, line, (17, index * line_height), scale, PALE, thickness)

    if boxes:
        draw_boxes(canvas, result["detections"], (offset, header, width, height), scale)
    return canvas


def draw_boxes(canvas, detections, image_rect, scale):
    offset, header, width, height = image_rect
    canvas_width = canvas.shape[1]
    thickness = max(1, round(scale))
    annotations = []
    for detection in detections:
        left, top, right, bottom = detection["box_xyxy"]
        x1 = offset + min(round(left), width - 1)
        y1 = header + min(round(top), height - 1)
        x2 = offset + min(round(right), width - 1)
        y2 = header + min(round(bottom), height - 1)
        verification = (detection.get("verification") or {}).get("status")
        color = category_color(detection["label"])
        if verification == "uncertain":
            color = (76, 167, 255)
        elif detection.get("state") == "tentative":
            color = (95, 233, 245)
        elif detection.get("origin") == "flow":
            color = (240, 219, 91)
        elif verification == "verified":
            color = (144, 237, 136)
        color = SEARCH_COLORS.get(detection.get("role"), color)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(2, thickness), cv2.LINE_AA)
        annotations.append((detection, x1, y1, y2, color))

    occupied: list[tuple[int, int, int, int]] = []
    for detection, x1, y1, y2, color in annotations:
        label = detection["label"].encode("ascii", "replace").decode()
        verification = (detection.get("verification") or {}).get("status", "")
        if detection.get("role"):
            colors = (detection.get("estimated_color") or {}).get("colors", ())
            status = " ".join((detection["role"], *colors))
        else:
            status = "/".join(part for part in (detection.get("state", ""), detection.get("origin", ""), verification) if part)
        suffix = f"  {status}" if status else ""
        text = f"#{detection['detection_id']}  {label}  {detection['matching_score']:.1%}{suffix}"
        (text_width, text_height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
        while text_width + 12 >= canvas_width and len(label) > 4:
            label = label[:-4].rstrip()
            text = f"#{detection['detection_id']}  {label}...  {detection['matching_score']:.1%}{suffix}"
            (text_width, text_height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
        tag_width, tag_height = text_width + 12, text_height + baseline + 8
        x = min(x1, canvas_width - tag_width)
        top_positions = (y1 - tag_height - 2, y1 + 2, y2 + 2, y2 - tag_height - 2)
        options = [max(header, min(y, canvas.shape[0] - tag_height)) for y in top_positions]
        y = next((row for row in options if all(
            x + tag_width <= l or x >= r or row + tag_height <= t or row >= b
            for l, t, r, b in occupied
        )), options[0])
        occupied.append((x, y, x + tag_width, y + tag_height))
        cv2.rectangle(canvas, (x, y), (x + tag_width - 1, y + tag_height - 1), color, cv2.FILLED)
        draw_text(canvas, text, (x + 6, y + text_height + 4), scale, DARK, thickness)


def preview_image(canvas):
    name = "VisionSearch AI - press a key to close"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    try:
        height, width = canvas.shape[:2]
        fit = min(1., 1100 / width, 750 / height)
        cv2.resizeWindow(name, round(width * fit), round(height * fit))
        cv2.imshow(name, canvas)
        while cv2.waitKey(100) == -1 and cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1:
            pass
    finally:
        with suppress(cv2.error):
            cv2.destroyWindow(name)
