import cv2
import numpy as np

from backend.utils.visualization import DARK, FONT, draw_boxes, draw_text


def _fit_text(text, pixels, scale):
    text = " ".join(text.split()).encode("ascii", "replace").decode()
    if cv2.getTextSize(text, FONT, scale, 1)[0][0] <= pixels:
        return text
    while text and cv2.getTextSize(text + "...", FONT, scale, 1)[0][0] > pixels:
        text = text[:-1]
    return text + "..."


def render_webcam(frame, view, detections, device, *, synchronized=False, editor=None, notice="", search=None):
    height, width = frame.bgr.shape[:2] if frame is not None else (360, 640)
    canvas_width = max(640, width)
    scale = min(.76, canvas_width / 1340)
    row_height = round(28 * scale) + 6
    header = row_height * 7 + 8
    canvas = np.full((height + header, canvas_width, 3), DARK, dtype=np.uint8)
    if frame is not None:
        offset = (canvas_width - width) // 2
        canvas[header:, offset:offset + width] = frame.bgr
        draw_boxes(canvas, detections, (offset, header, width, height), scale)

    telemetry = view.telemetry
    latency = f"{telemetry.inference_ms:.0f} ms forward" if telemetry else "-- ms forward"
    detection_age = view.tracking.age_s if view.tracking is not None else view.detection_age_s
    sam = view.detection.segmentation if view.detection else None
    age = "-- age" if detection_age is None else f"{detection_age:.2f} s {'mask' if sam is not None else 'AI'} age"
    if sam is not None and view.detection_age_s is not None:
        age = f"{view.detection_age_s:.2f} s mask age"
    memory = "CUDA memory --"
    if telemetry and telemetry.allocated_peak_bytes is not None:
        memory = (f"CUDA peak {telemetry.allocated_peak_bytes / 2**20:.0f} alloc / "
                  f"{telemetry.reserved_peak_bytes / 2**20:.0f} reserved MiB")
    if not device.startswith("cuda"):
        memory = "CPU"
    status = "Paused" if view.search.paused else "Live"
    if synchronized:
        status = "Synchronized screenshot"
    elif frame is None:
        status = "Opening camera"
    if view.tracking is not None:
        confirmed = sum(track.state == "confirmed" for track in view.tracking.tracks)
        tentative = len(view.tracking.tracks) - confirmed
        count_status = f"{confirmed} confirmed | {tentative} tentative | {view.tracking.lost} lost | {view.tracking.expired} expired"
    elif view.detection:
        counts = ", ".join(f"{label} {count}" for label, count in sorted(view.detection.category_counts.items()))
        count_status = f"{len(detections)} objects" + (f"  [{counts}]" if counts else "")
    else:
        count_status = "Waiting for fresh detections" if view.search.query and not view.search.paused else "No active detection"
        if view.inference_busy:
            count_status = "Inference running"

    query = view.search.query.original if view.search.query else "(none)"
    verification = f" | CLIP {telemetry.verification_ms:.0f} ms" if telemetry and telemetry.verification_ms is not None else ""
    uncertain = sum(item.verification is not None and item.verification.status == "uncertain"
                    for item in view.detection.inference.detections) if view.detection else 0
    if uncertain:
        count_status += f" | {uncertain} uncertain"
    if sam is not None:
        label = "propagated" if sam.propagated else "seed"
        number = view.detection.frame.sequence
        instances = sam.instances if view.mask_inset or view.mask_instances is None else view.mask_instances
        alignment = ("screenshot" if synchronized else "delayed inset" if view.mask_inset else
                     "aligned" if instances else "waiting for reliable masks")
        count_status = (f"SAM {label} #{number} | {alignment} | {len(instances)} masks | "
                        f"{sam.latency_ms:.0f} ms | {sam.lost} lost")
    if search is not None:
        label = "Source inset | " if view.mask_inset and not synchronized else ""
        count_status = f"{label}{search['matching_count']} matches"
        if search["issues"]:
            count_status += f" | {search['status']} (" + ", ".join(search["issues"]) + ")"
    lines = [
        f"{status}  |  {device}  |  {latency}  |  {age}{verification}",
        f"Camera {view.camera_fps:.1f} FPS  |  Display {view.display_fps:.1f} FPS  |  "
        f"AI {view.inference_fps:.2f} FPS  |  Flow {view.tracking_fps:.1f} FPS",
        f"{memory}   |   Box {view.search.box_threshold:.2f}   Text {view.search.text_threshold:.2f}",
        count_status,
        f"Query: {query}",
        f"New query: {editor}_" if editor is not None else
        "N query   Space pause   S screenshot   [ ] box   - = text   R clear   Q quit",
        notice or view.error or ("Enter apply / Esc cancel" if editor is not None else
                                 "M segment  V view  I inset  T temporal  X reset  , . opacity" if view.search.segment else ""),
    ]
    for index, line in enumerate(lines, start=1):
        color = (140, 219, 241) if index == 1 else ((160, 196, 255) if index == 7 and line else (239, 241, 246))
        draw_text(canvas, _fit_text(line, canvas_width - 30, scale),
                  (15, index * row_height), scale, color)
    return canvas
