from dataclasses import dataclass, replace
from math import hypot

import cv2
import numpy as np

from backend.models.grounding_dino.postprocessing import Detection, intersection_over_union
from backend.services.query_processor import category_key

HISTORY_LIMIT = 45
MAX_TRACKS = 12


@dataclass(frozen=True)
class MotionFrame:
    sequence: int
    captured_at: float
    gray: np.ndarray
    size: tuple[int, int]

    @classmethod
    def from_frame(cls, frame):
        height, width = frame.bgr.shape[:2]
        factor = min(1., 320 / max(width, height))
        reduced = cv2.resize(frame.bgr, (max(1, round(width * factor)), max(1, round(height * factor))),
                             interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
        return cls(frame.sequence, frame.captured_at, gray, (width, height))


@dataclass(frozen=True)
class Track:
    track_id: int
    detection: Detection
    box_xyxy: tuple[float, float, float, float]
    source_sequence: int
    source_time: float
    frame_sequence: int
    state: str
    hits: int = 1

    @property
    def origin(self):
        return "AI" if self.source_sequence == self.frame_sequence else "flow"


@dataclass(frozen=True)
class TrackingView:
    tracks: tuple[Track, ...] = ()
    lost: int = 0
    expired: int = 0
    update_count: int = 0
    age_s: float | None = None


def move_box(box, first: MotionFrame, second: MotionFrame):
    return move_boxes([box], first, second)[0]


def move_boxes(boxes, first: MotionFrame, second: MotionFrame, *, clip=True):
    results = [None] * len(boxes)
    if first.size != second.size or second.captured_at - first.captured_at > .40:
        return results
    width, height = first.size
    sy, sx = first.gray.shape[0] / height, first.gray.shape[1] / width
    groups = []
    layout = []
    end = 0
    for index, box in enumerate(boxes):
        if box is None:
            continue
        x1, y1, x2, y2 = box
        roi = np.zeros_like(first.gray)
        roi[max(0, int(y1 * sy)):max(0, int(y2 * sy)),
            max(0, int(x1 * sx)):max(0, int(x2 * sx))] = 255
        points = cv2.goodFeaturesToTrack(first.gray, 16, .015, 4, mask=roi)
        if points is not None and len(points) >= 4:
            groups.append(points)
            layout.append((index, slice(end, end + len(points))))
            end += len(points)
    if not groups:
        return results
    points = np.concatenate(groups)
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(first.gray, second.gray, points, None, maxLevel=2)
    if moved is None:
        return results
    back, backward, _ = cv2.calcOpticalFlowPyrLK(second.gray, first.gray, moved, None, maxLevel=2)
    if back is None:
        return results
    p, q, r = (array.reshape(-1, 2) for array in (points, moved, back))
    mask = (forward.ravel() == 1) & (backward.ravel() == 1) & (np.linalg.norm(p - r, axis=1) < 1.8)
    displacement = q - p
    for index, section in layout:
        delta = displacement[section][mask[section]]
        if len(delta) >= max(4, (section.stop - section.start) // 2):
            results[index] = _translate(boxes[index], delta, sx, sy, width, height, clip)
    return results


def _translate(box, delta, sx, sy, width, height, clip):
    x1, y1, x2, y2 = box
    dx, dy = np.median(delta, axis=0)
    if np.median(np.linalg.norm(delta - (dx, dy), axis=1)) > 2.5:
        return None
    dx, dy = float(dx / sx), float(dy / sy)
    if hypot(dx, dy) > .65 * hypot(x2 - x1, y2 - y1):
        return None
    moved_box = (max(0., x1 + dx), max(0., y1 + dy), min(float(width), x2 + dx), min(float(height), y2 + dy))
    if moved_box[2] - moved_box[0] < .65 * (x2 - x1) or moved_box[3] - moved_box[1] < .65 * (y2 - y1):
        return None
    return moved_box if clip else (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


def project_boxes(boxes, source_sequence, history, *, clip=True):
    first = next((index for index, frame in enumerate(history) if frame.sequence == source_sequence), None)
    if first is None:
        return [None] * len(boxes)
    path = history[first:]
    stride = max(1, (len(path) - 1 + 5) // 6)
    hops = [*path[:-1:stride], path[-1]]
    for first, second in zip(hops, hops[1:]):
        boxes = move_boxes(boxes, first, second, clip=clip)
        if not any(box is not None for box in boxes):
            break
    return boxes


def _consistent(first, second):
    center_distance = hypot(first[0] + first[2] - second[0] - second[2],
                            first[1] + first[3] - second[1] - second[3]) / 2
    return intersection_over_union(first, second) >= .25 and center_distance <= (
        .45 * hypot(first[2] - first[0], first[3] - first[1])
    )


class TrackManager:
    def __init__(self, confirmations, strong_score, stale_seconds):
        self.confirmations = confirmations
        self.strong_score = strong_score
        self.stale_seconds = stale_seconds
        self.reset()

    def reset(self):
        self.tracks = []
        self.last_ai_sequence = 0
        self.last_ai_update = None
        self.next_id = 1
        self.last_frame = 0
        self.updates = 0
        self.expired = 0

    def update(self, history, result, now):
        current = history[-1]
        survivors = [track for track in self.tracks if now - track.source_time < self.stale_seconds]
        self.expired += len(self.tracks) - len(survivors)
        self.tracks = survivors
        if current.sequence != self.last_frame:
            advanced = self.tracks.copy()
            groups = {}
            for index, track in enumerate(self.tracks):
                if track.state != "lost":
                    groups.setdefault(track.frame_sequence, []).append(index)
            for sequence, indices in groups.items():
                projected = project_boxes([self.tracks[index].box_xyxy for index in indices], sequence, history)
                for index, box in zip(indices, projected, strict=True):
                    track = self.tracks[index]
                    advanced[index] = replace(track, box_xyxy=box, frame_sequence=current.sequence) if box else (
                        replace(track, state="lost", hits=0)
                    )
            self.tracks = advanced
            if any(track.state != "lost" for track in advanced):
                self.updates += 1
            self.last_frame = current.sequence
        if result and result.frame.sequence > self.last_ai_sequence:
            self.last_ai_sequence = result.frame.sequence
            index = getattr(result, "update_index", None)
            consecutive = index is None or self.last_ai_update is None or index == self.last_ai_update + 1
            self._merge(history, result, consecutive)
            self.last_ai_update = index
        visible = tuple(track for track in self.tracks if track.state != "lost")
        return TrackingView(visible, len(self.tracks) - len(visible), self.expired, self.updates,
                            max((now - track.source_time for track in visible), default=None))

    def _merge(self, history, result, consecutive):
        current = history[-1]
        remaining = self.tracks[:]
        confirmed = []
        eligible = [item for item in result.inference.detections[:MAX_TRACKS]
                    if not item.verification or item.verification.status == "verified"]
        projected = project_boxes([item.box_xyxy for item in eligible], result.frame.sequence, history)
        for detection, box in zip(eligible, projected, strict=True):
            if box is None:
                continue
            category = category_key(detection.label)
            matches = [track for track in remaining if category_key(track.detection.label) == category
                       and _consistent(track.box_xyxy, box)]
            if not matches and any(track.state == "confirmed" and category_key(track.detection.label) != category
                                   and intersection_over_union(track.box_xyxy, box) >= .70 for track in remaining):
                continue
            previous = max(matches, key=lambda track: intersection_over_union(track.box_xyxy, box), default=None)
            if previous:
                remaining.remove(previous)
            track_id = previous.track_id if previous else self.next_id
            if previous is None:
                self.next_id += 1
            hits = previous.hits + 1 if previous and consecutive else 1
            strong = detection.matching_score >= self.strong_score
            state = "confirmed" if strong or hits >= self.confirmations else "tentative"
            confirmed.append(Track(track_id, detection, box, result.frame.sequence, result.frame.captured_at,
                                   current.sequence, state, hits))
        self.tracks = (confirmed + [replace(track, state="lost", hits=0) for track in remaining])[:MAX_TRACKS]
