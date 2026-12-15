from dataclasses import dataclass, replace
from math import hypot

import numpy as np

from backend.models.grounding_dino.postprocessing import intersection_over_union
from backend.services.query_processor import category_key
from backend.services.segmentation import Instance, object_name


@dataclass(frozen=True)
class Identity:
    instance: Instance
    seen_at: float
    state: str


def plausible(previous, current):
    if current is None:
        return False
    left, top, right, bottom = previous.box
    x, y, r, b = current.box
    movement = hypot(x + r - left - right, y + b - top - bottom) / 2
    return .30 <= current.area / previous.area <= 3.0 and movement <= .85 * hypot(right - left, bottom - top)


class ObjectIdentities:
    def __init__(self, limit, expire=3.):
        self.limit = limit
        self.expire = expire
        self.records = {}
        self.serial = 0
        self.removed = self.losses = self.reacquired = 0

    def reset(self):
        self.records.clear()

    def _expire(self, now):
        for key, record in tuple(self.records.items()):
            if now - record.seen_at >= self.expire:
                del self.records[key]
                self.removed += 1

    def _lose(self, key):
        record = self.records[key]
        if record.state != "lost":
            self.losses += 1
            self.records[key] = replace(record, state="lost")

    def update_masks(self, keys, masks, now):
        self._expire(now)
        seen = []
        for key, mask in zip(keys, masks, strict=True):
            record = self.records.get(key)
            if not record or record.state == "lost":
                continue
            if not plausible(record.instance.mask, mask):
                self._lose(key)
                continue
            state = "confirmed" if record.state == "tentative" else "tracked"
            item = replace(record.instance, mask=mask, state=state)
            self.records[key] = Identity(item, now, state)
            seen.append(item)
        return tuple(seen)

    def associate(self, detections, masks, now):
        self._expire(now)
        observations = [(det, mask) for det, mask in zip(detections, masks, strict=True) if mask is not None][:self.limit]
        scores = {}
        for index, (det, mask) in enumerate(observations):
            for key, record in self.records.items():
                old = record.instance.mask
                if category_key(det["label"]) != category_key(record.instance.detection["label"]):
                    continue
                if not plausible(old, mask):
                    continue
                overlap = intersection_over_union(old.box, mask.box)
                minimum = .55 if record.state == "lost" else .30
                if overlap < minimum:
                    continue
                mask_overlap = 0.
                if old.data.shape == mask.data.shape:
                    intersection = np.count_nonzero(old.data & mask.data)
                    mask_overlap = intersection / (old.area + mask.area - intersection)
                scores[index, key] = (overlap + mask_overlap) / 2
        used = set()
        seen = []
        for index, (det, mask) in enumerate(observations):
            candidates = sorted(((score, key) for (slot, key), score in scores.items()
                                 if slot == index and key not in used), reverse=True)
            best = None
            if candidates:
                score, key = candidates[0]
                rival = max((value for (slot, name), value in scores.items()
                             if slot != index and name == key), default=0.)
                if score - rival >= .10 and (len(candidates) == 1 or score - candidates[1][0] >= .10):
                    best = key
            if best is None:
                self.serial += 1
                best = object_name(det["label"], self.serial)
                state = "confirmed" if det["matching_score"] >= .65 else "tentative"
            elif self.records[best].state == "lost":
                state = "reacquiring"
                self.reacquired += 1
            else:
                state = "confirmed" if self.records[best].state == "tentative" else "tracked"
            item = Instance(best, det, mask, state)
            self.records[best] = Identity(item, now, state)
            used.add(best)
            seen.append(item)
        for key in self.records.keys() - used:
            self._lose(key)
        for key in sorted(self.records.keys() - used, key=lambda key: self.records[key].seen_at):
            if len(self.records) <= 2 * self.limit:
                break
            del self.records[key]
            self.removed += 1
        return tuple(seen)
