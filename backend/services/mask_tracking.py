from dataclasses import asdict, dataclass, replace
from time import monotonic

import numpy as np

from backend.models.sam2.predictor import Sam2Error, make_mask
from backend.services.motion_tracking import project_boxes
from backend.services.object_identity import ObjectIdentities
from backend.services.segmentation import Instance


@dataclass(frozen=True)
class MaskUpdate:
    instances: tuple[Instance, ...]
    latency_ms: float
    allocated: int | None
    reserved: int | None
    propagated: bool
    lost: int
    anchor_sequence: int | None = None


def project_masks(instances, boxes):
    """Translate from the SAM bitmap once, using cumulative subpixel flow boxes."""
    aligned = []
    for instance, box in zip(instances, boxes, strict=True):
        if box is None:
            continue
        mask = instance.mask
        x1, y1, x2, y2 = mask.box
        dx, dy = round(box[0] - x1), round(box[1] - y1)
        height, width = mask.data.shape
        if dx == dy == 0:
            aligned.append(instance)
            continue
        data = np.zeros_like(mask.data)
        moved = x1 + dx, y1 + dy, x2 + dx, y2 + dy
        left, top, right, bottom = max(0, moved[0]), max(0, moved[1]), min(width, moved[2]), min(height, moved[3])
        if right <= left or bottom <= top:
            continue
        data[top:bottom, left:right] = mask.data[top - dy:bottom - dy, left - dx:right - dx]
        if moved == (left, top, right, bottom):
            data.setflags(write=False)
            shifted = replace(mask, data=data, box=moved)
        else:
            shifted = make_mask(data, (width, height), mask.score)
        if shifted is not None and shifted.area >= .65 * mask.area:
            aligned.append(replace(instance, mask=shifted))
    return tuple(aligned)


class MaskFlow:
    def __init__(self):
        self.source = self.sequence = None
        self.boxes = self.instances = ()

    def update(self, result, frame, history):
        if result is None or result.segmentation is None:
            self.source = None
            self.boxes = self.instances = ()
            return (), False
        instances = result.segmentation.instances
        if result is not self.source:
            self.source, self.sequence = result, result.frame.sequence
            self.boxes = tuple(item.mask.box for item in instances)
            self.instances = instances
        if frame.sequence == self.sequence:
            return self.instances, False
        if not history or history[-1].sequence != frame.sequence:
            return (), False
        self.boxes = project_boxes(self.boxes, self.sequence, history, clip=False)
        self.sequence = frame.sequence
        self.instances = project_masks(instances, self.boxes)
        return self.instances, bool(self.instances)


class MaskTracking:
    """Used only by the existing inference worker; the preview reads published snapshots."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.settings = predictor.settings
        self.identities = ObjectIdentities(self.settings.max_objects)
        self.generation = None
        self.failure = None
        self.last_detection = None
        self.keys = ()
        self.due = 0.
        self.size = None
        self.anchor_sequence = None

    def reset(self, generation):
        self.predictor.reset()
        self.identities.reset()
        self.generation = generation
        self.last_detection = None
        self.keys = ()
        self.due = 0.
        self.size = None
        self.anchor_sequence = None

    def warmup(self, image):
        width, height = image.size
        try:
            self.predictor.stream(image, [(width * .25, height * .25, width * .75, height * .75)])
            self.predictor.reset()
        except Sam2Error as error:
            self.failure = str(error)
            self.predictor.close()

    def step(self, image, generation, tracking, detect, *, sequence=None):
        if self.generation != generation or (self.size is not None and self.size != image.size):
            self.reset(generation)
        self.size = image.size
        if self.failure:
            return detect(), True, None
        did_detect = False
        try:
            now = monotonic()
            if tracking and now < self.due and not self.keys and self.last_detection is not None:
                return self.last_detection, False, None
            if tracking and now < self.due and self.keys and self.predictor.session_active:
                batch = self.predictor.stream(image)
                instances = self.identities.update_masks(self.keys, batch.masks, now)
                if len(instances) != len(self.keys):
                    self.due = 0.
                return self.last_detection, False, self._publish(instances, batch, True)
            self.last_detection = detect()
            self.anchor_sequence = sequence
            did_detect = True
            accepted = [item for item in self.last_detection.detections
                        if item.verification is None or item.verification.status == "verified"]
            accepted = accepted[:self.settings.max_objects]
            self.due = monotonic() + self.settings.redetect_interval
            if not accepted:
                self.due = monotonic() + min(1., self.settings.redetect_interval)
                self.predictor.reset()
                self.keys = ()
                self.identities.associate([], [], now)
                return self.last_detection, True, MaskUpdate((), 0., None, None, False, self._lost(), sequence)
            seed = self.predictor.stream(image, [item.box_xyxy for item in accepted])
            instances = self.identities.associate([asdict(item) for item in accepted], seed.masks, now)
            self.keys = tuple(item.object_id for item in instances)
            if len(self.keys) != len(accepted):
                # The upstream session keeps empty seed slots; don't shift IDs into those slots.
                self.predictor.reset()
                self.keys = ()
                self.due = 0.
            return self.last_detection, True, self._publish(instances, seed, False)
        except Sam2Error as error:
            self.failure = str(error)
            self.predictor.close()
            return self.last_detection if did_detect else detect(), True, None

    def _lost(self):
        return sum(record.state == "lost" for record in self.identities.records.values())

    def _publish(self, instances, batch, propagated):
        return MaskUpdate(instances, batch.latency_ms, batch.allocated, batch.reserved,
                          propagated, self._lost(), self.anchor_sequence)
