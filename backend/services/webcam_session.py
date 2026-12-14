from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from math import isfinite
from threading import Condition, Event, Lock, Thread, current_thread
from time import monotonic

import numpy as np

from backend.models.grounding_dino.detector import InferenceResult
from backend.services.motion_tracking import HISTORY_LIMIT, MotionFrame, TrackManager, TrackingView
from backend.services.query_processor import SearchQuery, phrase_key, prepare_query
from backend.utils.image_utils import bgr_to_rgb


@dataclass(frozen=True)
class Frame:
    sequence: int
    captured_at: float
    bgr: np.ndarray


@dataclass(frozen=True)
class SearchState:
    generation: int
    changed_at: float
    query: SearchQuery | None
    box_threshold: float
    text_threshold: float
    paused: bool = False


@dataclass(frozen=True)
class LiveDetection:
    frame: Frame
    search: SearchState
    completed_at: float
    inference: InferenceResult
    category_counts: dict[str, int]
    update_index: int = 0


@dataclass(frozen=True)
class Telemetry:
    inference_ms: float
    total_ms: float
    tensor_shape_nchw: tuple[int, ...]
    allocated_peak_bytes: int | None
    reserved_peak_bytes: int | None
    verification_ms: float | None = None

    @classmethod
    def from_result(cls, result):
        memory = result.cuda_memory
        return cls(result.timings.inference_ms, result.timings.total_ms,
                   result.tensor_shape_nchw, memory.allocated_peak_bytes if memory else None,
                   memory.reserved_peak_bytes if memory else None, result.verification_ms)


@dataclass(frozen=True)
class LiveView:
    frame: Frame | None
    search: SearchState
    detection: LiveDetection | None
    telemetry: Telemetry | None
    camera_fps: float
    display_fps: float
    inference_fps: float
    detection_age_s: float | None
    inference_busy: bool
    error: str | None
    tracking: TrackingView | None = None
    tracking_fps: float = 0.


class Rate:
    WINDOW_SECONDS = 5

    def __init__(self):
        self.total = 0
        self.recent = deque(maxlen=2048)

    def record(self, now):
        self.total += 1
        self.recent.append(now)

    def per_second(self, now, started_at):
        cutoff = now - self.WINDOW_SECONDS
        while self.recent and self.recent[0] < cutoff:
            self.recent.popleft()
        elapsed = min(now - started_at, self.WINDOW_SECONDS)
        return len(self.recent) / elapsed if elapsed >= .25 else 0.


class WebcamSession:
    """One producer, one inference worker, and a nonblocking preview consumer."""

    def __init__(self, source, detector, *, query=None, min_interval=.5, stale_seconds=1.5,
                 synonyms=False, tracking=False, confirmations=2, strong_score=.65, verifier=None):
        if not isfinite(min_interval) or min_interval < 0:
            raise ValueError("Minimum inference interval must be a finite number >= 0.")
        if not isfinite(stale_seconds) or stale_seconds <= 0:
            raise ValueError("Stale timeout must be a finite number > 0.")
        if not 1 <= confirmations <= 5 or not 0 <= strong_score <= 1:
            raise ValueError("Confirmations must be 1–5 and strong score between 0 and 1.")
        self.source = source
        self.detector = detector
        self.min_interval = min_interval
        self.stale_seconds = stale_seconds
        self.stopped = Event()
        self._condition = Condition()
        self.synonyms = synonyms
        self.verifier = verifier
        self._tracker = TrackManager(confirmations, strong_score, stale_seconds) if tracking else None
        self._tracking_lock = Lock()
        self._tracking_generation = None
        self._tracking_rate = Rate()
        self._history = deque(maxlen=HISTORY_LIMIT)
        query = prepare_query(query, synonyms=synonyms) if query is not None else None
        self._search = SearchState(0, monotonic(), query, detector.config.box_threshold,
                                   detector.config.text_threshold)
        self._frame = self._paused_frame = self._result = self._telemetry = None
        self._infer_busy = False
        self._capture_error = self._inference_error = None
        self._capture_info = {}
        self._capture_rate, self._display_rate, self._infer_rate = Rate(), Rate(), Rate()
        self._counts = Counter()
        self._latency_sum = 0.
        self._latencies = deque(maxlen=512)
        self._peak_allocated = self._peak_reserved = None
        self._threads = ()
        self._started_at = self._ended_at = None
        self._started_utc = None
        self._pending_workers = ()

    def start(self):
        with self._condition:
            if self._started_at is not None or self.stopped.is_set():
                raise RuntimeError("A webcam session can only be started once.")
            self._started_at = monotonic()
            self._started_utc = datetime.now(timezone.utc).isoformat()
            self._threads = (
                Thread(target=self._capture, name="webcam-capture", daemon=True),
                Thread(target=self._infer, name="webcam-inference", daemon=True),
            )
            for worker in self._threads:
                worker.start()

    def stop(self, timeout=5):
        with self._condition:
            self.stopped.set()
            self._condition.notify_all()
        deadline = monotonic() + timeout
        for worker in self._threads:
            if worker is not current_thread():
                worker.join(max(0, deadline - monotonic()))
        with self._condition:
            self._pending_workers = tuple(worker.name for worker in self._threads if worker.is_alive())
            if self._ended_at is None:
                self._ended_at = monotonic()
            return self._pending_workers

    def _change(self, **changes):
        self._search = replace(self._search, generation=self._search.generation + 1,
                               changed_at=monotonic(), **changes)
        self._result = None
        self._inference_error = None
        self._condition.notify_all()

    def set_query(self, text: str | None):
        query = prepare_query(text, synonyms=self.synonyms) if text is not None else None
        with self._condition:
            self._change(query=query)
            self._counts["query_updates"] += 1

    def adjust_threshold(self, name: str, delta: float):
        if name not in {"box_threshold", "text_threshold"} or not isfinite(delta):
            raise ValueError("Choose a threshold and supply a finite adjustment.")
        with self._condition:
            old = getattr(self._search, name)
            new = round(min(1., max(0., old + delta)), 4)
            if new != old:
                self._change(**{name: new})
                self._counts["threshold_updates"] += 1

    def toggle_pause(self):
        with self._condition:
            paused = not self._search.paused
            self._paused_frame = self._frame if paused else None
            self._change(paused=paused)
            self._counts["pause_toggles"] += 1

    def record_display(self):
        with self._condition:
            self._display_rate.record(monotonic())

    def inference_samples(self, start, end):
        with self._condition:
            return tuple(sample for timestamp, sample in self._latencies if start <= timestamp <= end)

    def view(self) -> LiveView:
        if not self._tracker:
            return self._read_view()[0]
        with self._tracking_lock:
            view, history, now, started = self._read_view()
            if self._tracking_generation != view.search.generation:
                self._tracker.reset()
                self._tracking_generation = view.search.generation
                self._tracking_rate.recent.clear()
            if not history or view.search.paused or view.search.query is None:
                return replace(view, tracking=TrackingView())
            before = self._tracker.updates
            tracks = self._tracker.update(history, view.detection, now)
            with self._condition:
                if view.search.generation != self._search.generation:
                    return replace(self._read_view()[0], tracking=TrackingView())
                if self._tracker.updates > before:
                    self._tracking_rate.record(now)
                return replace(view, tracking=tracks, tracking_fps=self._tracking_rate.per_second(now, started))

    def _read_view(self):
        with self._condition:
            now = monotonic()
            frame = self._paused_frame if self._search.paused else self._frame
            detection = self._result
            age = now - detection.frame.captured_at if detection else None
            if detection and (
                age >= self.stale_seconds or frame is None or frame.bgr.shape != detection.frame.bgr.shape
            ):
                detection = None
            started = self._started_at if self._started_at is not None else now
            view = LiveView(frame, self._search, detection, self._telemetry,
                            self._capture_rate.per_second(now, started),
                            self._display_rate.per_second(now, started),
                            self._infer_rate.per_second(now, started),
                            age, self._infer_busy, self._capture_error or self._inference_error)
            return view, tuple(self._history), now, started

    def summary(self):
        with self._condition:
            now = self._ended_at or monotonic()
            duration = max(0., now - self._started_at) if self._started_at is not None else 0.
            latencies = sorted(sample.inference_ms for _, sample in self._latencies)
            return {
                "started_at": self._started_utc, "duration_s": duration,
                "capture": dict(self._capture_info), "device": str(self.detector.device),
                "model_load_ms": self.detector.model_load_ms,
                "frames_captured": self._capture_rate.total, "frames_displayed": self._display_rate.total,
                "inferences_completed": self._infer_rate.total, "events": dict(self._counts),
                "tracking_updates": self._tracking_rate.total,
                "tracking_history_limit": self._history.maxlen if self._tracker else 0,
                "mean_fps": {"capture": self._capture_rate.total / duration if duration else 0.,
                             "display": self._display_rate.total / duration if duration else 0.,
                             "inference": self._infer_rate.total / duration if duration else 0.},
                "latency_ms": {
                    "forward_mean": self._latency_sum / self._infer_rate.total if self._infer_rate.total else None,
                    "forward_p95_recent": latencies[(95 * len(latencies) + 99) // 100 - 1] if latencies else None,
                    "sample_count_recent": len(latencies),
                },
                "peak_cuda_allocated_bytes": self._peak_allocated, "peak_cuda_reserved_bytes": self._peak_reserved,
                "latest_telemetry": asdict(self._telemetry) if self._telemetry else None,
                "capture_error": self._capture_error, "inference_error": self._inference_error,
                "workers_pending_shutdown": self._pending_workers,
                "search": asdict(self._search),
            }

    def _capture(self):
        try:
            with self.source as source:
                with self._condition:
                    self._capture_info = source.describe()
                while not self.stopped.is_set():
                    bgr = source.read(self.stopped)
                    if bgr is None or self.stopped.is_set():
                        break
                    now = monotonic()
                    bgr.setflags(write=False)
                    frame = Frame(self._capture_rate.total + 1, now, bgr)
                    motion = MotionFrame.from_frame(frame) if self._tracker else None
                    with self._condition:
                        self._capture_rate.record(now)
                        self._frame = frame
                        if motion is not None:
                            self._history.append(motion)
                        self._capture_info["actual_size_wh"] = (bgr.shape[1], bgr.shape[0])
                        self._condition.notify_all()
        except Exception as error:
            with self._condition:
                self._capture_error = str(error)
        finally:
            with self._condition:
                self.stopped.set()
                self._condition.notify_all()

    def _infer(self):
        previous_frame = 0
        blocked_generation = None
        next_start = 0.
        while not self.stopped.is_set():
            with self._condition:
                if self.stopped.is_set():
                    return
                state = self._search
                frame = self._frame
                now = monotonic()
                ready = (state.query is not None and not state.paused and state.generation != blocked_generation
                         and frame is not None and frame.sequence > previous_frame
                         and frame.captured_at >= state.changed_at)
                if not ready or now < next_start:
                    self._condition.wait(timeout=next_start - now if ready else None)
                    continue
                previous_frame = frame.sequence
                next_start = now + self.min_interval
                self._infer_busy = True
                self._counts["inferences_started"] += 1
            try:
                image = bgr_to_rgb(frame.bgr)
                inference = self.detector.detect(image, state.query, thresholds=(state.box_threshold, state.text_threshold))
                if self.verifier is not None:
                    inference = self.verifier.verify(image, state.query, inference)
                completed = monotonic()
                telemetry = Telemetry.from_result(inference)
                counts = dict(Counter(phrase_key(item.label) for item in inference.detections
                                      if item.verification is None or item.verification.status != "rejected"))
                with self._condition:
                    self._record_inference(completed, telemetry)
                    if self.stopped.is_set() or state.generation != self._search.generation:
                        self._counts["discarded_outdated"] += 1
                    elif completed - frame.captured_at >= self.stale_seconds:
                        self._counts["discarded_stale"] += 1
                    else:
                        self._result = LiveDetection(frame, state, completed, inference, counts, self._infer_rate.total)
                        self._counts["published_results"] += 1
            except Exception as error:
                with self._condition:
                    blocked_generation = state.generation
                    self._counts["inference_failures"] += 1
                    if state.generation == self._search.generation:
                        self._inference_error = str(error)
            finally:
                with self._condition:
                    self._infer_busy = False

    def _record_inference(self, completed, telemetry):
        self._infer_rate.record(completed)
        self._telemetry = telemetry
        self._latency_sum += telemetry.inference_ms
        self._latencies.append((completed, telemetry))
        if telemetry.allocated_peak_bytes is not None:
            self._peak_allocated = max(self._peak_allocated or 0, telemetry.allocated_peak_bytes)
            self._peak_reserved = max(self._peak_reserved or 0, telemetry.reserved_peak_bytes)
