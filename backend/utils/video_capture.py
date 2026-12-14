from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import sys
from threading import Event
from time import perf_counter

import cv2


BACKENDS = {"any": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}


@dataclass(frozen=True)
class CameraSettings:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    backend: str = "auto"

    def __post_init__(self):
        if self.index < 0 or self.width < 1 or self.height < 1 or not 1 <= self.fps <= 240:
            raise ValueError("Camera index must be nonnegative, dimensions positive, and FPS between 1 and 240.")
        if self.backend not in {"auto", *BACKENDS}:
            raise ValueError("Camera backend must be auto, any, dshow, or msmf.")


class CameraSource:
    def __init__(self, settings: CameraSettings):
        self.settings = settings
        self.capture = None

    def __enter__(self):
        settings = self.settings
        names = ("dshow", "msmf") if settings.backend == "auto" and sys.platform == "win32" else (
            ("any",) if settings.backend == "auto" else (settings.backend,)
        )
        for name in names:
            capture = cv2.VideoCapture(settings.index, BACKENDS[name])
            if capture.isOpened():
                self.capture = capture
                break
            capture.release()
        if self.capture is None:
            raise OSError(f"Could not open camera {settings.index} using {', '.join(names)}. "
                          "Check the selected index, Windows camera privacy settings, and other apps using it.")
        try:
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, settings.width),
                                (cv2.CAP_PROP_FRAME_HEIGHT, settings.height),
                                (cv2.CAP_PROP_FPS, settings.fps), (cv2.CAP_PROP_BUFFERSIZE, 1)):
                self.capture.set(prop, value)
        except Exception:
            self.capture.release()
            raise
        return self

    def __exit__(self, *_):
        self.capture.release()

    def describe(self):
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        return {"source": "physical_camera", "index": self.settings.index,
                "backend": self.capture.getBackendName(),
                "requested_size_wh": (self.settings.width, self.settings.height),
                "requested_fps": self.settings.fps,
                "driver_reported_fps": fps if isfinite(fps) and fps > 0 else None}

    def read(self, stopped: Event):
        for _ in range(12):
            if stopped.is_set():
                return None
            ok, frame = self.capture.read()
            if ok and frame is not None and frame.size:
                if frame.ndim == 2:
                    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                if frame.ndim == 3 and frame.shape[2] == 4:
                    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                return frame
            stopped.wait(.05)
        raise OSError(f"Camera {self.settings.index} stopped delivering frames.")


class ReplaySource:
    """Paced local file decoding for the webcam benchmark."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        if not self.path.is_file():
            raise OSError(f"Benchmark video does not exist: {self.path}")
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            self.capture.release()
            raise OSError(f"OpenCV could not open benchmark video: {self.path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not 0 < self.fps <= 240:
            self.capture.release()
            raise OSError(f"Video has an invalid frame rate: {self.path}")
        self.next_read = perf_counter()
        return self

    def __exit__(self, *_):
        self.capture.release()

    def describe(self):
        return {"source": "paced_file_replay", "path": str(self.path.resolve()),
                "backend": self.capture.getBackendName(), "encoded_fps": self.fps}

    def read(self, stopped: Event):
        if stopped.wait(max(0., self.next_read - perf_counter())):
            return None
        started = perf_counter()
        ok, frame = self.capture.read()
        if not ok:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
        if not ok or frame is None:
            raise OSError(f"Video cannot be decoded: {self.path}")
        self.next_read = started + 1 / self.fps
        return frame
