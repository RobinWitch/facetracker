"""Paced file playback and latest-frame capture for the comparison window."""

import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Sample:
    index: int
    generation: int
    read_at: float
    fps: float
    image: np.ndarray


class FrameSource:
    """Publish the latest frame; the UI never queues old camera frames."""

    def __init__(self, video, camera, stop):
        self.video, self.camera, self.stop = video, camera, stop
        self.condition = threading.Condition()
        self.latest = self.first_at = self.last_at = None
        self.nominal_fps = 30.0
        self.info = {}
        self.state, self.count = "camera", 0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def open(self, backend):
        if self.video:
            return cv2.VideoCapture(str(self.video), cv2.CAP_FFMPEG)
        cap = cv2.VideoCapture(self.camera, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            # DirectShow renegotiates the pixel format when the resolution changes.
            if backend == cv2.CAP_DSHOW:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        return cap

    def publish_state(self, state):
        with self.condition:
            self.state = state
            self.condition.notify_all()

    def run(self):
        generation = 0
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF)
        try:
            while not self.stop.is_set():
                cap = self.open(backends[generation % len(backends)])
                generation += 1
                read_count = 0
                try:
                    if cap.isOpened():
                        self.nominal_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                        if not np.isfinite(self.nominal_fps) or self.nominal_fps < 1:
                            self.nominal_fps = 30.0
                        stamps = deque(maxlen=31)
                        origin = time.perf_counter()
                        while not self.stop.is_set():
                            if self.video and self.stop.wait(
                                max(0.0, origin + read_count / self.nominal_fps - time.perf_counter())
                            ):
                                return
                            ok, image = cap.read()
                            now = time.perf_counter()
                            if not ok or image is None:
                                break
                            if read_count == 0:
                                h, w = image.shape[:2]
                                self.info = dict(
                                    backend=cap.getBackendName(),
                                    size=[w, h],
                                    nominal_fps=self.nominal_fps,
                                )
                            stamps.append(now)
                            rate = self.nominal_fps
                            if len(stamps) > 1 and now > stamps[0]:
                                rate = (len(stamps) - 1) / (now - stamps[0])
                            read_count += 1
                            with self.condition:
                                self.count += 1
                                self.first_at = self.first_at if self.first_at is not None else now
                                self.last_at = now
                                self.latest = Sample(self.count, generation, now, rate, image)
                                self.state = "open"
                                self.condition.notify_all()
                finally:
                    cap.release()
                if self.video:
                    self.publish_state("finished" if read_count else "error")
                    return
                self.publish_state("retrying")
                self.stop.wait(0.5)
        except Exception:
            self.publish_state("error")
            raise

    def next(self, index):
        with self.condition:
            self.condition.wait_for(
                lambda: (
                    self.count != index or self.state in ("finished", "error") or self.stop.is_set()
                ),
                0.15,
            )
            return self.state, self.latest if self.count != index else None
