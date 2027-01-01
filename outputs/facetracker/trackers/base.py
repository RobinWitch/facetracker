"""Lifecycle and image validation common to MetaHuman and ARKit 52."""

import math
from abc import ABC, abstractmethod
from contextlib import ExitStack
from pathlib import Path
from typing import Self

import numpy as np

from ..epic import tracker_session
from ..settings import REPO
from .frame import Format, Method, State, TrackerFrame


class ImageTracker(ABC):
    """One context per source. Call step in time order from a single thread."""

    format: Format
    method: Method | None = None

    def __init__(self, *, repo: Path | str = REPO):
        self.repo = Path(repo).expanduser().resolve()
        self.state: State = "closed"
        self.names: tuple[str, ...] = ()
        self._resources: ExitStack | None = None

    def __enter__(self) -> Self:
        if self._resources is not None:
            raise RuntimeError("This tracker is already open")
        with ExitStack() as resources:
            self._solver, self._model, detector = resources.enter_context(
                tracker_session(self.repo, arkit=self.format == "arkit52")
            )
            self._start(resources, detector)
            self._resources = resources.pop_all()
        self._hw = None
        self.state = "ready"
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Release UE before the model. Calling close twice is safe."""
        if self._resources is not None:
            resources, self._resources = self._resources, None
            self.state = "closed"
            try:
                resources.close()
            finally:
                self._model = self._solver = None
                self._clear(keep_neutral=False)

    def reset(self):
        """Start a different performer or take, discarding neutral and motion history."""
        self._check_open()
        self._model.reset()
        self._clear(keep_neutral=False)
        self._hw = None
        self.state = "ready"

    def _check_open(self):
        if self._resources is None:
            raise RuntimeError("Open the tracker using a with statement before calling step or reset")

    def step(self, bgr: np.ndarray, *, dt: float = 1 / 30) -> TrackerFrame | None:
        """Process one uint8 BGR frame. dt is the interval in seconds.

        None means that no output is available. Check state to distinguish
        neutral collection ('calibrating') from a tracking failure ('lost').
        """
        self._check_open()
        if (
            not isinstance(bgr, np.ndarray)
            or bgr.dtype != np.uint8
            or bgr.ndim != 3
            or bgr.shape[2] != 3
            or not bgr.size
        ):
            raise ValueError("Expected a nonempty H x W x 3 uint8 BGR image")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive finite interval in seconds")
        if self._hw is not None and self._hw != bgr.shape[:2]:
            self.reset()
        self._hw = bgr.shape[:2]
        image = np.ascontiguousarray(bgr)
        face = self._observe(image, dt)
        if face is None:
            return self._lost()
        self.state = "tracking"
        values = self._weights(face, image, dt)
        if values is None:
            if self.state == "calibrating":
                return None
            return self._lost()
        if values.shape != (len(self.names),) or not np.isfinite(values).all():
            return self._lost()
        return TrackerFrame(
            self.format,
            self.method,
            self.names,
            values.copy(),
            face.position.copy(),
            face.rotation.as_quat(),
            float(face.score),
        )

    def _lost(self) -> None:
        self._model.reset()
        self._clear(keep_neutral=True)
        self.state = "lost"

    def _observe(self, image, dt):
        return self._model.step(image, dt=dt)

    def _clear(self, *, keep_neutral: bool):
        """Subclasses may retain completed calibration through brief tracking gaps."""
        return None

    @abstractmethod
    def _start(self, resources, detector):
        """Bind names and allocate any additional resources once per stream."""

    @abstractmethod
    def _weights(self, face, image, dt) -> np.ndarray | None:
        """Return native-order channels or wait for the next valid observation."""
