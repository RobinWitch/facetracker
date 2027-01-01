"""Named frame data shared by the solver, drawing thread and manual recorder."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..tracking import CurveEstimate
from .calibration import Calibration
from .options import LiveOptions


@dataclass(slots=True)
class FaceSample:
    """Stable observations and history *before* this frame, for a paused redraw."""

    points: np.ndarray
    rotation: np.ndarray
    raw: np.ndarray
    curve: CurveEstimate
    hw: tuple[int, int]
    dt: float
    calibration: Calibration | None
    history: tuple
    confidence: float
    position: np.ndarray
    tongue_score: float

    @property
    def a(self):
        return self.curve.inverse

    def raw_a(self, revised):
        return self.curve.weights(revised=revised)


class FrameCurves(NamedTuple):
    a: np.ndarray
    b_first: np.ndarray | None
    b_raw: np.ndarray | None
    b: np.ndarray


class SolvedFrame(NamedTuple):
    points: np.ndarray
    rotation: np.ndarray
    vertices: np.ndarray
    gauges: np.ndarray
    sample: FaceSample
    curves: FrameCurves


class PreviewPacket(NamedTuple):
    source: object
    state: str
    frame: SolvedFrame | None
    options: LiveOptions
    fit_ms: float
    progress: float
