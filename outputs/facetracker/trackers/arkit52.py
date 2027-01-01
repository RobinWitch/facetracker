"""ARKit 52 output from either MetaHuman raw controls or image landmarks."""

from pathlib import Path

import numpy as np

from ..epic import landmark_step
from ..settings import ENGINE, LANDMARKS, REPO
from ..tracking import OUTPUT_KEYS, CurveTracker, RestCoefficients, TongueFilter
from ..tracking.calibration import NeutralWindow, calibrated_observations, landmark_profiles
from .base import ImageTracker
from .frame import Method


class ARKit52Tracker(ImageTracker):
    """BGR → 52 named coefficients and a separate head pose.

    method="curve" (A) inverts the MetaHuman projector and needs no UE process.
    method="landmark" (B) reads points and head pose, then fits a UE rig basis.
    B always collects a frontal reference. A does so only for neutral subtraction.
    """

    format = "arkit52"

    def __init__(
        self,
        *,
        method: Method,
        repo: Path | str = REPO,
        engine: Path | str = ENGINE,
        subtract_neutral: bool = False,
        correct_shape: bool = True,
        refine: bool = True,
        revised: bool = True,
    ):
        super().__init__(repo=repo)
        if method not in ("curve", "landmark"):
            raise ValueError("method must be 'curve' or 'landmark'")
        if method == "curve" and (not correct_shape or not refine):
            raise ValueError("correct_shape and refine apply to method='landmark' only")
        self.method = method
        self.engine = Path(engine).expanduser().resolve()
        self.subtract_neutral = subtract_neutral
        self.correct_shape = correct_shape
        self.refine = refine
        self.revised = revised
        self.names = OUTPUT_KEYS

    def _start(self, resources, detector):
        resources.callback(self._release)
        self._tongue = TongueFilter(detector) if detector is not None else None
        if self.method == "curve":
            self._curve = CurveTracker(self._model.names)
        else:
            if self._model.gpu is None:
                raise RuntimeError(
                    "ARKit landmark tracking requires EpicMonoLive's GPU landmark backend"
                )
            from ..ue.live_rig import LiveRig

            # The protocol includes a raw-name header. B sends only ARKit weights.
            self._rig = resources.enter_context(LiveRig(self.engine, self._model.names))
        self._window = NeutralWindow()
        self._clear(keep_neutral=False)

    def _release(self):
        self._rig = self._tongue = None

    def _clear(self, *, keep_neutral):
        if self._tongue is not None:
            self._tongue.reset()
        self._window.samples.clear()
        self._history = (None, None)
        if not keep_neutral:
            self._rest = self._fitter = None

    def _observe(self, image, dt):
        if self.method == "curve":
            return super()._observe(image, dt)
        return landmark_step(self._solver, self._model, image)

    def _weights(self, face, image, dt):
        points = self._model.points
        span = np.linalg.norm(points[894] - points[924])
        if span <= 12 or not np.isfinite(points).all():
            return None
        tongue = self._tongue.step(image, points, span, dt) if self._tongue else None
        if self.method == "curve":
            return self._from_curves(face, points, dt, tongue)
        return self._from_landmarks(face, points, image.shape[:2], dt, tongue or 0.0)

    def _from_curves(self, face, points, dt, tongue):
        estimate = self._curve.estimate(face.values, tongue=tongue)
        if self.subtract_neutral and self._rest is None:
            if not self._window.add(points, face.rotation, dt, estimate.inverse):
                self.state = "calibrating"
                return None
            self._rest = RestCoefficients([row[2] for row in self._window.samples])
            self._window.samples.clear()
        return estimate.weights(revised=self.revised, rest=self._rest)

    def _from_landmarks(self, face, points, hw, dt, tongue):
        if self._fitter is None:
            if not self._window.add(points, face.rotation, dt, tongue):
                self.state = "calibrating"
                return None
            samples = self._window.samples
            obs = calibrated_observations(self._rig, self.engine / LANDMARKS, samples, hw, dt)
            if obs is None:
                return None
            fitters, rest = landmark_profiles(
                self._rig,
                obs,
                np.asarray([row[2] for row in samples]),
                shapes=(self.correct_shape,),
                revised=self.revised,
                subtract=self.subtract_neutral,
                refine=self.refine,
            )
            self._fitter = fitters[self.correct_shape]
            self._rest = rest.get((self.correct_shape, self.refine))
            samples.clear()

        result = self._fitter.step(
            points,
            face.rotation.as_matrix(),
            hw,
            1 / dt,
            tongue=tongue,
            history=self._history,
            feedback=self._rig.feedback if self.refine else None,
        )
        if result is None:
            return None
        self._history = result.history()
        return self._rest.apply(result.weights) if self._rest is not None else result.weights
