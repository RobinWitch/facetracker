"""One Epic observation per live frame, two ARKit solvers and one shared UE renderer."""

import numpy as np

from ..tracking import CurveTracker, TongueFilter
from ..tracking.calibration import NeutralWindow
from ..tracking.channels import COUNT, GAUGES, TONGUE, gauge_values, raw_gauges
from .calibration import build_calibration
from .frames import FaceSample, FrameCurves, SolvedFrame
from .options import LiveOptions


class LiveFit:
    def __init__(self, rig, landmarks, model, tongue):
        self.rig, self.landmarks, self.model = rig, landmarks, model
        self.curves = CurveTracker(model.names)
        self.tongue = TongueFilter(tongue) if tongue is not None else None
        self.ind = raw_gauges(model.names)
        self.reset()

    def reset(self):
        self.calibration = None
        self._window = NeutralWindow()
        self.lost()

    def lost(self):
        """Drop temporal state after a discontinuity, preserving completed calibration."""
        self.model.reset()
        if self.tongue:
            self.tongue.reset()
        self.samples.clear()
        self.history = (None, None, None)

    @property
    def samples(self):
        return self._window.samples

    @property
    def target(self):
        return self._window.target

    def calibrate(self, xy, rot, hw, dt, a):
        if not self._window.add(xy, rot, dt, a):
            return False
        self.calibration = build_calibration(self.rig, self.landmarks, self.samples, hw, dt)
        self.samples.clear()
        return self.calibration is not None

    def solve(self, image, dt, options):
        """Advance the image model and temporal filters exactly once."""
        face = self.model.step(image, dt=dt)
        if face is None:
            self.lost()
            return None
        points, raw, rot = self.model.points, face.values, face.rotation
        span = np.linalg.norm(points[894] - points[924])
        if not (span > 12 and np.isfinite(points).all() and np.isfinite(raw).all()):
            self.lost()
            return None
        tongue = self.tongue.step(image, points, span, dt) if self.tongue else None
        curve = self.curves.estimate(raw, tongue=tongue)
        hw = image.shape[:2]
        if self.calibration is None:
            self.calibrate(points, rot, hw, dt, curve.inverse)
        sample = FaceSample(
            points=points.copy(),
            rotation=rot.as_matrix(),
            raw=raw.copy(),
            curve=curve,
            hw=hw,
            dt=dt,
            calibration=self.calibration,
            history=self.history,
            confidence=float(getattr(face, "score", np.nan)),
            position=np.array(getattr(face, "position", [np.nan] * 3), copy=True),
            tongue_score=self.tongue.score if self.tongue else np.nan,
        )
        return self.render(sample, options, advance=True)

    def _fit_b(self, sample, profile, options, advance):
        shape = options.b_shape
        key = (shape, options.revised)
        previous, first, refined = sample.history
        # A change of shape or algorithm invalidates the motion prior. Output-only
        # switches (including B rest subtraction) never feed back into the fit.
        history = (first, refined) if previous == key else (None, None)
        result = profile.fitters[shape].step(
            sample.points,
            sample.rotation,
            sample.hw,
            1 / sample.dt,
            tongue=sample.a[TONGUE],
            history=history,
            feedback=self.rig.feedback if options.refine else None,
        )
        if advance:
            if result is None:
                self.lost()
            else:
                self.history = (key, *result.history())
        return result

    def render(self, sample: FaceSample, options: LiveOptions, advance=False) -> SolvedFrame | None:
        """Re-evaluate display options with no state change during pause."""
        raw_a = sample.raw_a(options.revised)
        adjusted = raw_a
        b = np.zeros(COUNT)
        first = uncentered = None
        if sample.calibration is not None:
            profile = sample.calibration.profile(options.revised)
            solved = self._fit_b(sample, profile, options, advance)
            if solved is None:
                return None
            first, uncentered = solved.first, solved.weights
            b = uncentered
            if options.b_subtract:
                b = profile.rest_b[options.b_shape, options.refine].apply(uncentered)
            if options.a_subtract:
                mode = "rescale" if options.mode == "rescale" else "subtract"
                adjusted = sample.curve.weights(revised=options.revised, rest=profile.rest_a, mode=mode)
        elif options.a_subtract:
            adjusted = np.zeros(COUNT)
        if options.compare_a:
            verts = self.rig.evaluate_comparison(raw_a, adjusted, b)
            reference = raw_a[GAUGES]
        else:
            verts = self.rig.evaluate(sample.raw, adjusted, b)
            reference = sample.raw[self.ind]
        gauges = gauge_values(np.vstack([reference, adjusted[GAUGES], b[GAUGES]]))
        # UE shares one memory buffer. The display must own a copy of this pose.
        return SolvedFrame(
            sample.points,
            sample.rotation,
            verts.copy(),
            gauges,
            sample,
            FrameCurves(adjusted, first, uncentered, b),
        )
