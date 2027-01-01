"""Neutral sampling and B calibration shared by the SDK and the comparison viewer."""

import numpy as np

from .basis import LandmarkBasis
from .geometry import Observations
from .landmark import LandmarkTracker
from .neutral import RestCoefficients


class NeutralWindow:
    """Collect a contiguous frontal segment. Never retain input images."""

    def __init__(self):
        self.samples = []
        self.target = 15

    def add(self, xy, rotation, dt, values):
        """values can be a 52-vector (A) or just the classifier output (B)."""
        matrix = rotation.as_matrix()
        if abs(matrix[0, 0]) > 0.47 or abs(matrix[2, 1]) > 0.52:
            self.samples.clear()
            return False
        if not self.samples:
            self.target = int(np.clip(round(0.50 / dt), 8, 20))
        self.samples.append((xy.copy(), rotation.as_quat(), np.copy(values)))
        return len(self.samples) >= self.target


def calibrated_observations(rig, landmarks, samples, hw, dt):
    """Use exactly the collected frames for identity, then restore actual timing."""
    points, quats, _ = map(np.asarray, zip(*samples, strict=True))
    window_fps = 2.0 * len(samples)
    if isinstance(rig, LandmarkBasis):
        obs = Observations.from_basis(rig, points, quats, hw, window_fps)
    else:
        obs = Observations(rig.steps, rig.sections, rig.ids, landmarks, points, quats, hw, window_fps)
    if not np.isfinite(obs.identity).all() or not obs.valid_camera:
        return None
    obs.fps = 1 / dt
    return obs


def landmark_profiles(rig, obs, tongue, *, shapes, revised, subtract=True, refine=True):
    """Construct the requested B solvers and independent rest references.

    The SDK needs one shape mode. The interactive viewer prepares both to allow
    switching on a paused frame. Never feed output-space offsets into the solve.
    """
    fitters = {
        shape: LandmarkTracker(obs, rig.steps, correct_shape=shape, revised=revised) for shape in shapes
    }
    rest = {}
    if not subtract:
        return fitters, rest
    first = {}
    for shape, fitter in fitters.items():
        fitter.tongue = tongue
        first[shape] = fitter.run()[0]
        rest[shape, False] = RestCoefficients(first[shape])
    if refine:
        # A UE request reuses one shared buffer. Copy each result immediately.
        predicted = np.empty((len(shapes), len(tongue), *rig.steps.shape[1:]), dtype=np.float32)
        for i in range(len(tongue)):
            if len(shapes) == 1:
                predicted[0, i] = rig.feedback(first[shapes[0]][i])
            else:
                predicted[:, i] = rig.evaluate_pair(*(first[shape][i] for shape in shapes))
        for slot, shape in enumerate(shapes):
            refined = fitters[shape].run(predicted[slot], first[shape])[0]
            rest[shape, True] = RestCoefficients(refined)
    return fitters, rest
