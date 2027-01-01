"""Keep both ARKit methods switchable on a paused frame using one reference take."""

from dataclasses import dataclass

import numpy as np

from ..tracking import LandmarkTracker, RestCoefficients
from ..tracking.calibration import calibrated_observations, landmark_profiles
from ..tracking.channels import TONGUE


@dataclass
class Calibration:
    rest_a: RestCoefficients
    rest_b: dict[tuple[bool, bool], RestCoefficients]
    fitters: dict[bool, LandmarkTracker]
    legacy: "Calibration | None" = None

    def profile(self, revised):
        return self if revised or self.legacy is None else self.legacy


def build_calibration(rig, landmarks, samples, hw, dt):
    obs = calibrated_observations(rig, landmarks, samples, hw, dt)
    if obs is None:
        return None
    weights = np.array([row[2] for row in samples])
    rest_a = RestCoefficients(weights)

    def profile(revised):
        fitters, rest_b = landmark_profiles(
            rig, obs, weights[:, TONGUE], shapes=(False, True), revised=revised
        )
        return Calibration(rest_a, rest_b, fitters)

    current = profile(True)
    current.legacy = profile(False)
    return current
