"""B. Solve ARKit directly from tracked points and UE mesh derivatives.

The fit sees no MetaHuman curve estimates. Coordinates in the solver are
head-local centimeters. A first pass linearizes at the neutral mesh. The
optional second pass linearizes at the UE mesh driven by the first pass.
"""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
from scipy.optimize import nnls

from .basis import pose_derivatives
from .channels import (
    BLINK,
    CLOSE,
    COUNT,
    GAZE,
    JAW,
    LATERAL_LIPS,
    OUTPUT_KEYS,
    PUCKER,
    TONGUE,
    UP,
    WIDE,
)
from .geometry import EYE_SPAN_CM, Observations
from .lips import contact_weight, ramp
from .motion import LandmarkMotion

# Inverse prior scales. Left and right controls share the same coefficient.
# Materialize in the exact PA order once, outside the per-frame solve.
_PRIOR_SCALE = {
    "eyeBlink": 0.38,
    "eyeLookDown": 0.90,
    "eyeLookIn": 0.75,
    "eyeLookOut": 0.75,
    "eyeLookUp": 0.88,
    "eyeSquint": 0.97,
    "eyeWide": 0.68,
    "jawForward": 1.80,
    "jaw": 1.18,
    "jawOpen": 0.55,
    "mouthClose": 0.89,
    "mouthFunnel": 1.18,
    "mouthPucker": 1.12,
    "mouth": 1.28,
    "mouthSmile": 0.70,
    "mouthFrown": 0.97,
    "mouthDimple": 1.16,
    "mouthStretch": 1.14,
    "mouthRollLower": 1.30,
    "mouthRollUpper": 1.30,
    "mouthShrugLower": 1.02,
    "mouthShrugUpper": 1.02,
    "mouthPress": 1.28,
    "mouthLowerDown": 0.82,
    "mouthUpperUp": 0.95,
    "browDown": 0.61,
    "browInnerUp": 0.75,
    "browOuterUp": 0.84,
    "cheekPuff": 1.85,
    "cheekSquint": 0.91,
    "noseSneer": 1.28,
    "tongueOut": 2.0,
}
REGULARIZATION = (
    np.array([_PRIOR_SCALE[key.removesuffix("Left").removesuffix("Right")] for key in OUTPUT_KEYS])
    * 1.08
)

# The last channel, tongueOut, comes from the separate image classifier.
SOLVED = TONGUE
DIAGONAL = np.eye(SOLVED)
JAW_PAIR = [JAW, CLOSE]
EYE_BASES = (924, 894)
LIP_PAIRS = tuple((1047 + 9 * j, 1172 - 9 * j) for j in (-2, -1, 1, 2))


def to_native(x):
    """Convert free and sealed jaw travel to jawOpen and mouthClose."""
    result = x.copy()
    result[..., JAW] = np.minimum(1, x[..., JAW] + x[..., CLOSE])
    result[..., CLOSE] = np.minimum(result[..., JAW], x[..., CLOSE])
    return result


def decode(weights):
    """Return solver coordinates for the next frame or feedback iteration."""
    result = weights.copy()
    result[..., JAW] = np.maximum(0, weights[..., JAW] - weights[..., CLOSE])
    return result


def paired_rows(ids):
    """Map upper/lower lip and lid pairs into the fitting rows only."""
    row = {int(key): i for i, key in enumerate(ids)}
    seam = [(1047 + 9 * j, 1172 - 9 * j, 1.65) for j in (-4, -2, -1, 1, 2, 4)]
    lids = [(base + j, base + 30 - j, 1.10) for base in (894, 924) for j in (3, 6, 9, 12)]
    return [(row[a], row[b], weight) for a, b, weight in seam + lids if a in row and b in row]


@dataclass(frozen=True, slots=True)
class LandmarkFrame:
    first: np.ndarray
    refined: np.ndarray | None = None

    @property
    def weights(self):
        return self.first if self.refined is None else self.refined

    def history(self):
        """Only uncentered estimates belong in the solver's temporal prior."""
        return decode(self.first), None if self.refined is None else decode(self.refined)


class LandmarkTracker:
    """Reuse calibration and a local rig basis for a batch or for a stream."""

    def __init__(self, obs: Observations, steps, correct_shape=True, revised=True):
        self.o = obs
        self.identity = obs.identity if correct_shape else np.zeros_like(obs.identity)
        self.fit_rows = np.flatnonzero(obs.fit)
        self.derivatives = pose_derivatives(steps, obs.idx[self.fit_rows])
        self.row_weights = obs.weights[self.fit_rows]
        group = obs.group[self.fit_rows]
        self.lower_face = np.isin(group, ["lip", "corner", "seam", "chin"])
        self.lips = np.isin(group, ["lip", "seam"])
        self.brow_rows = np.flatnonzero(group == "brow")
        self.irises = np.flatnonzero(group == "iris")[::-1]  # Left, right.
        self.pairs = paired_rows(obs.obs[self.fit_rows])
        upper, lower, scales = zip(*self.pairs, strict=True)
        self.upper = np.asarray(upper)
        self.lower = np.asarray(lower)
        self.pair_scales = np.asarray(scales)[:, None, None]
        self.index = {int(k): i for i, k in enumerate(obs.obs)}
        self.tongue = np.zeros(len(obs.y))
        self.eye_normal = {}
        self.motion = LandmarkMotion(obs, self.index, self.identity) if revised else None
        if not correct_shape:
            # With identity correction off, use the neutral rig for the eye height.
            self._gaps(obs.project(obs.neutral))
        self._measure()

    def _gaps(self, points=None):
        obs = self.o
        if points is None:
            points = obs.y

        def gap(a, b):
            vector = points[:, self.index[a]] - points[:, self.index[b]]
            return np.linalg.norm(vector, axis=1) * EYE_SPAN_CM / obs.span

        self.aperture = np.mean([gap(a, b) for a, b in LIP_PAIRS], axis=0)
        blinks, openness = [], []
        for base in EYE_BASES:
            height = np.mean([gap(base + j, base + 30 - j) for j in (6, 8, 9)], axis=0)
            if base not in self.eye_normal:
                self.eye_normal[base] = np.clip(np.median(height[: obs.ncal]), 0.55, 1.15)
            ratio = height / self.eye_normal[base]
            openness.append(ratio)
            relative = np.clip(0.81 * (1 - ratio) - 0.03, 0, 0.80)
            # The tracker retains a small gap at full closure.
            blinks.append(
                np.minimum(0.81, relative + 0.24 * np.clip((relative - 0.22) / 0.29, 0.0, 1.0))
            )
        self.blinks = np.stack(blinks, axis=1)
        self.openness = np.stack(openness, axis=1)

    def _measure(self):
        self._gaps()
        if self.motion is not None:
            self.motion.measure(self.o, self.eye_normal, self.openness)

    def observe(self, xy, rotation, hw, fps, tongue=0.0):
        """Update a single view without rebuilding correspondence or the basis."""
        self.o.update(xy, rotation, hw, fps)
        self.tongue = np.array([tongue])
        self._measure()

    def step(
        self,
        xy,
        rotation,
        hw,
        fps,
        *,
        tongue=0.0,
        history=(None, None),
        feedback: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> LandmarkFrame | None:
        """Fit one view. A feedback callback maps ARKit weights to [vertices, 3].

        Retain the returned frame's history() for a live step. For paused
        redraws simply pass the same incoming history again.
        """
        self.observe(xy, rotation, hw, fps, tongue)
        if not self.o.valid_camera:
            return None
        first = self.run(history0=history[0])[0][0]
        if feedback is None:
            return LandmarkFrame(first)
        predicted = feedback(first)
        refined = self.run(predicted[None], first[None], history[1])[0][0]
        return LandmarkFrame(first, refined)

    def _image_system(self, row, jacobian, residual, estimate, occlusion, refine):
        """Weighted pixel residuals, including relative lip and eyelid distances."""
        slope = self.derivatives[0]
        if refine:
            mix = np.clip((estimate - 0.3) / 0.5, 0, 1)[:, None, None]
            slope = slope * (1 - mix) + self.derivatives[1] * mix
        # Jacobian of the projection times the finite-difference UE pose columns.
        jac = jacobian @ slope.transpose(1, 2, 0)
        system = np.concatenate((jac, residual[:, :, None]), axis=-1) * (EYE_SPAN_CM / self.o.span[row])
        if refine:
            system[:, :, -1] += system[:, :, :-1] @ estimate
        if self.motion is not None:
            system[self.brow_rows, :, -1] -= self.motion.brow_relief[row] * self.motion.down[row]
        pairs = (system[self.upper] - system[self.lower]) * self.pair_scales
        system[self.irises] *= (1.0 - 0.90 * occlusion)[:, None, None]
        # Keep aperture and chin motion while suppressing common translation.
        system[self.lower_face] -= 0.74 * system[self.lips].mean(0)
        width = COUNT + 1
        return np.vstack(
            [(system * self.row_weights[:, :, None]).reshape(-1, width), pairs.reshape(-1, width)]
        )

    def _priors(self, row, occlusion, history):
        """Return regularization, expression priors, targets and contact confidence."""
        prior, target = np.zeros(COUNT), np.zeros(COUNT)
        prior[BLINK] = 3.1 + 4.0 * occlusion
        prior[WIDE] = 1.0 + 6.0 * occlusion
        prior[UP] = 2.0 * occlusion
        target[BLINK] = self.blinks[row]
        closure = np.clip(1.0 - self.aperture[row] / 0.34, 0.0, 1.0)
        prior[JAW] = 2.1 + 8.0 * closure
        target[JAW] = np.clip((self.aperture[row] - 0.045) / 3.35, 0.0, 0.8)
        prior[CLOSE] = 3.3 + 5.0 * closure
        motion = self.motion
        if motion is None:
            return REGULARIZATION, prior, target, 0.0

        shut = ramp(self.blinks[row], 0.40, 0.65)
        prior[BLINK] += 2.5 * shut
        target[BLINK] += 0.09 * shut
        # During a blink the iris direction follows the decaying last known gaze.
        target[GAZE] = motion.direction(row, occlusion, history, 1.0 / self.o.fps)
        prior[GAZE] = 0.6 + 12.0 * motion.confidence[row] + np.repeat(24.0 * occlusion, 4)
        # The chin can descend while lips stay closed. Prefer pucker to opposite
        # translations of the mouth when the two corners move toward each other.
        closed = 1.0 - ramp(self.aperture[row], 0.16, 0.60)
        prior[CLOSE] += (1.5 - prior[CLOSE]) * closed * motion.sealed_drop[row]
        target[CLOSE] = 0.34 * closed * motion.sealed_drop[row]
        reg = REGULARIZATION.copy()
        reg[LATERAL_LIPS] *= 1.0 + 2.0 * motion.purse[row] * closed
        return reg, prior, target, closed

    def _constrain(self, row, solution, closed):
        weights = np.minimum(np.r_[solution, self.tongue[row]], 1.0)
        jaw = weights[JAW] + weights[CLOSE]
        if jaw > 1:
            weights[JAW_PAIR] /= jaw
        if self.motion is not None and self.motion.purse[row] > 0.0 and weights[CLOSE] > 0.0:
            # The linear columns miss the lip seal / pucker interaction. Limit
            # overlap without changing total jaw travel.
            cap = contact_weight(to_native(weights))
            excess = (
                max(0.0, weights[CLOSE] - cap)
                * ramp(weights[PUCKER], 0.18, 0.45)
                * closed
                * self.motion.purse[row]
            )
            weights[JAW] += excess
            weights[CLOSE] -= excess
        return weights

    def run(self, pred3d=None, prev=None, history0=None):
        """One pass over a batch, returning native [frames, 52] and fit times in ms."""
        o = self.o
        refine = prev is not None
        if (pred3d is None) != (prev is None):
            raise ValueError("Feedback requires both a mesh batch and first-pass coefficients")
        if refine:
            local = pred3d[:, o.idx]
            estimates = decode(prev)
        else:
            local = np.broadcast_to(o.neutral, (len(o.y), len(o.idx), 3))
            estimates = np.zeros((len(o.y), COUNT))
        start = perf_counter_ns()
        jac = o.proj_jac(local + self.identity)[:, self.fit_rows]
        residual = (o.y - o.project(local + self.identity))[:, self.fit_rows]
        overhead = (perf_counter_ns() - start) * 1e-6 / len(local)
        # Avoid acceleration penalties on fast blinks.
        damp = np.ones(COUNT) * 1.05
        damp[[*BLINK, JAW, CLOSE]] = 0.29
        damp *= o.fps / 30.0
        trust = 1.85 if refine else 0.0
        history = history0
        fitted, times = [], []
        for row, estimate in enumerate(estimates):
            start = perf_counter_ns()
            occlusion = np.clip((self.blinks[row] - 0.19) / 0.40, 0.0, 1.0)
            weighted = self._image_system(row, jac[row], residual[row], estimate, occlusion, refine)
            lam2 = damp**2 if history is not None else damp**2 * 0
            if history is None:
                history = np.zeros(COUNT)
            reg, prior, target, closed = self._priors(row, occlusion, history)
            diag = np.sqrt(reg**2 + lam2 + trust**2 + prior**2)
            rhs = (lam2 * history + trust**2 * estimate + prior**2 * target) / diag
            design = np.vstack([weighted[:, :SOLVED], DIAGONAL * diag[:SOLVED]])
            observations = np.r_[weighted[:, -1], rhs[:SOLVED]]
            solution = nnls(design, observations, maxiter=250)[0]
            history = self._constrain(row, solution, closed)
            fitted.append(history)
            times.append((perf_counter_ns() - start) / 1e6 + overhead)
        return to_native(np.array(fitted)), np.array(times)
