"""B only. Derive jaw motion, gaze and iris reliability from calibrated points."""

import numpy as np

from .channels import GAZE
from .geometry import EYE_SPAN_CM
from .lips import ramp


class LandmarkMotion:
    """Measure motion in the current pose relative to the projected neutral shape."""

    def __init__(self, obs, index, identity):
        self.ref = obs.neutral + identity
        # Never include the points reserved for evaluating the fit.
        self.chin = np.flatnonzero(obs.fit & (obs.group == "chin"))
        self.brow = np.flatnonzero(obs.fit & (obs.group == "brow"))
        self.corners = [index[838], index[866]]
        self.eyes = np.array(
            [[index[k] for k in (924, 939, 1477)], [index[k] for k in (894, 909, 1478)]]
        )
        # A tall rest brow makes a moderate descent look like a full frown.
        self.extra_brow = max(0.0, identity[self.brow, 2].mean() - identity[:4, 2].mean())

    @staticmethod
    def _eye_coordinates(pts):
        """Signed iris displacement from the midpoint in units of eye width."""
        outer, inner, iris = np.moveaxis(pts, 2, 0)
        axis = (inner - outer) * np.array([1.0, -1.0])[None, :, None]
        relative = iris - (outer + inner) * 0.5
        width2 = np.maximum(1.0, (axis * axis).sum(axis=2))
        x = (relative * axis).sum(axis=2)
        y = axis[:, :, 0] * relative[:, :, 1] - axis[:, :, 1] * relative[:, :, 0]
        return np.stack((x, y), axis=2) / width2[:, :, None], np.sqrt(width2)

    def measure(self, o, eye_normal, openness):
        neutral = o.project(self.ref)
        span = o.span
        across = (o.y[:, 2] - o.y[:, 0]) / span[:, None]
        self.down = np.column_stack((-across[:, 1], across[:, 0]))
        vertical = ((o.y - neutral) * self.down[:, None, :]).sum(axis=2) * (EYE_SPAN_CM / span[:, None])
        self.drop = vertical[:, self.chin].mean(axis=1)
        self.brow_drop = vertical[:, self.brow].mean(axis=1)
        i, j = self.corners
        self.narrow = 1.0 - np.linalg.norm(o.y[:, i] - o.y[:, j], axis=1) / np.maximum(
            1.0, np.linalg.norm(neutral[:, i] - neutral[:, j], axis=1)
        )
        current, width = self._eye_coordinates(o.y[:, self.eyes])
        center, rest_width = self._eye_coordinates(neutral[:, self.eyes])
        gaze = current - center
        # Normalize vertical excursion using each person's open-eye reference.
        height = np.array([eye_normal[924], eye_normal[894]])
        yrange = np.clip(
            0.65 * height[None, :] * span[:, None] / (EYE_SPAN_CM * rest_width), 0.155, 0.245
        )
        gaze[:, :, 0] /= 0.33
        gaze[:, :, 1] /= yrange
        # Elevation is less certain when the upper lid covers the iris.
        gaze[:, :, 1] *= np.where(
            gaze[:, :, 1] > 0.0, 0.68 + 0.42 * ramp(openness.mean(1), 0.92, 1.22)[:, None], 1.0
        )
        oblique = np.maximum(abs(o.R[:, 0, 0]), abs(o.R[:, 2, 1]))
        turn = ramp(oblique, 0.12, 0.42)
        gaze *= (1.0 - 0.33 * turn)[:, None, None]
        # When nearly centered or foreshortened, prefer the full 3D rig fit.
        excursion = ramp(np.linalg.norm(gaze.mean(1), axis=1), 0.18, 0.62)
        self.confidence = excursion * (1.0 - 0.92 * turn)
        self.gaze = gaze / np.maximum(1.0, np.linalg.norm(gaze, axis=2, keepdims=True))
        self.visible = ramp(width / rest_width, 0.40, 0.82) * ramp(width, 4.0, 11.0)
        # Each term is evidence of a closed-lip expression with a descending chin.
        self.purse = ramp(self.narrow, 0.08, 0.35)
        self.sealed_drop = self.purse * ramp(self.drop, 0.10, 0.98)
        self.brow_relief = (
            ramp(self.extra_brow, 0.22, 0.95)
            * np.minimum(0.78 * np.maximum(0.0, self.brow_drop), 0.36)
            * (1.0 - ramp(self.brow_drop, 0.36, 0.88))
            * ramp(openness.mean(1), 1.05, 1.17)
        )

    def direction(self, row, occlusion, history, dt):
        """Disregard covered irises. A short blink preserves the preceding gaze."""
        observed = self.gaze[row]
        reliable = self.visible[row] * (1.0 - occlusion)
        prior = history[GAZE].reshape(2, 2, 2)
        prior = prior[:, :, 0] - prior[:, :, 1]
        # Let the other eye stabilize slight disagreement, never a closed iris.
        other = 0.33 * reliable[::-1, None]
        target = (1.0 - other) * observed + other * observed[::-1]
        # Very small variations near rest are mostly iris localization noise.
        target *= 0.45 + 0.55 * ramp(np.abs(target), 0.06, 0.32)
        fast = ramp(np.abs(target - prior), 0.04, 0.30)
        alpha = 1.0 - np.exp(-dt / (0.030 - 0.024 * fast))
        visible = prior + alpha * (target - prior)
        hidden = prior * np.exp(-dt / 0.24)
        signed = reliable[:, None] * visible + (1.0 - reliable[:, None]) * hidden
        return np.maximum(np.stack((signed, -signed), axis=-1), 0.0).ravel()
