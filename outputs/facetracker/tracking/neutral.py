"""Output-space neutral calibration for both tracking routes."""

import numpy as np

from ..settings import MODES
from .channels import CLOSE, COUNT, INDEX, JAW

# The two sides of a signed movement must share a center. For example,
# 0.3 down becoming 0.1 down is an upward movement relative to the rest gaze.
AXES = [
    (INDEX[a + side], INDEX[b + side])
    for side in ("Left", "Right")
    for a, b in (("eyeLookUp", "eyeLookDown"), ("eyeLookIn", "eyeLookOut"), ("eyeBlink", "eyeWide"))
]
AXES += [(INDEX["jawLeft"], INDEX["jawRight"]), (INDEX["mouthLeft"], INDEX["mouthRight"])]
POS, NEG = np.array(AXES).T
LOOK = np.array([0, 1, 3, 4])


class RestCoefficients:
    def __init__(self, samples):
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != COUNT or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("Expected one or more finite ARKit 52 frames")
        self.zero = np.median(x, axis=0)
        self.axes = np.median(x[:, POS] - x[:, NEG], axis=0)

    def apply(self, arkit, mode="subtract", preserve_gaze=False):
        x = np.asarray(arkit, dtype=np.float64)
        if x.shape[-1:] != (COUNT,) or not np.isfinite(x).all():
            raise ValueError("Expected finite ARKit 52 weights")
        if mode not in MODES:
            raise ValueError(mode)
        if mode == "original":
            return x.copy()
        out = x - self.zero
        if mode == "rescale":
            # Preserve travel to the endpoint. Limit amplification to 2x on a
            # high baseline to avoid magnifying small tracking fluctuations.
            out /= np.maximum(1 - self.zero, 0.5)
            delta = x[..., POS] - x[..., NEG] - self.axes
            delta /= np.maximum(1 - np.sign(delta) * self.axes, 0.5)
            out[..., POS] = delta
            out[..., NEG] = -delta
        elif preserve_gaze:
            # A neutral gaze can be off axis. Map the remaining travel on each
            # side back to the full range without rescaling unrelated expressions.
            for indices in (POS[LOOK], NEG[LOOK]):
                out[..., indices] /= np.maximum(1 - self.zero[indices], 0.5)
        np.clip(out, 0, 1, out=out)
        # PA controls lip seal as mouthClose/jawOpen. It cannot exceed 1.
        out[..., CLOSE] = np.minimum(out[..., CLOSE], out[..., JAW])
        return out
