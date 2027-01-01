"""A. Convert MetaHuman raw controls to ARKit with the measured PA/AS projector."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .channels import CLOSE, JAW, PRESS, PUCKER, SHRUG_LOWER, TONGUE, mapping
from .lips import contact_weight, ramp
from .neutral import RestCoefficients

PURSE = tuple("mouthlipspurse" + k for k in ("ul", "ur", "dl", "dr"))
TOWARDS = tuple("mouthlipstowards" + k for k in ("ul", "ur", "dl", "dr"))
FUNNEL = tuple("mouthfunnel" + k for k in ("ul", "ur", "dl", "dr"))


def lip_evidence(raw):
    """The PA pucker pose contains 0.752 units of funnel. A pursed mouth with
    much less funnel and the lips moving together is outside that pose family."""
    purse = sum(raw.get(k, 0.0) for k in PURSE) * 0.25
    if purse <= 0.40:
        return 0.0
    funnel = sum(raw.get(k, 0.0) for k in FUNNEL) * 0.25
    toward = sum(raw.get(k, 0.0) for k in TOWARDS) * 0.25
    return float(
        ramp(0.752 * purse - funnel, 0.21, 0.33) * ramp(purse, 0.40, 0.53) * ramp(toward, 0.025, 0.085)
    )


def correct_a(arkit, evidence):
    """Operate after any rest subtraction so the seal uses the actual displayed jaw."""
    if evidence <= 0.0 or arkit[PUCKER] <= 0.08:
        return arkit
    x = arkit.copy()
    gain = evidence * ramp(x[PUCKER], 0.08, 0.195)
    jaw = x[JAW]
    # Recover the pucker reduced by the contradictory funnel controls.
    x[PUCKER] += gain * min(0.90 * x[PUCKER], 0.80 * (1.0 - x[PUCKER]))
    seal = contact_weight(x, 0.010)
    # A small jaw has too little available travel for the mouthClose channel.
    # Recover the remaining contact with lip press and a raised lower lip.
    deficit = min(0.22, max(0.0, seal - jaw)) * gain
    x[SHRUG_LOWER] = min(1.0, x[SHRUG_LOWER] + 1.4 * deficit)
    x[PRESS] = np.minimum(1.0, x[PRESS] + 1.2 * deficit)
    x[CLOSE] += gain * (min(jaw, seal) - x[CLOSE])
    return x


@dataclass(frozen=True, slots=True)
class CurveEstimate:
    """Keep the unmodified inverse so all neutral settings can reuse a paused frame."""

    inverse: np.ndarray
    seal: float

    def weights(
        self, *, revised: bool = True, rest: RestCoefficients | None = None, mode: str = "subtract"
    ) -> np.ndarray:
        """Subtract rest first, then compensate lip contact using the displayed jaw."""
        x = self.inverse
        if rest is not None:
            x = rest.apply(x, mode, preserve_gaze=revised)
        return correct_a(x, self.seal) if revised else x


class CurveTracker:
    """Bind the raw curve names once. No image landmarks or rig evaluation required."""

    def __init__(self, names: Sequence[str]):
        names = list(names)
        self.bound = mapping.DEFAULT.bind(names)
        self.indices = {k: names.index(name) for k, name in self.bound.items()}
        self.size = len(names)

    def estimate(self, raw, *, tongue: float | None = None) -> CurveEstimate:
        """Return reusable inputs to the new and legacy A output stages."""
        if len(raw) != self.size:
            raise ValueError(f"Expected {self.size} MetaHuman controls, received {len(raw)}")
        channels = {key: float(raw[i]) for key, i in self.indices.items()}
        inverse = np.asarray(mapping.DEFAULT.solve(channels))
        if tongue is not None:
            inverse[TONGUE] = tongue
        return CurveEstimate(inverse, lip_evidence(channels))

    def solve(self, raw, *, tongue=None, revised=True, rest=None, mode="subtract"):
        """One-frame convenience API. For live comparisons reuse estimate() instead."""
        return self.estimate(raw, tongue=tongue).weights(revised=revised, rest=rest, mode=mode)
