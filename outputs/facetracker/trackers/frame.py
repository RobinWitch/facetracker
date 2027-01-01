"""Output contract shared by the two face tracking formats."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

Format = Literal["metahuman", "arkit52"]
Method = Literal["curve", "landmark"]
State = Literal["closed", "ready", "calibrating", "tracking", "lost"]


@dataclass(frozen=True, slots=True)
class TrackerFrame:
    """One valid source frame. Arrays are owned by the caller and survive the next step.

    names and values have the same order. The head transform is EpicMonoLive's
    absolute UE Performance root pose. It is separate from the expression channels.
    confidence is the model's face score, not a per-channel uncertainty estimate.
    """

    format: Format
    method: Method | None
    names: tuple[str, ...]
    values: np.ndarray
    position_cm: np.ndarray
    rotation_xyzw: np.ndarray
    confidence: float

    def as_dict(self) -> dict[str, float]:
        """Map only the 251 raw controls or 52 coefficients to their native names."""
        return dict(zip(self.names, self.values.tolist(), strict=True))
