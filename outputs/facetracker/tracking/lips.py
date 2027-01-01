"""The shared forward lip-contact approximation is specific to the local SKM_Face."""

import numpy as np

from .channels import INDEX, JAW, PUCKER, SHRUG_LOWER


def ramp(x, low, high):
    u = np.clip((x - low) / (high - low), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def contact_weight(x, clearance=0.0):
    """Approximate mouthClose at lip contact in the local PA / SKM_Face.

    Fitted to the mean signed gap at four lip seam pairs over 2,400 synthetic
    rig evaluations. Only used for pursed lips. Clearance is in units of 2.7 cm.
    """
    j, p = x[JAW], x[PUCKER]
    gap = (
        0.04
        + j * (0.97 - 0.84 * p - 0.08 * j)
        + p * (0.37 - 0.21 * p)
        - 0.17 * x[INDEX["mouthRollLower"]]
        - 0.05 * x[INDEX["mouthRollUpper"]]
        + 0.32 * (x[INDEX["mouthShrugUpper"]] - x[SHRUG_LOWER])
        + 0.35 * x[INDEX["mouthFunnel"]]
        - 0.18 * (x[INDEX["mouthPressLeft"]] + x[INDEX["mouthPressRight"]])
        + 0.15
        * (
            x[INDEX["mouthLowerDownLeft"]]
            + x[INDEX["mouthLowerDownRight"]]
            + x[INDEX["mouthUpperUpLeft"]]
            + x[INDEX["mouthUpperUpRight"]]
        )
    )
    return max(0.0, (gap - clearance) / (0.956 - 0.042 * j))
