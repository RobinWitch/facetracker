"""One channel order for the two solvers, Live Link CSV and the FaceBench bridge."""

import numpy as np

# Keep a single projection table in the standalone UE editor script.
# Both the outputs/ and the workspace directory are valid import roots.
if __package__ == "facetracker.tracking":
    import mh_to_arkit as mapping
else:
    from ... import mh_to_arkit as mapping

OUTPUT_KEYS = mapping.OUTPUT_KEYS

INDEX = {name: i for i, name in enumerate(OUTPUT_KEYS)}
COUNT = len(OUTPUT_KEYS)


def indices(*names):
    return np.array([INDEX[name] for name in names])


JAW = INDEX["jawOpen"]
CLOSE = INDEX["mouthClose"]
PUCKER = INDEX["mouthPucker"]
TONGUE = INDEX["tongueOut"]
# FaceBench treats jawOpen and mouthClose as a pair. NNLS leaves the final
# channel to the image classifier. Fail early if a different layout is supplied.
if (COUNT, JAW, CLOSE, TONGUE) != (52, 17, 18, 51):
    raise ValueError("Incompatible ARKit channel order for FaceBench")

BLINK = indices("eyeBlinkLeft", "eyeBlinkRight")
WIDE = indices("eyeWideLeft", "eyeWideRight")
UP = indices("eyeLookUpLeft", "eyeLookUpRight")
# For each eye: positive/negative horizontal, then positive/negative vertical.
GAZE = indices(
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeLookDownLeft",
    "eyeLookOutRight",
    "eyeLookInRight",
    "eyeLookUpRight",
    "eyeLookDownRight",
)
LATERAL_LIPS = indices("mouthLeft", "mouthRight")
PRESS = indices("mouthPressLeft", "mouthPressRight")
SHRUG_LOWER = INDEX["mouthShrugLower"]
GAUGES = indices("jawOpen", "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight")


def raw_gauges(names):
    """The MetaHuman reference uses the analogous native controls."""
    names = list(names)
    return [
        names.index("CTRL_expressions_" + name)
        for name in ("jawOpen", "mouthCornerPullL", "mouthCornerPullR", "eyeBlinkL", "eyeBlinkR")
    ]


def gauge_values(values):
    """Display jaw, mean smile and mean blink for an arbitrary number of faces."""
    return np.stack((values[..., 0], values[..., 1:3].mean(-1), values[..., 3:5].mean(-1)), axis=-1)
