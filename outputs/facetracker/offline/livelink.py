"""Live Link Face CSV export for the two ARKit solvers."""

import csv
import math

from ..tracking.channels import INDEX, OUTPUT_KEYS

EXPRESSIONS = tuple(key[0].upper() + key[1:] for key in OUTPUT_KEYS)
ROTATIONS = tuple(
    part + angle for part in ("Head", "LeftEye", "RightEye") for angle in ("Yaw", "Pitch", "Roll")
)


def timecode(seconds):
    """Use a 30 fps time base with three fractional frame digits."""
    ticks = round(seconds * 30_000)
    minutes, ticks = divmod(ticks, 60 * 30_000)
    hours, minutes = divmod(minutes, 60)
    seconds, ticks = divmod(ticks, 30_000)
    frames, fraction = divmod(ticks, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}:{frames:02}.{fraction:03}"


def _rotations(rotation, weights):
    # MetaHuman faces along local +Y. Live Link encodes angles in half turns.
    matrix = rotation.as_matrix()
    forward = matrix[:, 1]
    yield math.atan2(-forward[0], forward[1]) / math.pi
    yield math.atan2(forward[2], math.hypot(*forward[:2])) / math.pi
    yield math.atan2(matrix[2, 0], matrix[2, 2]) / math.pi
    # Estimate gaze from expression weights. Eye torsion is unobserved.
    for side, sign in (("Left", 1), ("Right", -1)):
        inward = weights[INDEX["eyeLookIn" + side]] - weights[INDEX["eyeLookOut" + side]]
        upward = weights[INDEX["eyeLookUp" + side]] - weights[INDEX["eyeLookDown" + side]]
        yield sign * inward * (30 / 180)
        yield upward * (25 / 180)
        yield 0.0


def write_csv(path, frames, fps, weights, rotations):
    """Keep source frame gaps relative to the first valid pose."""
    origin = frames[0] / fps
    count = len(EXPRESSIONS) + len(ROTATIONS)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Timecode", "BlendShapeCount", *EXPRESSIONS, *ROTATIONS))
        for frame, values, rotation in zip(frames, weights, rotations, strict=True):
            row = (*values, *_rotations(rotation, values))
            writer.writerow((timecode(frame / fps - origin), count, *(f"{x:.7f}" for x in row)))
