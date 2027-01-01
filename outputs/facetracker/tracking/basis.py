"""Unreal rig probes and their matching finite differences for landmark tracking."""

import numpy as np

from .channels import CLOSE, COUNT, JAW, OUTPUT_KEYS

# Keep the on-disk order. The final low-amplitude block is also used by the
# existing sampling diagnostics. The solver interpolates the first two blocks.
LEVELS = (0.45, 0.85, 0.15)
POSE_COUNT = 1 + COUNT * len(LEVELS)


def make_steps(path, names=OUTPUT_KEYS, *, raw_names=()):
    """Write rest plus single-pose blocks in FaceBench CSV format."""
    if tuple(names) != OUTPUT_KEYS:
        raise ValueError("Sampling poses must use the ARKit 52 channel order")
    blocks = [np.zeros((1, COUNT))]
    for level in LEVELS:
        poses = np.eye(COUNT) * level
        poses[CLOSE, JAW] = level
        blocks.append(poses)
    # Live UE also needs all raw channel names, even for calibration probes.
    fmt = "arkit," + ",".join(["%.7g"] * COUNT) + ",0" * len(raw_names)
    header = ",".join(("kind", *names, *raw_names))
    np.savetxt(path, np.vstack(blocks), header=header, comments="", fmt=fmt)


def pose_derivatives(steps, vertex_ids):
    """[level, channel, selected vertex, xyz] in head-local centimeters."""
    if len(steps) != POSE_COUNT:
        raise ValueError(f"Expected {POSE_COUNT} rig probes, received {len(steps)}")
    selected = steps[:, vertex_ids, :].astype(float)
    poses = selected[1:].reshape(len(LEVELS), COUNT, len(vertex_ids), 3)
    return np.stack([(block - selected[0]) / level for block, level in zip(poses, LEVELS, strict=True)])
