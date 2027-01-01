"""Full UE probes and the compact first-pass landmark basis."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np

from ..inference.assets import read_asset
from .channels import CLOSE, COUNT, JAW, OUTPUT_KEYS

# Keep the on-disk order. The final low-amplitude block is also used by the
# existing sampling diagnostics. The solver interpolates the first two blocks.
LEVELS = (0.45, 0.85, 0.15)
POSE_COUNT = 1 + COUNT * len(LEVELS)


@dataclass(frozen=True)
class LandmarkBasis:
    """Only the tracked points of each canonical expression, in head-local centimeters."""

    steps: np.ndarray
    groups: np.ndarray
    indices: np.ndarray
    fit: np.ndarray

    @classmethod
    def load(cls):
        with np.load(BytesIO(read_asset("landmark_basis.npz")), allow_pickle=False) as data:
            if tuple(data["channels"]) != OUTPUT_KEYS or tuple(data["levels"]) != LEVELS:
                raise ValueError("Landmark basis does not match the ARKit channel order or levels")
            basis = cls(data["steps"], data["groups"], data["indices"], data["fit"])
        if (
            basis.steps.shape != (POSE_COUNT, 172, 3)
            or not np.isfinite(basis.steps).all()
            or basis.groups.shape != (172,)
            or basis.indices.shape != (172,)
            or len(np.unique(basis.indices)) != 172
            or np.any((basis.indices < 0) | (basis.indices >= 1573))
            or basis.fit.shape != (172,)
            or basis.fit.dtype != bool
            or basis.fit.sum() != 112
        ):
            raise ValueError("Unexpected landmark basis layout")
        return basis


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
