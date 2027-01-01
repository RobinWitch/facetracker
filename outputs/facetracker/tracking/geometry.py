"""Direct 52D fitting from the HeadPoseTracker 2-D point tracks and a UE-evaluated rig.
All coordinates are in cm in the head's local frame until the camera projection.
No GenericRigSolver expressions, ARKit estimates or paired training data are inputs.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# World units used to normalize the image displacement terms of the solver.
EYE_SPAN_CM = 8.95
GROUP_WEIGHT = {
    "anchor": 0.0,
    "lid": 1.2,
    "iris": 2.4,
    "brow": 0.88,
    "lip": 0.8,
    "seam": 1.55,
    "chin": 0.62,
    "nose": 0.65,
    "corner": 1.7,
}


def correspondence(rest, sections, ids, landmarks):
    d = json.loads(Path(landmarks).read_text(encoding="utf-8-sig"))
    lookup = np.zeros(ids.max() + 1, dtype=int)
    lookup[ids] = np.arange(len(ids))
    v0 = rest[: sections[0, 4]]
    anchors = []

    def add(name, image, index, fit=True):
        anchors.append((name, image, int(index), fit))

    def line(name):
        return lookup[d[name]["vIDs"]]

    for side, img0, img1 in [("r", 894, 909), ("l", 924, 939)]:
        for kind, i in [("outer", img0), ("inner", img1)]:
            add("anchor", i, lookup[d[f"pt_eye_corner_{kind}_{side}"]["vID"]], False)

    def at_x(vtx, target):
        return vtx[np.argmin(abs(rest[vtx, 0] - target))]

    for side, sgn, base, brow, iris, sec in [
        ("right", -1, 894, 1543, 1478, 4),
        ("left", 1, 924, 1558, 1477, 3),
    ]:
        for upper, sign in [("upper", 1), ("lower", -1)]:
            vi = line(f"crv_outer_eyelid_edge_{side}_{upper}")
            for j in range(2, 14):
                x = sgn * (3.17 + 1.43 * np.cos(np.pi * j / 15))
                add("lid", base + (sign * j) % 30, at_x(vi, x), j % 3 != 1)
        vb = line("brow_middle_line_" + side[0])
        for j in range(12):
            x = sgn * (1.28 + 4.53 * j / 11)
            add("brow", brow + j, at_x(vb, x), j % 3 != 1)
        # The front of the spherical eyeball, not the skin over the lid.
        vi = np.arange(sections[sec, 3], sum(sections[sec, 3:5]))
        add("iris", iris, vi[np.argmax(rest[vi, 1])])
    for half, step in [("upper", 1), ("lower", -1)]:
        left, right = [line(f"crv_lip_{half}_outer_{s}") for s in "lr"]
        vi = np.r_[left, right]
        if half == "upper":
            vi = np.r_[vi, line("crv_lip_philtrum_l"), line("crv_lip_philtrum_r")]
        for j in range(0 if half == "upper" else 1, 29 if half == "upper" else 28):
            add(
                "corner" if j in (0, 28) else "lip",
                838 + (j * step) % 56,
                at_x(vi, -2.507 * np.cos(j * np.pi / 28)),
                j % 3 != 2,
            )
        vi = lookup[d["inner_lips"][half + "lip_zipper"]]
        for j in range(-6, 7):
            img = (1047 if half == "upper" else 1172) + step * j * 9
            add("seam", img, at_x(vi, 1.95 * np.sin(j * np.pi / 16)), abs(j) % 3 != 0)

    def nearest(x, y, z):
        return np.argmin(np.sum((v0 - [x, y, z]) ** 2, axis=1))

    for j in range(-3, 4):
        add("chin", 1457 + j, nearest(j * 0.91, 10.5, 148.78 + 0.1 * j * j), j % 3 != 0)
    for i, x, y, z in [
        (1265, -1.78, 12.3, 156.7),
        (1269, -1.5, 12.3, 156.1),
        (1275, 0, 13.3, 155.9),
        (1281, 1.5, 12.3, 156.1),
        (1285, 1.78, 12.3, 156.7),
    ]:
        add("nose", i, nearest(x, y, z), i != 1275)
    group, i2, i3, mask = map(np.array, zip(*anchors, strict=True))
    if len(set(i2)) != len(i2) or set(i3[mask]).intersection(i3[(~mask) & (group != "anchor")]):
        raise ValueError("Fitting and held-out landmark correspondences must be distinct")
    return group, i2, i3, mask


class Observations:
    """Image correspondences, head-local neutral shape and aligned perspective camera.

    xy is [frames, 1573, 2] in image pixels, quat is [frames, 4] in XYZW
    order, and hw is (height, width). The initial segment supplies the fixed
    identity offsets. Further calls to update() change the view only.
    """

    def __init__(self, xyz, sections, ids, landmarks, xy, quat, hw, fps):
        self.group, self.obs, self.idx, self.fit = correspondence(xyz[0], sections, ids, landmarks)
        self._initialize(xyz[0], xy, quat, hw, fps)

    @classmethod
    def from_basis(cls, basis, xy, quat, hw, fps):
        """The compact probes are already in observation order. No mesh lookup is needed."""
        obj = cls.__new__(cls)
        obj.group, obj.obs, obj.fit = basis.groups, basis.indices, basis.fit
        obj.idx = np.arange(len(obj.obs))
        obj._initialize(basis.steps[0], xy, quat, hw, fps)
        return obj

    def _initialize(self, rest, xy, quat, hw, fps):
        self.test = (~self.fit) & (self.group != "anchor")
        self.fps = fps
        self.neutral = rest[self.idx].astype(float)
        self.y = xy[:, self.obs]
        self.R = Rotation.from_quat(quat).as_matrix()
        self.span = np.linalg.norm(self.y[:, 0] - self.y[:, 2], axis=1)
        self.cam(hw)
        self.ncal = min(max(1, int(round(0.5 * fps))), len(xy))
        self.identity = np.zeros_like(self.neutral)
        self.calibrate()
        self.neutral2d = self.project(self.neutral + self.identity)
        self.weights = np.array([GROUP_WEIGHT[group] for group in self.group])
        self.weights[~self.fit] = 0.0
        self.weights = np.repeat(self.weights[:, None], 2, axis=1)
        self.weights[np.isin(self.group, ["lip", "lid", "seam", "brow"]), 0] *= 0.6
        self.weights[self.group == "chin", 0] *= 0.5

    def update(self, xy, rotation, hw, fps):
        self.y = xy[None, self.obs]
        self.R = rotation[None]
        self.span = np.linalg.norm(self.y[:, 0] - self.y[:, 2], axis=1)
        self.fps = fps
        self.cam(hw)

    @property
    def valid_camera(self):
        return bool(np.isfinite(self.T).all() and np.all(self.T[:, 0] >= 12))

    def cam(self, hw):
        # Perspective alignment. Match the outer canthi without using moving lips/eyelids.
        h, w = hw
        f = np.hypot(w, h) / (2 * 0.5774)
        self.focal = f
        self.center = np.array([w / 2, h / 2])
        self.origin = (self.neutral[0] + self.neutral[2]) * 0.5
        obs = self.y[:, [0, 2]]
        z = np.einsum("tij,kj->tki", self.R, self.neutral[[0, 2]] - self.origin)
        ray = (obs - self.center) / f
        # Minimize differences of the two eye rays to determine camera distance.
        proj = z[:, :, [1, 2]] * [1.0, -1.0] - z[:, :, 0:1] * ray
        dr = ray[:, 1] - ray[:, 0]
        delta = proj[:, 1] - proj[:, 0]
        depth = (dr * delta).sum(1) / (dr * dr).sum(1)
        self.T = np.column_stack([depth, (ray * depth[:, None, None] - proj).mean(1) * [1, -1]])
        p = self.project(self.neutral)
        fromvec = p[:, 2] - p[:, 0]
        a = np.arctan2(dr[:, 1], dr[:, 0]) - np.arctan2(fromvec[:, 1], fromvec[:, 0])
        self.corr = Rotation.from_rotvec(np.column_stack([-a, a * 0, a * 0])).as_matrix()
        self.R = self.corr @ self.R
        self.T += np.column_stack(
            [
                a * 0,
                ((obs - self.project(self.neutral)[:, [0, 2]]).mean(1) * [1, -1]) * depth[:, None] / f,
            ]
        )

    def camera_points(self, positions):
        return (positions - self.origin) @ self.R.transpose(0, 2, 1) + self.T[:, None, :]

    def project(self, positions):
        p = self.camera_points(positions)
        return self.center + p[:, :, 1:] * [self.focal, -self.focal] / p[:, :, 0:1]

    def proj_jac(self, positions):
        p = self.camera_points(positions)
        x = p[:, :, 0:1]
        j = self.R[:, None, 1:, :] - p[:, :, 1:, None] / x[..., None] * self.R[:, None, 0:1, :]
        return (j * np.array([self.focal, -self.focal])[:, None]) / x[..., None]

    def calibrate(self):
        # Only the initial half second estimates a fixed per-clip shape offset.
        # Each held-out landmark uses its own initial location, never its test frames.
        for _ in range(2):
            rest = self.neutral + self.identity
            residual = self.y[: self.ncal] - self.project(rest)[: self.ncal]
            jac = self.proj_jac(rest)[: self.ncal, :, :, :][:, :, :, [0, 2]]
            delta = np.linalg.solve(jac, residual[..., None])[..., 0]
            self.identity[:, [0, 2]] += np.median(delta, axis=0)
        self.identity[[0, 2]] = 0

    def px(self, verts):
        return self.project(verts[:, self.idx, :] + self.identity)
