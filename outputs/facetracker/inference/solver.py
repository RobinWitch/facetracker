"""Monocular inference for MetaHuman controls and independent landmark fitting."""

import ctypes as ct
import json
import math
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from .assets import NATIVE, read_asset
from .gpu import GpuModels
from .rig import RigLayout

CV_TO_UE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
RIG_OFFSET = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
HEAD_PIVOT = np.array([0.000469, 0.133260, 143.358240])
MOTION_GROUPS = (slice(838, 894), slice(894, 924), slice(924, 954))


class Preprocessor:
    def __init__(self):
        self.lib = ct.CDLL(str(NATIVE / "sampling.dll"))

        def packed(dtype):
            return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")

        self.lib.warp_rgb.argtypes = [
            packed(np.uint8),
            ct.c_int,
            ct.c_int,
            packed(np.float32),
            ct.c_int,
            ct.c_int,
            ct.c_int,
            packed(np.float32),
        ]
        self.lib.warp_rgb.restype = None
        self.lib.head_translation.argtypes = [packed(np.float64)] * 3 + [
            ct.c_int,
            ct.c_int,
            ct.c_double,
            packed(np.float64),
        ]
        self.lib.head_translation.restype = ct.c_int

    def warp(self, image, transform, tensor, detector=False):
        h, w = image.shape[:2]
        self.lib.warp_rgb(
            image,
            w,
            h,
            np.ascontiguousarray(transform, dtype=np.float32),
            tensor.shape[3],
            tensor.shape[2],
            detector,
            tensor,
        )


class Network:
    def __init__(self, path, outputs, options):
        self.session = ort.InferenceSession(
            read_asset(path + ".onnx"),
            options,
            providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        if self.session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("Could not initialize the DirectML adapter")
        (input_info,) = self.session.get_inputs()
        self.tensor = np.zeros(input_info.shape, np.float32)
        self.feed = {input_info.name: self.tensor}
        self.outputs = outputs
        self.run()  # Compile the graphs before consuming the first camera frame.

    def run(self):
        return self.session.run(self.outputs, self.feed)


class CurveFilter:
    def __init__(self, names):
        config = json.loads(read_asset("smoothing.json"))
        windows = np.array(
            [config[n]["window"] if config[n]["method"] == "ROLLING_AVERAGE" else 1 for n in names]
        )
        self.groups = [(w, np.flatnonzero(windows == w)) for w in np.unique(windows) if w > 1]
        self.history = deque(maxlen=int(windows.max()))
        self.indices = np.array(
            [i for i, n in enumerate(names) if config[n]["method"] == "ONE_EURO"], dtype=int
        )
        self.slopes = np.array([config[names[i]]["slope"] for i in self.indices])
        self.cutoffs = np.array([config[names[i]]["min_cutoff"] for i in self.indices])
        self.clear()

    def clear(self):
        self.history.clear()
        self.last = None
        self.delta = np.zeros(len(self.indices))

    def apply(self, values, dt):
        self.history.append(values)
        out = values.copy()
        window = np.asarray(self.history)
        for frames, indices in self.groups:
            out[indices] = window[-frames:, indices].mean(axis=0)
        current = values[self.indices]
        if self.last is not None:
            # MetaHumanOneEuroFilter uses the filtered value and multiplies by delta time.
            tau = 2 * math.pi * dt
            self.delta += (tau / (1 + tau)) * ((current - self.last) * dt - self.delta)
            strength = tau * (self.cutoffs + self.slopes * np.abs(self.delta))
            current = self.last + strength / (1 + strength) * (current - self.last)
        self.last = current
        out[self.indices] = current
        return out


def point_crop(points, width, height, stable):
    axis = points[924] - points[894]
    axis = axis / max(np.linalg.norm(axis), 1.0e-8)
    rotate = np.array([[axis[0], axis[1]], [-axis[1], axis[0]]])
    if stable:
        left, right = points[[835, 837]] @ rotate.T
        dist = right[0] - left[0]
        if dist <= 1:
            return None
        extent = dist + 2 * int(0.08 * dist)
        center = (left + right) * 0.5
        center[1] += (int(1.65 * dist) - int(0.83 * dist)) * 0.5
    else:
        aligned = points @ rotate.T
        low, high = aligned.min(axis=0), aligned.max(axis=0)
        extent = np.linalg.norm(high - low) * 256 / 192
        center = (low + high) * 0.5
    # Destination pixel -> source pixel, matching FHyprsenseUtils::WarpAffineBilinear.
    scale = extent / width
    return np.column_stack(
        (rotate.T * scale, rotate.T @ (center - scale * np.array([width / 2, height / 2])))
    )


def image_points(network_points, transform):
    return ((network_points.reshape(-1, 2).astype(np.float64) + 0.5) * 256) @ transform[
        :, :2
    ].T + transform[:, 2]


@dataclass
class FaceFrame:
    values: np.ndarray | None
    position: np.ndarray  # cm, UE Performance root coordinates
    rotation: Rotation
    score: float


class MonoSolver:
    def __init__(self, *, landmarks_only=False):
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "当前 Python 缺少 DirectML。请运行 Setup.cmd 或在独立环境中安装 outputs/requirements.txt。"
            )
        self.landmarks_only = landmarks_only
        self.rig = RigLayout()
        self.names = self.rig.names
        self.native = Preprocessor()
        self.filter = None if landmarks_only else CurveFilter(self.names)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.detector = Network("FaceDetector", ["output", "865"], options)
        self.gpu = self._expression_pool = None
        try:
            self.gpu = GpuModels(landmarks_only=landmarks_only)
        except (OSError, RuntimeError) as exc:
            warnings.warn(
                f"GPU crop initialization failed. Using AVX2 crops with DirectML. {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.gpu is None:
            self.tracker = Network(
                "HeadPoseTracker", ["landmarks", "score", "head_pose", "joints"], options
            )
            if not landmarks_only:
                self.solver = Network("GenericRigSolver", ["controls"], options)
                self._expression_pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="FaceExpression"
                )
        self.backend = "d3d12-crop-directml" if self.gpu is not None else "cpu-crop-directml"
        self.reset()

    def close(self):
        if self._expression_pool is not None:
            self._expression_pool.shutdown(wait=True)
        if self.gpu is not None:
            self.gpu.close()

    def reset(self):
        self.points = self.smoothed_points = None
        self.translation = np.zeros(3)
        self.smoothed_pose = None
        if self.filter is not None:
            self.filter.clear()

    def detect_crop(self, image):
        h, w = image.shape[:2]
        self.native.warp(image, [[w / 300, 0, 0], [0, h / 300, 0]], self.detector.tensor, True)
        scores, boxes = self.detector.run()
        index = scores[0, :, 1].argmax()
        if scores[0, index, 1] <= 0.3:
            return None
        # The full UE NMS retains the highest-probability box first.
        x1, y1, x2, y2 = boxes[0, index] * [w, h, w, h]
        y1 -= 0.33 * (y2 - y1)
        extent = math.hypot(x2 - x1, y2 - y1) * 256 / 192
        return np.array(
            [
                [extent / 256, 0.0, (x1 + x2 - extent) * 0.5],
                [0.0, extent / 256, (y1 + y2 - extent) * 0.5],
            ]
        )

    def head_pose(self, joints, pose, transform, width, height, focal):
        aligned = transform[:, :2]
        rotation = pose[0].astype(np.float64)
        rotation[:, :2] = rotation[:, :2] @ (aligned / math.sqrt(np.linalg.det(aligned))).T
        joints_px = np.ascontiguousarray(image_points(joints, transform))
        valid = self.native.lib.head_translation(
            self.rig.skull, joints_px, rotation, width, height, focal, self.translation
        )
        if not valid:
            return None
        orientation = Rotation.from_matrix(CV_TO_UE @ rotation.T @ CV_TO_UE.T @ RIG_OFFSET)
        tx, ty, tz = self.translation
        head = np.array([-tz, tx, ty])
        if self.smoothed_points is None:
            self.smoothed_points = self.points.copy()
        else:
            distances = [
                np.linalg.norm(self.points[g] - self.smoothed_points[g], axis=1).mean()
                for g in MOTION_GROUPS
            ]
            alpha = min(1.0, abs(tz) * min(distances) / (1.5 * focal))
            prev_head, prev_rotation = self.smoothed_pose
            self.smoothed_points += alpha * (self.points - self.smoothed_points)
            head = prev_head + alpha * (head - prev_head)
            orientation = prev_rotation * Rotation.from_rotvec(
                alpha * (prev_rotation.inv() * orientation).as_rotvec()
            )
        self.smoothed_pose = (head, orientation)
        return head - orientation.apply(HEAD_PIVOT), orientation

    def _predict_expression(self, image, transform):
        self.native.warp(image, transform, self.solver.tensor)
        return self.solver.run()[0]

    def step(self, bgr, dt=1 / 30, focal_px=None, *, landmarks_only=False):
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("step expects an H x W x 3 uint8 BGR image")
        image = np.ascontiguousarray(bgr)
        h, w = image.shape[:2]
        transform = (
            self.detect_crop(image) if self.points is None else point_crop(self.points, 256, 256, False)
        )
        if transform is None:
            return None
        if self.gpu is not None:
            landmarks, score, pose, joints = self.gpu.landmarks(image, transform)
        else:
            self.native.warp(image, transform, self.tracker.tensor)
            landmarks, score, pose, joints = self.tracker.run()
        if not math.isfinite(score.item()) or score.item() <= 0.5:
            self.reset()
            return None
        self.points = image_points(landmarks, transform)
        aligned = point_crop(self.points, 256, 512, True)
        if aligned is None:
            self.reset()
            return None
        focal = focal_px if focal_px is not None else math.hypot(w, h) / (2 * 0.5774)
        if focal <= 0 or dt <= 0 or not math.isfinite(focal + dt):
            raise ValueError("focal length and frame interval must be finite and positive")
        # B consumes the same observations but never invokes the GUI network.
        if self.landmarks_only or landmarks_only:
            head = self.head_pose(joints, pose, transform, w, h, focal)
            if head is None:
                self.reset()
                return None
            return FaceFrame(None, *head, float(score.item()))
        # Both branches depend on the same landmarks. Each owns its output, and
        # the two branches join before this frame or its image can be reused.
        if self.gpu is not None:
            self.gpu.begin_expression(image, aligned)
            read_expression = self.gpu.expression_result
        else:
            read_expression = self._expression_pool.submit(
                self._predict_expression, image, aligned
            ).result
        try:
            head = self.head_pose(joints, pose, transform, w, h, focal)
        finally:
            gui = read_expression()
        if head is None:
            self.reset()
            return None
        values = self.filter.apply(self.rig.raw_curves(gui[0]), dt)
        return FaceFrame(values, *head, float(score.item()))
