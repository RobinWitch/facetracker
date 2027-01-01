"""Adapter for the sibling EpicMonoLive checkout. Loading the model is explicit."""

import math
import sys
from contextlib import contextmanager
from pathlib import Path

from .settings import epic_directory
from .tracking.channels import OUTPUT_KEYS


def load_solver(repo):
    """EpicMonoLive uses script-level imports, so expose only its two known paths."""
    live = epic_directory(repo)
    if not (live / "solver.py").is_file():
        raise FileNotFoundError(
            f"找不到 {live / 'solver.py'}。请用 --repo 指定 EpicMonoLive 目录，或设置 paths.local.ini 的 repo。"
        )
    deps = live / ".venv/Lib/site-packages"
    for priority, folder in enumerate((live, deps)):
        if folder.is_dir() and str(folder) not in sys.path:
            sys.path.insert(priority, str(folder))
    import solver

    if Path(solver.__file__).resolve().parent != live:
        raise RuntimeError("A different EpicMonoLive folder is already loaded in this Python process.")
    return solver


def reference_mapper(repo, names):
    """Optional comparison for track.py, absent in the public EpicMonoLive backend."""
    live = epic_directory(repo)
    if not (live / "arkit.py").is_file():
        return None
    import arkit

    if Path(arkit.__file__).resolve().parent != live:
        raise RuntimeError("A different ARKit mapper is already loaded in this process.")
    if tuple(arkit.ARKIT_NAMES) != OUTPUT_KEYS:
        raise ValueError("EpicMonoLive and the local ARKit projector use different channel orders")
    return arkit.ARKitMapper(names)


@contextmanager
def tracker_session(repo, *, arkit=True):
    """Own native model resources for one preview or one multi-clip batch."""
    solver = load_solver(repo)
    model = solver.MonoSolver()
    try:
        tongue = None
        live = epic_directory(repo)
        weights = live / "Models/tongue_keypoint.onnx"
        if arkit and weights.is_file() and (live / "arkit_tongue.py").is_file():
            import arkit_tongue

            if Path(arkit_tongue.__file__).resolve().parent != live:
                raise RuntimeError("A different tongue detector is already loaded in this process.")
            tongue = arkit_tongue.TongueDetector(weights)
        yield solver, model, tongue
    finally:
        model.close()


def landmark_step(solver, model, image):
    """Run just detection, image points and head pose. B never reads A's outputs."""
    height, width = image.shape[:2]
    crop = (
        model.detect_crop(image)
        if model.points is None
        else solver.point_crop(model.points, 256, 256, False)
    )
    if crop is None:
        return None
    xyz, score, pose, joints = model.gpu.landmarks(image, crop)
    if score.item() <= 0.5 or not math.isfinite(score.item()):
        model.reset()
        return None
    model.points = solver.image_points(xyz, crop)
    if solver.point_crop(model.points, 256, 512, True) is None:
        model.reset()
        return None
    focal = math.hypot(width, height) / (2 * 0.5774)
    head = model.head_pose(joints, pose, crop, width, height, focal)
    if head is None:
        model.reset()
        return None
    return solver.FaceFrame(None, *head, float(score.item()))
