"""Produce synchronized independent A and B observations without caching full videos."""

from contextlib import contextmanager
from time import perf_counter_ns

import cv2
import numpy as np

from ..epic import landmark_step, reference_mapper, tracker_session
from ..tracking import OUTPUT_KEYS, CurveTracker, TongueFilter
from ..tracking.channels import TONGUE


@contextmanager
def open_video(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Missing or invalid frame rate in {path}")
        yield capture, fps
    finally:
        capture.release()


def frames(capture):
    index = 0
    while True:
        ok, image = capture.read()
        if not ok:
            return
        yield index, image
        index += 1


def _capture_curves(path, model, curve_tracker, revised):
    """Pass A reads the full Epic model and keeps points only for alignment checks."""
    raw, mapped, valid, times, map_times = [], [], [], [], []
    check_points, check_pose = [], []
    with open_video(path) as (capture, fps):
        dt = 1 / fps
        for index, image in frames(capture):
            if index == 0:
                hw = image.shape[:2]
                for _ in range(5):
                    model.step(image, dt=dt)
                model.reset()
            start = perf_counter_ns()
            face = model.step(image, dt=dt)
            elapsed = (perf_counter_ns() - start) * 1e-6
            if face is None:
                continue
            start = perf_counter_ns()
            coefficients = curve_tracker.solve(face.values, revised=revised)
            map_times.append((perf_counter_ns() - start) * 1e-6)
            valid.append(index)
            times.append(elapsed)
            raw.append(face.values.copy())
            mapped.append(coefficients)
            check_points.append(model.points.copy())
            check_pose.append(face.rotation.as_quat())
    if len(valid) <= round(0.5 * fps):
        raise ValueError(f"Need over half a second of valid face frames in {path}. Got {len(valid)}.")
    tracks = dict(
        valid=np.array(valid),
        expected=index + 1,
        fps=fps,
        hw=hw,
        raw=raw,
        raw_names=model.names,
        arkit=OUTPUT_KEYS,
        A=np.array(mapped),
        map_ms=map_times,
        full_ms=times,
        backend=model.backend,
        video_path=str(path.resolve()),
    )
    return tracks, check_points, check_pose


def _capture_landmarks(path, solver, model, detector, tracks, check_points, check_pose):
    """Pass B decodes the same frames independently, including the optional tongue crop."""
    model.reset()
    tongue = TongueFilter(detector) if detector is not None else None
    points, rotations, positions, scores = [], [], [], []
    times, tongue_values, tongue_times = [], [], []
    max_xy, max_pose = 0.0, 0.0
    expected = tracks["valid"]
    decoded = 0
    with open_video(path) as (capture, fps):
        for index, image in frames(capture):
            decoded += 1
            start = perf_counter_ns()
            face = landmark_step(solver, model, image)
            elapsed = (perf_counter_ns() - start) * 1e-6
            if face is None:
                if tongue is not None:
                    tongue.reset()
                continue
            row = len(points)
            if row >= len(expected) or index != expected[row]:
                raise ValueError(f"A/B face detections disagree at source frame {index} in {path}")
            xy, quat = model.points.copy(), face.rotation.as_quat()
            max_xy = max(max_xy, np.max(np.abs(check_points[row] - xy)))
            max_pose = max(max_pose, np.max(np.abs(check_pose[row] - quat)))
            points.append(xy)
            rotations.append(quat)
            positions.append(face.position.copy())
            scores.append(face.score)
            times.append(elapsed)
            value, cost = 0.0, 0.0
            if tongue is not None:
                start = perf_counter_ns()
                value = tongue.step(image, xy, np.linalg.norm(xy[894] - xy[924]), 1 / fps)
                cost = (perf_counter_ns() - start) * 1e-6
            tongue_values.append(value)
            tongue_times.append(cost)
    if decoded != tracks["expected"] or len(points) != len(expected):
        raise ValueError(f"A/B frame counts disagree in {path}")
    if tongue is not None:
        # Both routes use the same image-only classifier. It is not a landmark prior.
        tracks["A"][:, TONGUE] = tongue_values
    tracks.update(
        xy=points,
        q=rotations,
        pos=positions,
        score=scores,
        landmark_ms=times,
        tongue=tongue_values,
        tongue_ms=tongue_times,
    )
    print("cross-pass max delta xy/q", max_xy, max_pose, flush=True)


def collect(repo, videos, out, revised=True, *, include_reference=False):
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True, parents=True)
    with tracker_session(repo) as (solver, model, detector):
        if model.gpu is None:
            raise RuntimeError("The independent landmark pass requires the EpicMonoLive GPU backend")
        tracker = CurveTracker(model.names)
        reference = reference_mapper(repo, model.names) if include_reference else None
        if include_reference and reference is None:
            print("Optional EpicMonoLive mapper not installed. Omitting 'current'.", flush=True)
        print("Tracker", model.backend, "bound curves", len(tracker.bound), flush=True)
        for index, path in enumerate(videos):
            data, points, poses = _capture_curves(path, model, tracker, revised)
            _capture_landmarks(path, solver, model, detector, data, points, poses)
            print(
                path.name,
                len(data["valid"]),
                "/",
                data["expected"],
                "frames, median ms",
                {
                    k: round(float(np.median(data[k])), 3)
                    for k in ("full_ms", "map_ms", "landmark_ms", "tongue_ms")
                },
                flush=True,
            )
            if reference is not None:
                data["current"] = [reference(raw) for raw in data["raw"]]
            np.savez(out / f"track{index}.npz", **data)
            del data, points, poses
