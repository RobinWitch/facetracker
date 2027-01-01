"""Validate the distributable state and no-editor path without loading ONNX or UE."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from facetracker import ARKit52Tracker, check_env
from facetracker.export import arguments, create_tracker
from facetracker.inference import assets
from facetracker.inference.rig import RigLayout
from facetracker.settings import LANDMARKS
from facetracker.trackers import base
from facetracker.tracking.basis import LandmarkBasis
from facetracker.tracking.channels import COUNT
from scipy.spatial.transform import Rotation


def test_rig_and_smoothing_cover_every_control():
    rig = RigLayout()
    assert len(set(rig.names)) == 251
    assert rig.raw_curves(np.zeros(174)).shape == (251,)
    config = json.loads(assets.read_asset("smoothing.json"))
    assert set(rig.names) <= config.keys()


def test_missing_lfs_objects_and_corrupt_weights(tmp_path, monkeypatch):
    path = tmp_path / "FaceDetector.onnx"
    (tmp_path / "manifest.json").write_bytes((assets.MODELS / "manifest.json").read_bytes())
    monkeypatch.setattr(assets, "MODELS", tmp_path)
    with pytest.raises(FileNotFoundError, match="git lfs pull"):
        assets.read_asset(path.name)
    path.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="Git LFS.*git lfs pull"):
        assets.read_asset(path.name)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        assets.read_asset(path.name)


def test_tracker_profiles_do_not_require_unreal_or_an_unused_network():
    missing = {key: [] for _, groups in check_env.PROFILES.values() for key in groups}
    missing["rig"].append("no editor")
    assert check_env.report(missing, "trackers")
    assert not check_env.report(missing, "refine")
    missing["expressions"].append("no GUI model")
    assert check_env.report(missing, "landmark")
    assert not check_env.report(missing, "curve")


def test_landmark_mode_selects_local_basis_or_explicit_feedback(tmp_path):
    cmd = ["take.mp4", "--format", "arkit52", "--method", "landmark", "--engine", str(tmp_path)]
    assert not create_tracker(arguments(cmd)).refine
    assert create_tracker(arguments([*cmd, "--refine"])).refine
    for name in ("Binaries/Win64/UnrealEditor-Cmd.exe", LANDMARKS):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert create_tracker(arguments(cmd)).refine
    assert not create_tracker(arguments([*cmd, "--first"])).refine
    with pytest.raises(SystemExit):
        arguments([*cmd, "--first", "--refine"])


def test_cached_basis_fits_a_projected_neutral_without_live_rig(tmp_path, monkeypatch):
    basis = LandmarkBasis.load()
    rest = basis.steps[0].astype(float)
    rotation = Rotation.from_euler("z", 90, degrees=True)
    xyz = rotation.apply(rest - (rest[0] + rest[2]) / 2) + [60, 0, 0]
    focal = np.hypot(640, 480) / (2 * 0.5774)
    points = np.zeros((1573, 2))
    points[basis.indices] = xyz[:, 1:] * [focal, -focal] / xyz[:, :1] + [320, 240]
    pose = SimpleNamespace(rotation=rotation, position=np.zeros(3), score=1.0, values=None)

    @contextmanager
    def session(*, arkit, landmarks_only):
        assert arkit and landmarks_only
        yield SimpleNamespace(points=points, step=lambda bgr, dt: pose), None

    monkeypatch.setattr(base, "tracker_session", session)
    with ARKit52Tracker(method="landmark", engine=tmp_path, subtract_neutral=True) as tracker:
        bgr = np.zeros((480, 640, 3), np.uint8)
        for _ in range(7):
            assert tracker.step(bgr, dt=1 / 15) is None
        frame = tracker.step(bgr, dt=1 / 15)
        assert tracker.state == "tracking" and not tracker.refine
        assert frame.values.shape == (COUNT,) and np.isfinite(frame.values).all()
