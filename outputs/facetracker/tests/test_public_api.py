"""Public contracts with a synthetic observation source. No camera, models or UE."""

import csv
import io
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from facetracker import ARKit52Tracker, MetaHumanTracker, TrackerFrame, epic
from facetracker.export import METADATA, arguments, write_frames
from facetracker.trackers import base
from scipy.spatial.transform import Rotation

BGR = np.zeros((48, 64, 3), np.uint8)


def test_preflight_help_without_site_packages():
    subprocess.run(
        [sys.executable, "-B", "-S", "-m", "facetracker.check_env", "--help"],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        capture_output=True,
    )


def test_arkit_without_optional_backend_extensions(tmp_path, monkeypatch):
    (tmp_path / "solver.py").touch()
    closed = []
    backend = SimpleNamespace(MonoSolver=lambda: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(epic, "load_solver", lambda repo: backend)
    with epic.tracker_session(tmp_path) as (solver, _, detector):
        assert solver is backend and detector is None
        assert epic.reference_mapper(tmp_path, ()) is None
    assert closed == [True]


@pytest.fixture
def model(monkeypatch):
    class SyntheticModel:
        names = ["CTRL_expressions_jawOpen", *[f"unused{i}" for i in range(250)]]
        acquisition = True
        points = np.zeros((1573, 2))
        points[924, 0] = 30.0
        raw = np.zeros(251)
        reset_count = 0
        entered = exited = 0

        def step(self, image, dt):
            assert image.flags.c_contiguous and dt > 0
            if not self.acquisition:
                return None
            return SimpleNamespace(
                values=self.raw,
                rotation=Rotation.from_euler("z", 90, degrees=True),
                position=np.array([1.0, 2.0, 3.0]),
                score=0.8,
            )

        def reset(self):
            self.reset_count += 1

    source = SyntheticModel()

    @contextmanager
    def session(repo, *, arkit):
        source.arkit = arkit
        source.entered += 1
        try:
            yield None, source, None
        finally:
            source.exited += 1

    monkeypatch.setattr(base, "tracker_session", session)
    return source


def test_raw_pose_lifetime_and_exclusive_context(model):
    tracker = MetaHumanTracker()
    assert tracker.state == "closed"
    with pytest.raises(RuntimeError):
        tracker.step(BGR)
    with tracker:
        assert tracker.state == "ready" and not model.arkit
        with pytest.raises(RuntimeError):
            with tracker:
                pass
        model.raw[0] = 0.25
        first = tracker.step(BGR[:, ::-1])
        model.raw[0] = 0.9
        second = tracker.step(BGR)
        assert isinstance(first, TrackerFrame)
        assert first.method is None and first.format == "metahuman"
        assert first.as_dict()["CTRL_expressions_jawOpen"] == 0.25
        assert second.values[0] == 0.9 and len(first.names) == 251
        np.testing.assert_equal(first.position_cm, [1, 2, 3])
        np.testing.assert_allclose(first.rotation_xyzw, [0, 0, 2**-0.5, 2**-0.5])
        assert first.confidence == 0.8
    tracker.close()
    assert tracker.state == "closed" and model.entered == model.exited == 1


def test_a_discontinuity_resets_window_but_preserves_completed_rest(model):
    with ARKit52Tracker(method="curve", subtract_neutral=True) as tracker:
        assert model.arkit
        model.raw[0] = 0.1
        for _ in range(5):
            assert tracker.step(BGR, dt=1 / 15) is None
        model.acquisition = False
        assert tracker.step(BGR, dt=1 / 15) is None and tracker.state == "lost"
        model.acquisition = True
        for _ in range(7):
            assert tracker.step(BGR, dt=1 / 15) is None and tracker.state == "calibrating"
        assert tracker.step(BGR, dt=1 / 15).as_dict()["jawOpen"] == 0.0
        model.acquisition = False
        assert tracker.step(BGR) is None
        model.acquisition = True
        model.raw[0] = 0.6
        result = tracker.step(BGR)
        assert tracker.state == "tracking"
        assert result.method == "curve" and result.format == "arkit52"
        assert result.as_dict()["jawOpen"] == pytest.approx(0.5)
        assert tracker.step(BGR[:30]) is None and tracker.state == "calibrating"
        tracker.reset()
        assert tracker.state == "ready"


def test_export_keeps_source_frame_ordinal_and_clock(model):
    stream = io.StringIO()
    with ARKit52Tracker(method="curve", subtract_neutral=True) as tracker:
        counts = write_frames(tracker, enumerate([BGR] * 10), 15, stream)
    assert counts == {"calibrating": 7, "tracking": 3}
    header, *rows = csv.reader(io.StringIO(stream.getvalue()))
    assert header == [*METADATA, *tracker.names]
    assert [int(row[0]) for row in rows] == [7, 8, 9]
    assert float(rows[0][1]) == pytest.approx(7 / 15)
    assert len(header) == 62


def test_invalid_input_does_not_advance_tracking(model):
    with MetaHumanTracker() as tracker:
        for image in (np.empty((0, 4, 3), np.uint8), BGR[:, :, 0], BGR.astype(float)):
            with pytest.raises(ValueError):
                tracker.step(image)
        for interval in (0, -1, np.nan):
            with pytest.raises(ValueError):
                tracker.step(BGR, dt=interval)
        assert tracker.state == "ready"


def test_combination_validation():
    with pytest.raises(ValueError):
        ARKit52Tracker(method="curve", refine=False)
    with pytest.raises(ValueError):
        ARKit52Tracker(method="unknown")
    for args in [
        ["--format", "metahuman", "--method", "curve"],
        ["--format", "metahuman", "--subtract-neutral"],
        ["--format", "arkit52"],
        ["--format", "arkit52", "--method", "curve", "--first"],
    ]:
        with pytest.raises(SystemExit) as error:
            arguments(["take.mp4", *args])
        assert error.value.code == 2
