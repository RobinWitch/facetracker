"""Exercise B with a tiny synthetic jaw, eyelids and irises. No user data needed."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from facetracker.trackers import ARKit52Tracker, arkit52
from facetracker.trackers import base as tracker_base
from facetracker.tracking import LandmarkTracker, Observations, geometry
from facetracker.tracking.basis import LEVELS, POSE_COUNT
from facetracker.tracking.channels import CLOSE, COUNT, GAZE, JAW, TONGUE
from facetracker.tracking.landmark import decode
from scipy.spatial.transform import Rotation

HW = (480, 640)
FPS = 30.0
ROT = Rotation.from_euler("z", 90, degrees=True)


@pytest.fixture
def face(monkeypatch):
    ids, groups, positions = [], [], []

    def add(key, kind, x, z):
        ids.append(key)
        groups.append(kind)
        positions.append([x, 0.0, z])

    for base, sign in ((894, -1), (924, 1)):
        add(base, "anchor", sign * 4.475, 0.0)
        add(base + 15, "anchor", sign * 1.525, 0.0)
    for base, sign, iris in ((894, -1, 1478), (924, 1, 1477)):
        add(iris, "iris", sign * 3.0, 0.0)
        for j in (3, 6, 8, 9, 12):
            add(base + j, "lid", sign * 3.0, 0.4)
            add(base + 30 - j, "lid", sign * 3.0, -0.4)
    for j in (-4, -2, -1, 1, 2, 4):
        add(1047 + 9 * j, "seam", j * 0.4, -4.0)
        add(1172 - 9 * j, "seam", j * 0.4, -4.08)
    add(838, "corner", -2.0, -4.0)
    add(866, "corner", 2.0, -4.0)
    add(1457, "chin", 0.0, -7.0)
    add(1458, "chin", 0.8, -7.0)
    add(1543, "brow", -3.0, 1.5)
    add(1544, "brow", 3.0, 1.5)
    ids, groups, rest = map(np.asarray, (ids, groups, positions))
    fit = ~np.isin(ids, [894, 909, 924, 939, 1458, 1544])
    monkeypatch.setattr(geometry, "correspondence", lambda *_: (groups, ids, np.arange(len(ids)), fit))

    # Moving only the jaw shifts the lower seam and chin down by one cm.
    displacement = np.zeros_like(rest)
    displacement[np.isin(ids, [1457, 1458, *[1172 - 9 * j for j in (-4, -2, -1, 1, 2, 4)]]), 2] = -1.0
    steps = np.repeat(rest[None], POSE_COUNT, axis=0)
    for i, level in enumerate(LEVELS):
        steps[1 + i * COUNT + JAW] += level * displacement

    def forward(weights):
        return rest + decode(weights)[JAW] * displacement

    xy = np.zeros((20, 1573, 2))
    xy[:, ids, :] = rest[:, [0, 2]] * [10.0, -10.0] + [320.0, 240.0]
    xy[15:, ids, 1] -= displacement[:, 2] * 6.0
    xy[15:, [1477, 1478], :] += [6.0, -2.0]
    quats = np.tile(ROT.as_quat(), (len(xy), 1))
    obs = Observations(steps, None, None, None, xy, quats, HW, FPS)
    return obs, steps, xy, forward


@pytest.mark.parametrize("revised", [True, False])
def test_batch_matches_live_with_feedback(face, revised):
    obs, steps, xy, forward = face
    solver = LandmarkTracker(obs, steps, revised=revised)
    first, _ = solver.run()
    refined, _ = solver.run(np.array([forward(x) for x in first]), first)
    assert first[-1, JAW] > 0.1
    assert np.all(refined[:, CLOSE] <= refined[:, JAW])
    history = (None, None)
    for i, points in enumerate(xy):
        frame = solver.step(points, ROT.as_matrix(), HW, FPS, history=history, feedback=forward)
        np.testing.assert_allclose(frame.first, first[i], atol=1e-10)
        np.testing.assert_allclose(frame.weights, refined[i], atol=1e-10)
        history = frame.history()


def test_held_out_points_and_tongue_do_not_steer_expression(face):
    obs, steps, xy, _ = face
    solver = LandmarkTracker(obs, steps)
    point = xy[-1].copy()
    a = solver.step(point, ROT.as_matrix(), HW, FPS)
    point[obs.obs[obs.test]] += 30.0
    b = solver.step(point, ROT.as_matrix(), HW, FPS, tongue=0.75)
    assert b.weights[TONGUE] == 0.75
    np.testing.assert_equal(a.weights[:TONGUE], b.weights[:TONGUE])
    assert a.refined is None


def test_hidden_iris_decays_toward_rest(face):
    obs, steps, _, _ = face
    solver = LandmarkTracker(obs, steps)
    prior = np.zeros(COUNT)
    prior[GAZE[0]] = 0.7
    direction = solver.motion.direction(0, np.ones(2), prior, 1 / FPS)
    assert direction[0] == pytest.approx(0.7 * np.exp(-1 / FPS / 0.24))
    assert not direction[1:].any()


def test_public_b_accepts_landmarks_without_raw_curve_inference(face, monkeypatch):
    """Drive the real B estimator with a synthetic pose source and a tiny rig."""
    _, steps, xy, forward = face
    model = SimpleNamespace(gpu=object(), names=("unused",), reset=lambda: None)
    rig = SimpleNamespace(steps=steps, sections=None, ids=None, feedback=forward)
    closed = []

    @contextmanager
    def session(repo, *, arkit):
        assert arkit
        try:
            yield None, model, None
        finally:
            closed.append("model")

    @contextmanager
    def use_rig(engine, names):
        try:
            yield rig
        finally:
            closed.append("rig")

    def observe(solver, source, image):
        return SimpleNamespace(values=None, position=np.zeros(3), rotation=ROT, score=1.0)

    monkeypatch.setattr(tracker_base, "tracker_session", session)
    monkeypatch.setattr(arkit52, "landmark_step", observe)
    monkeypatch.setitem(sys.modules, "facetracker.ue.live_rig", SimpleNamespace(LiveRig=use_rig))
    image = np.zeros((*HW, 3), np.uint8)
    with ARKit52Tracker(method="landmark", subtract_neutral=True) as tracker:
        results = []
        for points in xy:
            model.points = points
            result = tracker.step(image, dt=1 / FPS)
            if result is not None:
                results.append(result)
        assert len(results) == 6
        assert results[-1].method == "landmark"
        assert results[-1].as_dict()["jawOpen"] > 0.1
        assert results[-1].values[TONGUE] == 0.0
        tracker.reset()
        assert tracker.step(image, dt=1 / FPS) is None and tracker.state == "calibrating"
    assert closed == ["rig", "model"]
