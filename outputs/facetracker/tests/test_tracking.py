"""Small numerical checks. No user clips, camera, DirectML or UE needed."""

import numpy as np
import pytest
from facetracker.live.options import LiveOptions
from facetracker.tracking import CurveTracker, RestCoefficients, TongueFilter
from facetracker.tracking.basis import LEVELS, POSE_COUNT, make_steps
from facetracker.tracking.channels import CLOSE, COUNT, INDEX, JAW, PUCKER, TONGUE
from facetracker.tracking.curve import correct_a, lip_evidence
from facetracker.tracking.landmark import decode, to_native


def test_curve_names_are_bound_once_and_missing_channels_are_zero():
    tracker = CurveTracker(["unused", "CTRL_expressions_eyeBlinkL", "CTRL_expressions_jawOpen"])
    result = tracker.solve([9.0, 0.3, 0.7], tongue=0.6)
    expected = np.zeros(COUNT)
    expected[[INDEX["eyeBlinkLeft"], JAW, TONGUE]] = [0.3, 0.7, 0.6]
    np.testing.assert_allclose(result, expected, atol=1e-7)
    with pytest.raises(ValueError):
        tracker.solve([0.0, 1.0])
    with pytest.raises(ValueError):
        tracker.solve([0.0, np.nan, 0.2])


def test_pucker_correction_respects_jaw_and_tongue():
    raw = {
        f"mouthlips{name}{side}": 1.0
        for side in ("ul", "ur", "dl", "dr")
        for name in ("purse", "towards")
    }
    assert lip_evidence(raw) == 1.0
    open_funnel = dict(raw, **{f"mouthfunnel{side}": 0.752 for side in ("ul", "ur", "dl", "dr")})
    assert lip_evidence(open_funnel) == 0.0
    weights = np.zeros(COUNT)
    weights[[JAW, CLOSE, PUCKER, TONGUE]] = [0.87, 0.08, 0.61, 0.3]
    before = weights.copy()
    closed = correct_a(weights, lip_evidence(raw))
    assert weights[CLOSE] < closed[CLOSE] <= closed[JAW]
    assert closed[PUCKER] > weights[PUCKER]
    np.testing.assert_array_equal(before, weights)
    np.testing.assert_array_equal(closed[[JAW, TONGUE]], weights[[JAW, TONGUE]])
    np.testing.assert_array_equal(weights, correct_a(weights, lip_evidence(open_funnel)))


def test_rest_only_rescales_gaze_and_bounds_seal():
    rest = np.zeros(COUNT)
    gaze = INDEX["eyeLookInLeft"]
    rest[[gaze, JAW]] = [0.2, 0.1]
    values = RestCoefficients([rest])
    frame = np.zeros(COUNT)
    frame[[gaze, JAW, CLOSE]] = [1.0, 0.25, 0.20]
    old = values.apply(frame)
    new = values.apply(frame, preserve_gaze=True)
    assert old[gaze] == pytest.approx(0.8)
    assert new[gaze] == 1.0
    assert new[CLOSE] == new[JAW] == pytest.approx(0.15)
    np.testing.assert_array_equal(np.delete(old, gaze), np.delete(new, gaze))
    np.testing.assert_array_equal(values.apply(rest, preserve_gaze=True), np.zeros(COUNT))


def test_neutral_and_algorithm_switches_are_independent():
    options = LiveOptions()
    assert options.b_shape and options.revised
    for key in "123bt":
        assert options.toggle(key).toggle(key) == options
    assert options.toggle("n").compare_a
    assert options.toggle("n").toggle("n").toggle("n") == options
    assert options.toggle("2").b_shape
    assert not options.toggle("3").b_subtract


def test_calibration_rows_match_all_derivative_blocks(tmp_path):
    path = tmp_path / "steps.csv"
    make_steps(path, raw_names=["CTRL_expressions_jawOpen"])
    poses = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, COUNT + 2))
    assert poses.shape == (POSE_COUNT, COUNT + 1)
    assert not poses[0].any() and not poses[:, -1].any()
    for i, level in enumerate(LEVELS):
        expected = np.eye(COUNT) * level
        expected[CLOSE, JAW] = level
        start = 1 + i * COUNT
        np.testing.assert_equal(poses[start : start + COUNT, :COUNT], expected)


def test_jaw_convention_is_round_trip():
    rng = np.random.default_rng(17)
    weights = rng.random((100, COUNT))
    weights[:, CLOSE] *= weights[:, JAW]
    np.testing.assert_allclose(to_native(decode(weights)), weights, atol=1e-14)


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_tongue_holds_one_missing_score_and_resets_on_lip_contact(fps):
    class Detector:
        def score(self, image, points):
            return image

    filt = TongueFilter(Detector())
    points = np.zeros((1573, 2))
    points[[1181, 1163], 1] = 10.0
    for _ in range(fps):
        filt.step(0.99, points, 100, 1 / fps)
    assert filt.step(0.0, points, 100, 1 / fps) > 0.94
    points[:] = 0.0
    assert filt.step(0.99, points, 100, 1 / fps) == 0.0
