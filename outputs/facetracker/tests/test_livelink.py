"""Live Link export must work with only the public EpicMonoLive backend."""

import csv

import numpy as np
import pytest
from facetracker.offline.livelink import timecode
from facetracker.offline.results import _write_livelink
from facetracker.tracking.channels import COUNT, INDEX, OUTPUT_KEYS
from scipy.spatial.transform import Rotation


def test_timecode_carry_and_fractional_frames():
    assert timecode(1 / 60) == "00:00:00:00.500"
    assert timecode(3599.999999) == "01:00:00:00.000"
    assert timecode(3723.125) == "01:02:03:03.750"


def test_livelink_gaps_channel_order_and_half_turns(tmp_path):
    data = {"valid": np.array([2, 5]), "fps": 24.0, "arkit": OUTPUT_KEYS}
    weights = np.zeros((2, COUNT))
    weights[1, INDEX["eyeLookInLeft"]] = 0.5
    weights[1, INDEX["eyeLookInRight"]] = 0.5
    weights[1, INDEX["eyeLookUpLeft"]] = 1.0
    rotations = Rotation.from_euler("z", [[0], [90]], degrees=True)
    path = tmp_path / "B.csv"
    _write_livelink(path, weights, data, rotations)
    with path.open(newline="", encoding="utf-8") as stream:
        first, second = csv.DictReader(stream)
    assert first["Timecode"] == "00:00:00:00.000"
    assert second["Timecode"] == "00:00:00:03.750"
    assert second["BlendShapeCount"] == "61" and len(second) == 63
    assert float(second["HeadYaw"]) == 0.5
    assert float(second["LeftEyeYaw"]) == pytest.approx(1 / 12)
    assert float(second["RightEyeYaw"]) == pytest.approx(-1 / 12)
    assert float(second["LeftEyePitch"]) == pytest.approx(25 / 180)
    with pytest.raises(FileExistsError):
        _write_livelink(path, weights, data, rotations)
    with pytest.raises(ValueError, match="channel order"):
        _write_livelink(path, weights, {**data, "arkit": OUTPUT_KEYS[::-1]}, rotations)
