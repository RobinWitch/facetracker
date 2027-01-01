"""Check the Windows FaceBench file contract without starting UE."""

import csv

import numpy as np
from facetracker.tracking.channels import COUNT, JAW, OUTPUT_KEYS
from facetracker.ue.mesh import mesh, mesh_session, write_requests


def test_raw_and_arkit_requests_stay_in_clip_order(tmp_path):
    def clip(value):
        weights = np.zeros((1, COUNT))
        weights[0, JAW] = value
        return dict(raw_names=["CTRL_expressions_jawOpen"], arkit=OUTPUT_KEYS, raw=[[value]], A=weights)

    path = tmp_path / "group_a.csv"
    write_requests(path, [clip(0.2), clip(0.8)], ["raw", "A"])
    with path.open(newline="", encoding="ascii") as stream:
        header, *rows = csv.reader(stream)
    assert header == ["kind", *OUTPUT_KEYS, "CTRL_expressions_jawOpen"]
    assert [row[0] for row in rows] == ["raw", "arkit", "raw", "arkit"]
    values = np.array([row[1:] for row in rows], float)
    np.testing.assert_equal(values[:, JAW], [0.0, 0.2, 0.0, 0.8])
    np.testing.assert_equal(values[:, -1], [0.2, 0.0, 0.8, 0.0])


def test_nested_session_releases_only_its_own_mesh(tmp_path):
    prefix = tmp_path / "probe"
    # Header, one section, one triangle and three imported vertex IDs.
    np.array([3, 3, 3, 1, 0, 0, 1, 0, 3, 0, 1, 2, 10, 20, 30], dtype="<i4").tofile(
        prefix.with_suffix(".top")
    )
    expected = np.arange(18, dtype="<f4").reshape(2, 3, 3)
    expected.tofile(prefix.with_suffix(".xyz"))
    with mesh_session():
        outer, triangles, sections, ids = mesh(prefix)
        with mesh_session():
            inner = mesh(prefix)[0]
            np.testing.assert_equal(inner, expected)
        assert inner._mmap.closed
        np.testing.assert_equal(outer, expected)
        np.testing.assert_equal(triangles, [[0, 1, 2]])
        np.testing.assert_equal(ids, [10, 20, 30])
        assert sections[0, 4] == 3
    assert outer._mmap.closed
