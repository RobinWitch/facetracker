"""FaceBench .top metadata, .xyz positions and CSV input for batch evaluation."""

import csv
import weakref
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from ..tracking.channels import COUNT

# A live engine and offline batch may coexist. Only close mappings owned by
# the exiting context, including when another mesh_session is nested inside.
_mappings = ContextVar("facebench_mappings", default=None)


@contextmanager
def mesh_session():
    """Release Windows file mappings before the scratch directory is removed."""
    handles = []
    token = _mappings.set(handles)
    try:
        yield
    finally:
        _mappings.reset(token)
        for ref in reversed(handles):
            handle = ref()
            if handle is not None and not handle.closed:
                handle.close()


def mesh(prefix):
    """Return [frame, vertex, xyz], triangles, render sections and import IDs."""
    data = np.fromfile(str(prefix) + ".top", "<i4")
    nv, nt, ni, ns = map(int, data[:4])
    sections = data[4 : 4 + ns * 5].reshape(ns, 5)
    faces = data[4 + ns * 5 : 4 + ns * 5 + nt].reshape(-1, 3)
    ids = data[4 + ns * 5 + nt :]
    if len(ids) != ni:
        raise ValueError(f"Invalid topology in {prefix}.top")
    vertices = np.memmap(str(prefix) + ".xyz", dtype="<f4", mode="r").reshape(-1, nv, 3)
    handles = _mappings.get()
    if handles is not None:
        handles.append(weakref.ref(vertices._mmap))
    return vertices, faces, sections, ids


def write_requests(path, tracks, methods):
    """Preserve clip-major order, followed by one block per method."""
    raw_names = tracks[0]["raw_names"]
    with path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(["kind", *tracks[0]["arkit"], *raw_names])
        for clip in tracks:
            if not np.array_equal(clip["raw_names"], raw_names):
                raise ValueError("All clips in a FaceBench batch must use identical raw controls")
            for key in methods:
                for values in clip[key]:
                    if key == "raw":
                        writer.writerow(["raw", *([0] * COUNT), *values])
                    else:
                        writer.writerow(["arkit", *values, *([0] * len(raw_names))])
