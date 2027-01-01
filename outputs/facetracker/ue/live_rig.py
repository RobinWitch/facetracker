"""Windows shared-memory client for UE's FaceBench live commandlet."""

import contextlib
import mmap
import os
import subprocess
import tempfile
import time
import uuid
from enum import IntEnum
from pathlib import Path

import numpy as np
import win32event

from ..settings import WORK
from ..tracking.basis import POSE_COUNT, make_steps
from ..tracking.channels import COUNT
from .mesh import mesh, mesh_session
from .project import commandlet, ensure_project

# These constants mirror FLiveChannel in FaceBench.cpp.
HEADER_BYTES = 64
SLOTS = 3
COEFFICIENT_CAPACITY = 512
VERTEX_CAPACITY = 50000
VERTEX_OFFSET = HEADER_BYTES + SLOTS * COEFFICIENT_CAPACITY * 4
SHARED_BYTES = VERTEX_OFFSET + SLOTS * VERTEX_CAPACITY * 12
RAW_SLOT, A_SLOT, B_SLOT = 1, 2, 4
NO_CONSOLE = subprocess.CREATE_NO_WINDOW


class Header(IntEnum):
    """32-bit words shared with ELiveHeader in FaceBench.cpp."""

    READY = 0
    VERTEX_COUNT = 1
    RAW_COUNT = 2
    CACHED_SKIN = 3
    REQUEST_MASK = 4
    REQUEST_ID = 5
    RESPONSE_ID = 6


class LiveRig:
    """A blocking request returns three arrays sharing a single buffer. Use before the next request."""

    def __init__(self, engine, raw_names):
        self.engine = engine
        self.names = list(raw_names)
        if len(self.names) > COEFFICIENT_CAPACITY:
            raise ValueError("The number of raw controls exceeds the FaceBench shared buffer")
        self.seq = 0
        self.process = self.view = None
        self.stack = contextlib.ExitStack()

    def __enter__(self):
        try:
            self.start()
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *exc):
        self.close()

    def start(self):
        project = ensure_project(self.engine)
        # Only the built-in calibration poses are exchanged via files, never camera data.
        tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=WORK, prefix="live_")))
        csv = tmp / "rig.csv"
        make_steps(csv, raw_names=self.names)
        tag = "FaceBench_" + uuid.uuid4().hex
        self.view = mmap.mmap(-1, SHARED_BYTES, tagname=tag)
        self.header = np.ndarray((HEADER_BYTES // 4,), "<i4", buffer=self.view)
        self.weights = np.ndarray(
            (SLOTS, COEFFICIENT_CAPACITY), "<f4", buffer=self.view, offset=HEADER_BYTES
        )
        self.header.fill(0)
        self.req = win32event.CreateEvent(None, False, False, tag + "_in")
        self.done = win32event.CreateEvent(None, False, False, tag + "_out")
        args = commandlet(
            self.engine,
            project,
            csv,
            tmp / "rig",
            WORK / "live_ue.log",
            f"-LiveChannel={tag}",
            f"-LiveOwner={os.getpid()}",
        )
        self.process = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=NO_CONSOLE,
        )
        self.wait(115)
        if (
            self.header[Header.READY] != 1
            or self.header[Header.RAW_COUNT] != len(self.names)
            or not 0 < self.header[Header.VERTEX_COUNT] <= VERTEX_CAPACITY
        ):
            raise RuntimeError("Unexpected UE live buffer layout.")
        self.xyz = np.ndarray(
            (SLOTS, int(self.header[Header.VERTEX_COUNT]), 3),
            "<f4",
            buffer=self.view,
            offset=VERTEX_OFFSET,
        )
        with mesh_session():
            v, self.tri, self.sections, self.ids = mesh(tmp / "rig")
            self.steps = np.array(v)
        if self.steps.shape != (POSE_COUNT, self.header[Header.VERTEX_COUNT], 3):
            raise RuntimeError(f"Unexpected rig probe shape: {self.steps.shape}")
        (tmp / "rig.xyz").unlink()
        print(
            "UE ready",
            "cached skin" if self.header[Header.CACHED_SKIN] else "standard skin",
            self.header[Header.VERTEX_COUNT],
            "vertices",
            self.header[Header.RAW_COUNT],
            "raw channels",
            flush=True,
        )

    def wait(self, timeout):
        end = time.monotonic() + timeout
        while win32event.WaitForSingleObject(self.done, 100) != win32event.WAIT_OBJECT_0:
            status = self.process.poll()
            if status is not None:
                raise RuntimeError(f"UE exited with code {status}. Check {WORK / 'live_ue.log'}")
            if time.monotonic() > end:
                raise TimeoutError(f"UE did not respond. Check {WORK / 'live_ue.log'}")

    def feedback(self, first):
        """Provide B's first-pass vertices for immediate in-process refinement."""
        return self.evaluate(None, None, first)[2]

    def evaluate(self, raw, a, b):
        if raw is not None:
            self.weights[0, : len(self.names)] = raw
            self.weights[1, :COUNT] = a
        self.weights[2, :COUNT] = b
        return self._evaluate_mask(RAW_SLOT | A_SLOT | B_SLOT if raw is not None else B_SLOT)

    def evaluate_pair(self, a, b):
        """Evaluate two ARKit poses in one UE round trip. The buffer is shared."""
        self.weights[1, :COUNT] = a
        self.weights[2, :COUNT] = b
        return self._evaluate_mask(A_SLOT | B_SLOT)[1:3]

    def evaluate_comparison(self, a, adjusted, b):
        """Use only the two ARKit slots, preserving B and the original A for display."""
        self.evaluate_pair(a, b)
        self.xyz[0] = self.xyz[1]
        self.weights[1, :COUNT] = adjusted
        return self._evaluate_mask(A_SLOT)

    def _evaluate_mask(self, mask):
        self.seq += 1
        self.header[Header.REQUEST_MASK] = mask
        self.header[Header.REQUEST_ID] = self.seq
        win32event.SetEvent(self.req)
        self.wait(5)
        if self.header[Header.RESPONSE_ID] != self.seq:
            raise RuntimeError("UE batch and camera frame are out of sync.")
        return self.xyz

    def close(self):
        if self.process and self.process.poll() is None:
            self.header[Header.REQUEST_MASK] = 0
            win32event.SetEvent(self.req)
            try:
                self.process.wait(7)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait()
        self.xyz = self.weights = self.header = None
        if self.view is not None:
            self.view.close()
        for key in ("req", "done"):
            event = getattr(self, key, None)
            if event is not None:
                event.Close()
                setattr(self, key, None)
        self.stack.close()
