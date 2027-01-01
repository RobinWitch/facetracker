"""DirectML inference with one image upload and a fused D3D12 crop."""

import ctypes as ct
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .assets import NATIVE, read_asset


class GpuModels:
    def __init__(self, *, landmarks_only=False):
        runtime = Path(ort.__file__).resolve().parent / "capi"
        self._ort = ct.WinDLL(str(runtime / "onnxruntime.dll"))
        self._dml = ct.WinDLL(str(runtime / "DirectML.dll"))
        self._lib = ct.CDLL(str(NATIVE / "gpu_tracker.dll"))
        self._handle = ct.c_void_p()
        pointer = ct.c_void_p
        self._lib.gpu_error.argtypes = []
        self._lib.gpu_error.restype = ct.c_char_p
        self._lib.gpu_create.argtypes = [pointer, pointer, ct.POINTER(pointer)]
        self._lib.gpu_load.argtypes = [pointer, ct.c_int, pointer, ct.c_size_t, ct.c_int]
        self._lib.gpu_begin.argtypes = [pointer, ct.c_int, pointer, ct.c_int, ct.c_int, pointer]
        self._lib.gpu_finish.argtypes = [pointer, pointer, ct.c_size_t]
        self._lib.gpu_destroy.argtypes = [pointer]
        self._lib.gpu_destroy.restype = None
        self._check(self._lib.gpu_create(self._ort._handle, self._dml._handle, ct.byref(self._handle)))
        try:
            self._buffers, self._views = [], []
            for i, (asset, shapes) in enumerate(
                (
                    ("HeadPoseTracker", ((1, 1573, 2), (1, 1), (1, 3, 3), (1, 268, 2))),
                    ("GenericRigSolver", ((1, 174),)),
                )
            ):
                if i == 1 and landmarks_only:
                    break
                payload = read_asset(asset + ".onnx")
                self._check(self._lib.gpu_load(self._handle, i, payload, len(payload), 0))
                sizes = [int(np.prod(shape)) for shape in shapes]
                buffer = np.empty(sum(sizes), np.float32)
                self._buffers.append(buffer)
                offset = 0
                views = []
                for size, shape in zip(sizes, shapes, strict=True):
                    views.append(buffer[offset : offset + size].reshape(shape))
                    offset += size
                self._views.append(views)
            affine = np.eye(2, 3, dtype=np.float32)
            blank = np.zeros((8, 8, 3), np.uint8)
            self.landmarks(blank, affine)
            if not landmarks_only:
                self.begin_expression(blank, affine)
                self.expression_result()
        except BaseException:
            self.close()
            raise

    def _check(self, result):
        if not result:
            raise RuntimeError(self._lib.gpu_error().decode("utf-8", errors="replace"))

    def _begin(self, index, image, matrix):
        if not self._handle:
            raise RuntimeError("The GPU tracking session is closed")
        h, w = image.shape[:2]
        affine = np.ascontiguousarray(matrix, dtype=np.float32)
        self._check(
            self._lib.gpu_begin(self._handle, index, image.ctypes.data, w, h, affine.ctypes.data)
        )

    def _finish(self, index):
        buf = self._buffers[index]
        self._check(self._lib.gpu_finish(self._handle, buf.ctypes.data, buf.nbytes))
        return self._views[index]

    def landmarks(self, image, matrix):
        self._begin(0, image, matrix)
        return self._finish(0)

    def begin_expression(self, image, matrix):
        self._begin(1, image, matrix)

    def expression_result(self):
        return self._finish(1)[0]

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.gpu_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()
