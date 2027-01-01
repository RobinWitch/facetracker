"""On-device face inference. Native dependencies load only when a stream opens."""

from contextlib import contextmanager


@contextmanager
def tracker_session(*, arkit=True, landmarks_only=False):
    """One inference session per stream, shared by all outputs in the live viewer."""
    from .solver import MonoSolver

    model = MonoSolver(landmarks_only=landmarks_only)
    try:
        detector = None
        if arkit:
            from .tongue import TongueDetector

            detector = TongueDetector()
        yield model, detector
    finally:
        model.close()
