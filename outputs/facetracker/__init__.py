"""Monocular face tracking for MetaHuman and ARKit 52 rigs."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .trackers import ARKit52Tracker, MetaHumanTracker, TrackerFrame

__all__ = ["MetaHumanTracker", "ARKit52Tracker", "TrackerFrame"]


def __getattr__(name: str):
    # Keep check_env and CLI help usable before installing the numerical dependencies.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import trackers

    return getattr(trackers, name)
