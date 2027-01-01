"""Immutable settings travel with each displayed or saved frame."""

from dataclasses import dataclass, replace

from ..settings import MODES


@dataclass(frozen=True)
class LiveOptions:
    """A single snapshot travels with the rendered frame, including during pause."""

    mode: str = "original"
    a_subtract: bool = False
    b_subtract: bool = False
    b_shape: bool = True
    refine: bool = True
    revised: bool = True

    @property
    def compare_a(self):
        # Avoid displaying two identical raw A panels when subtraction is off.
        return self.mode != "original" and self.a_subtract

    def toggle(self, key):
        if key == "n":
            mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
            return replace(self, mode=mode, a_subtract=mode != "original")
        field = {"1": "a_subtract", "2": "b_subtract", "3": "b_shape", "b": "refine", "t": "revised"}[
            key
        ]
        return replace(self, **{field: not getattr(self, field)})
