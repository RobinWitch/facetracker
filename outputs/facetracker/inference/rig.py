"""Apply the shipped GUI-to-raw tables in the training control order."""

import json

import numpy as np

from .assets import read_asset


class RigLayout:
    def __init__(self):
        layout = json.loads(read_asset("rig.json"))
        gui, model_gui, self.names = layout["gui"], layout["model_gui"], layout["raw"]
        self.skull = np.asarray(layout["skull"], dtype=np.float64)
        table = np.asarray(layout["mapping"], dtype=np.float32)
        ranges = np.asarray(layout["ranges"], dtype=np.float32)
        if (
            len(gui) != 174
            or len(self.names) != 251
            or self.skull.shape != (265, 3)
            or ranges.shape != (174, 2)
        ):
            raise ValueError("Unexpected rig layout in the bundled rig.json")
        self.ui_order = np.array([model_gui.index(n) for n in gui])
        self.source, self.dest = table[:, :2].astype(int).T
        self.lo, self.hi, self.slope, self.cut = table[:, 2:].T
        self.edge_lo = self.lo == ranges[self.source, 0]
        self.edge_hi = self.hi == ranges[self.source, 1]
        self.wrinkles = [
            self.names.index("CTRL_expressions_noseWrinkleUpper" + side) for side in ("L", "R")
        ]

    def raw_curves(self, gui):
        values = gui[self.ui_order][self.source]
        enabled = ((values >= self.lo) | self.edge_lo) & ((values < self.hi) | self.edge_hi)
        contrib = np.clip(values, self.lo, self.hi) * self.slope + self.cut
        raw = np.bincount(self.dest, weights=np.where(enabled, contrib, 0), minlength=len(self.names))
        raw[self.wrinkles] = 1.0
        return raw
