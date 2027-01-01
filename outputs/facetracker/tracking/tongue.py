"""Time filtering for the optional mouth classifier shared by A and B."""

import math
from statistics import median

import numpy as np


class TongueFilter:
    def __init__(self, detector):
        self.detector = detector
        self.reset()

    def reset(self):
        self.active = False
        self.older = self.previous = self.value = 0.0
        self.score = math.nan

    def step(self, image, points, span, dt):
        gap = np.linalg.norm((points[1181] + points[1163] - points[1038] - points[1056]) * 0.5)
        opening = gap / span if span > 12 else 0.0
        # A definite lip seal overrides any history, even a high classifier score.
        if not math.isfinite(opening) or opening <= 0.01:
            self.reset()
            return 0.0

        threshold = 0.02 if self.active else 0.035
        self.score = self.detector.score(image, points) if opening > threshold else math.nan
        score = self.score if math.isfinite(self.score) else 0.0
        if self.active:
            # One bad crop must not start a retraction and force a new onset.
            confidence = median((self.older, self.previous, score))
            if confidence <= 0.80:
                # Even with alternating misses, require two consecutive lows to stop.
                confidence = max(self.previous, score)
            self.active = confidence > 0.80
        else:
            # Preserve the original two consecutive high scores to start.
            self.active = min(self.previous, score) >= 0.85
            confidence = score
        self.older, self.previous = self.previous, score

        target = min(1.0, max(0.25, (confidence - 0.8) / 0.2)) if self.active else 0.0
        tau = 0.045 if self.active else 0.012
        self.value += (target - self.value) * (1 - math.exp(-dt / tau))
        if not self.active and self.value < 0.02:
            self.value = 0.0
        return self.value
