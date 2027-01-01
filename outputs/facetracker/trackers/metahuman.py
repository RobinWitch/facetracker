"""MetaHuman output. The 174 GUI controls are internal to the Epic model."""

from .base import ImageTracker


class MetaHumanTracker(ImageTracker):
    """BGR → GenericRigSolver → 251 CTRL_expressions_* controls and head pose.

    The model supplies raw control order and temporal filtering. No ARKit
    projection, tongue override, neutral subtraction or white-mesh evaluation.
    """

    format = "metahuman"

    def _start(self, resources, detector):
        self.names = tuple(self._model.names)
        if len(self.names) != 251 or len(set(self.names)) != 251:
            raise ValueError("Expected 251 distinct MetaHuman raw controls")

    def _weights(self, face, image, dt):
        return face.values
