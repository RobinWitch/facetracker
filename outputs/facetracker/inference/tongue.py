"""Score a mouth crop with the ExVR tongue model. Temporal filtering is in tracking/tongue.py."""

import cv2
import numpy as np
import onnxruntime as ort

from .assets import read_asset


class TongueDetector:
    """Run the bundled ExVR ONNX classifier on Epic lip landmarks."""

    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            read_asset("tongue_keypoint.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def score(self, bgr, points):
        # Epic's 56-point outer lip loop runs from the image-left corner
        # to the upper lip, opposite corner and lower lip at quarter turns.
        left, top, right, bottom = points[[838, 852, 866, 880]]
        across = right - left
        width_sq = across @ across
        if width_sq < 16**2:
            return 0.0
        down = np.array([-across[1], across[0]])
        height_ratio = (bottom - top) @ down / width_sq
        if not 0.12 < height_ratio < 1.5:
            return 0.0
        steps = np.column_stack((1.13 * across, (height_ratio + 0.25) * down)) / 32
        origin = (top + bottom) / 2 - steps.sum(axis=1) * 15.5
        patch = cv2.warpAffine(
            bgr,
            np.column_stack((steps, origin)),
            (32, 32),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        x = gray.astype(np.float32)[None, None] / 255.0
        (result,) = self.session.run(["classification"], {"mouth_image": x})
        return float(result.item())
