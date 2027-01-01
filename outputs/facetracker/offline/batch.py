"""Run one B fitting pass per clip. Solve math lives in tracking.landmark."""

import numpy as np

from ..tracking import LandmarkTracker, Observations
from ..tracking.channels import indices
from ..ue.mesh import mesh, write_requests
from .data import read_arrays

REPORT = indices(
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
    "mouthClose",
    "mouthSmileLeft",
    "mouthSmileRight",
    "browInnerUp",
)


def fit_clips(root, landmark_json, num, refine=False, revised=True):
    steps, _, sections, ids = mesh(root / "steps")
    if refine:
        feedback = mesh(root / "first")[0]
    sets = []
    start = 0
    for i in range(num):
        d = read_arrays(root / f"track{i}.npz", "xy", "q", "hw", "fps", "tongue", "arkit")
        obs = Observations(
            steps, sections, ids, landmark_json, d["xy"], d["q"], d["hw"], float(d["fps"])
        )
        tracker = LandmarkTracker(obs, steps, revised=revised)
        tracker.tongue = d["tongue"]
        print("fit, validation, pairs", obs.fit.sum(), obs.test.sum(), len(tracker.pairs))
        n = len(d["xy"])
        if refine:
            prev = read_arrays(root / f"init{i}.npz", "B")["B"]
            coefs, times = tracker.run(feedback[start : start + n], prev)
            np.savez(root / f"final{i}.npz", B=coefs, refine_ms=times)
        else:
            coefs, times = tracker.run()
            np.savez(root / f"init{i}.npz", B=coefs, B_ms=times)
        print(
            i,
            "per frame ms",
            np.percentile(times, [50, 95]),
            "ranges",
            np.percentile(coefs[:, REPORT], (0, 50, 99), axis=0).round(3),
            flush=True,
        )
        start += n
        sets.append(dict(B=coefs, arkit=d["arkit"], raw_names=[]))
    dst = "second" if refine else "first"
    write_requests(root / (dst + ".csv"), sets, ["B"])
