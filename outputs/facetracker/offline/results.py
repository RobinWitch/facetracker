"""Publish observations and test outputs; run after FaceBench has evaluated both routes."""

import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..tracking.channels import COUNT, OUTPUT_KEYS
from ..tracking.geometry import Observations
from ..ue.mesh import mesh
from .data import read_arrays
from .livelink import write_csv


def summarize(items):
    out = {}
    for key, data in items.items():
        x = np.array(data, dtype=float)
        out[key] = {
            "mean": float(x.mean()),
            "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)),
        }
    return out


def score_clip(obs, meshes):
    """Compare each method on the same held-out points after neutral alignment."""
    n = len(obs.y)
    measured = np.arange(n) >= obs.ncal
    if not measured.any():
        raise ValueError("Need more than half a second of tracking")
    masks = {
        "all": obs.test,
        "eye": obs.test & (obs.group == "lid"),
        "mouth": obs.test & np.isin(obs.group, ["lip", "seam"]),
        "brow": obs.test & (obs.group == "brow"),
        "chin": obs.test & (obs.group == "chin"),
    }
    items = {}
    detail = {}
    for key, x in meshes.items():
        uv = obs.px(x) if x is not None else obs.neutral2d
        delta = uv - obs.y
        # Correct the constant offset of each method separately, using only
        # a short pre-roll. The per-point correction is frozen thereafter.
        delta -= np.median(delta[: obs.ncal], axis=0)
        err = np.linalg.norm(delta, axis=2)
        for k, m in masks.items():
            items[key + "_" + k + "_px"] = err[measured][:, m].mean(1)
        nme = 100 * err[:, obs.test].mean(1) / obs.span
        items[key + "_NME_pct"] = nme[measured]
        detail[key + "_NME_pct"] = nme
        if key in ["A", "B0", "B"]:
            ref = meshes["raw"][:, obs.idx]
            v = x[:, obs.idx]
            dmm = np.linalg.norm((v - ref) * 10, axis=2).mean(1)
            items[key + "_raw_face_delta_mm"] = dmm[measured]
            detail[key + "_raw_face_delta_mm"] = dmm
    return items, detail, measured


def _write_livelink(path, weights, data, rotations):
    """Write the Live Link CSV and confirm its 52 consecutive expression columns."""
    valid, fps = data["valid"], float(data["fps"])
    if tuple(data["arkit"]) != OUTPUT_KEYS:
        raise ValueError(f"Invalid channel order for {path.name}")
    if weights.shape != (len(valid), COUNT) or not np.all((weights >= 0) & (weights <= 1)):
        raise ValueError(f"Invalid ARKit coefficients for {path.name}")
    write_csv(path, valid, fps, weights, rotations)
    with path.open(encoding="utf8") as stream:
        rows = list(csv.reader(stream))
    end = 2 + COUNT
    if len(rows) != len(valid) + 1 or not all(len(row) == end + 9 for row in rows):
        raise ValueError(f"Invalid Live Link row count or width in {path.name}")
    if [name.lower() for name in rows[0][2:end]] != [name.lower() for name in data["arkit"]]:
        raise ValueError(f"Invalid channel order in {path.name}")
    np.testing.assert_allclose(
        np.array([r[2:end] for r in rows[1:]], float), weights, atol=6e-8, rtol=0
    )


def export_clip(clip, d, b0, b):
    valid, fps = d["valid"], float(d["fps"])
    rotations = Rotation.from_quat(d["q"])
    rotations = rotations[0].inv() * rotations
    for mode, weights in (("A", d["A"]), ("B", b["B"]), ("B_first", b0["B"])):
        _write_livelink(clip / f"{mode}.csv", weights, d, rotations)
    np.savez_compressed(
        clip / "curves.npz",
        frame=valid,
        fps=fps,
        t_sec=valid / fps,
        raw_names=d["raw_names"],
        raw=d["raw"].astype("f4"),
        arkit_names=d["arkit"],
        A=d["A"].astype("f4"),
        B=b["B"].astype("f4"),
        B_first=b0["B"].astype("f4"),
        rotation_xyzw=d["q"],
        position_cm=d["pos"],
        confidence=d["score"],
    )


def timings(d, first, second):
    return dict(
        MH_inference_ms=d["full_ms"],
        landmark_ms=d["landmark_ms"],
        inverse_ms=d["map_ms"],
        direct_fit_ms=first["B_ms"],
        second_fit_ms=second["refine_ms"],
        tongue_ms=d["tongue_ms"],
        A_front_ms=d["full_ms"] + d["map_ms"] + d["tongue_ms"],
        B0_front_ms=d["landmark_ms"] + first["B_ms"] + d["tongue_ms"],
    )


def evaluate(root, out, landmark_json, num, revised=True):
    out.mkdir(parents=True, exist_ok=True)
    rig, _, s, ids = mesh(root / "steps")
    raw_a = mesh(root / "group_a")[0]
    first = mesh(root / "first")[0]
    second = mesh(root / "second")[0]
    start = 0
    aggregated = {}
    clips = []
    all_rows = []
    for i in range(num):
        d = read_arrays(root / f"track{i}.npz")
        b0 = read_arrays(root / f"init{i}.npz")
        b = read_arrays(root / f"final{i}.npz")
        valid = d["valid"]
        n = len(valid)
        fps = float(d["fps"])
        src = Path(str(d["video_path"]))
        clip = out / f"{i + 1:02}_{src.stem}"
        clip.mkdir(exist_ok=True)
        obs = Observations(rig, s, ids, landmark_json, d["xy"], d["q"], d["hw"], fps)
        meshes = {
            "static": None,
            "raw": raw_a[2 * start : 2 * start + n],
            "A": raw_a[2 * start + n : 2 * start + 2 * n],
            "B0": first[start : start + n],
            "B": second[start : start + n],
        }
        items, detail, measured = score_clip(obs, meshes)
        items.update(timings(d, b0, b))
        for k, x in items.items():
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite measurement {k} in {src.name}")
            aggregated.setdefault(k, []).extend(x)
        for j, r in enumerate(valid):
            all_rows.append(
                {
                    "clip": src.name,
                    "frame_zero_based": int(r),
                    "time_s": float(r / fps),
                    "calibration": int(not measured[j]),
                    "confidence": float(d["score"][j]),
                    **{k: round(float(a[j]), 7) for k, a in detail.items()},
                }
            )
        export_clip(clip, d, b0, b)
        summary = {
            "clip": src.name,
            "fps": fps,
            "decoded": int(d["expected"]),
            "tracked": n,
            "calibration": obs.ncal,
            "scored": int(measured.sum()),
            "metrics": summarize(items),
        }
        print(
            src.name,
            "scored",
            summary["scored"],
            {k: round(float(x.mean()), 4) for k, x in items.items() if "NME" in k},
            flush=True,
        )
        clips.append(summary)
        start += n
    if len(raw_a) != 2 * start or len(first) != start or len(second) != start:
        raise ValueError("Unexpected number of poses returned by FaceBench")
    with (out / "frames.csv").open("w", encoding="utf-8-sig", newline="") as file:
        wr = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        wr.writeheader()
        wr.writerows(all_rows)
    bench = {}
    for step in ("group_a", "first", "second"):
        log = (root / (step + ".log")).read_text(errors="ignore")
        n, seconds = re.findall(r"FACEBENCH (\d+) samples in ([0-9.]+) seconds", log)[-1]
        bench[step] = float(seconds) * 1000 / int(n)
    combined = summarize(aggregated)
    info = dict(
        revised=bool(revised),
        tracked=start,
        scored=sum(c["scored"] for c in clips),
        fit_points=int(obs.fit.sum()),
        test_points=int(obs.test.sum()),
        held_out_tracker_ids=obs.obs[obs.test].tolist(),
        fitting_tracker_ids=obs.obs[obs.fit].tolist(),
        mean_RigLogic_skin_and_xyz_ms=bench,
        metrics=combined,
        clips=clips,
    )
    (out / "metrics.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print("combined", info["tracked"], info["scored"], bench)
    print({k: round(x["mean"], 4) for k, x in combined.items() if "chin_" not in k})
    return info
