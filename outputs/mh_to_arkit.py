# -*- coding: utf-8 -*-
"""MetaHuman AnimSequence or raw curve CSV -> ARKit-style weights. No pip packages.

UE: select one or more face AnimSequences in the Content Browser and execute
this file with the Python Editor Script Plugin. Look in Saved/ARKit52.
CLI: python mh_to_arkit.py input.csv [output.csv] [--fps 30] [--mouth-close zero]
Import: weights = solve_frame({"CTRL_expressions_jawOpen": 0.5})

The 51-dimensional fit is in raw control space, not mesh space. mouthClose is
a separate proxy. These are not native Apple capture measurements.
"""
import argparse
import csv
import math
from pathlib import Path

MOUTH_CLOSE = "proxy"  # change to "zero" for an explicit placeholder
PA_PATH = "/MetaHumanCharacter/Face/ARKit/PA_MetaHuman_ARKit_Mapping"
PREFIX = "ctrl_expressions_"
LIPS = tuple("mouthlipstogether" + side for side in ("ul", "ur", "dl", "dr"))

# Sparse calibration. Keys are ARKit-style names. Each inner dict gives
# nonzero raw-control deltas relative to Default (prefix omitted).
# Measured from local UE 5.8.1 AS samples, checked against the additive PA.
REFERENCE = {'eyeBlinkLeft': {'eyeBlinkL': 1.0},
 'eyeLookDownLeft': {'eyeLookDownL': 1.0},
 'eyeLookInLeft': {'eyeLookRightL': 1.0},
 'eyeLookOutLeft': {'eyeLookLeftL': 1.0},
 'eyeLookUpLeft': {'eyeLookUpL': 1.0},
 'eyeSquintLeft': {'eyeSquintInnerL': 1.0},
 'eyeWideLeft': {'eyeWidenL': 1.0},
 'eyeBlinkRight': {'eyeBlinkR': 1.0},
 'eyeLookDownRight': {'eyeLookDownR': 1.0},
 'eyeLookInRight': {'eyeLookLeftR': 1.0},
 'eyeLookOutRight': {'eyeLookRightR': 1.0},
 'eyeLookUpRight': {'eyeLookUpR': 1.0},
 'eyeSquintRight': {'eyeSquintInnerR': 1.0},
 'eyeWideRight': {'eyeWidenR': 1.0},
 'jawForward': {'jawFwd': 0.9990000128746033},
 'jawLeft': {'jawLeft': 1.0},
 'jawRight': {'jawRight': 1.0},
 'jawOpen': {'jawOpen': 1.0},
 'mouthFunnel': {'mouthFunnelUL': 1.0, 'mouthFunnelUR': 1.0, 'mouthFunnelDL': 1.0, 'mouthFunnelDR': 1.0},
 'mouthPucker': {'mouthLipsPurseUL': 1.0,
                 'mouthLipsPurseUR': 1.0,
                 'mouthLipsPurseDL': 1.0,
                 'mouthLipsPurseDR': 1.0,
                 'mouthLipsTowardsUL': 0.41200000047683716,
                 'mouthLipsTowardsUR': 0.41200000047683716,
                 'mouthLipsTowardsDL': 0.41200000047683716,
                 'mouthLipsTowardsDR': 0.41200000047683716,
                 'mouthFunnelUL': 0.7519999742507935,
                 'mouthFunnelUR': 0.7519999742507935,
                 'mouthFunnelDL': 0.7519999742507935,
                 'mouthFunnelDR': 0.7519999742507935},
 'mouthLeft': {'mouthLeft': 1.0},
 'mouthRight': {'mouthRight': 1.0},
 'mouthSmileLeft': {'mouthCornerPullL': 1.0},
 'mouthSmileRight': {'mouthCornerPullR': 1.0, 'mouthDimpleR': 0.003000000026077032},
 'mouthFrownLeft': {'mouthCornerDepressL': 1.0},
 'mouthFrownRight': {'mouthCornerDepressR': 1.0},
 'mouthDimpleLeft': {'mouthDimpleL': 1.0},
 'mouthDimpleRight': {'mouthDimpleR': 1.0},
 'mouthStretchLeft': {'mouthStretchL': 1.0},
 'mouthStretchRight': {'mouthStretchR': 1.0},
 'mouthRollLower': {'mouthUpperLipRollInL': 0.49900001287460327,
                    'mouthUpperLipRollInR': 0.49900001287460327,
                    'mouthLowerLipRollInL': 1.0,
                    'mouthLowerLipRollInR': 1.0},
 'mouthRollUpper': {'mouthUpperLipRollInL': 0.9980000257492065,
                    'mouthUpperLipRollInR': 0.9980000257492065},
 'mouthShrugLower': {'jawChinRaiseDL': 1.0, 'jawChinRaiseDR': 1.0},
 'mouthShrugUpper': {'jawChinRaiseUL': 1.0, 'jawChinRaiseUR': 1.0},
 'mouthPressLeft': {'mouthPressUL': 1.0, 'mouthPressDL': 1.0},
 'mouthPressRight': {'mouthPressUR': 1.0, 'mouthPressDR': 1.0},
 'mouthLowerDownLeft': {'mouthLowerLipDepressL': 1.0},
 'mouthLowerDownRight': {'mouthLowerLipDepressR': 1.0},
 'mouthUpperUpLeft': {'mouthUpperLipRaiseL': 1.0},
 'mouthUpperUpRight': {'mouthUpperLipRaiseR': 1.0},
 'browDownLeft': {'browDownL': 1.0, 'browLateralL': 0.03099999949336052},
 'browDownRight': {'browDownR': 1.0, 'browLateralL': 0.03099999949336052},
 'browInnerUp': {'browLateralL': 1.0, 'browLateralR': 1.0, 'browRaiseInL': 1.0, 'browRaiseInR': 1.0},
 'browOuterUpLeft': {'browLateralL': 0.03099999949336052, 'browRaiseInL': 1.0, 'browRaiseOuterL': 1.0},
 'browOuterUpRight': {'browLateralL': 0.03099999949336052, 'browRaiseInR': 1.0, 'browRaiseOuterR': 1.0},
 'cheekPuff': {'browLateralL': 0.03099999949336052,
               'mouthCheekBlowL': 1.0,
               'mouthCheekBlowR': 1.0,
               'mouthLipsBlowL': 1.0,
               'mouthLipsBlowR': 1.0},
 'cheekSquintLeft': {'browLateralL': 0.03099999949336052, 'eyeCheekRaiseL': 1.0},
 'cheekSquintRight': {'browLateralL': 0.03099999949336052, 'eyeCheekRaiseR': 1.0},
 'noseSneerLeft': {'browLateralL': 0.03099999949336052,
                   'noseWrinkleL': 1.0,
                   'tongueRollDown': -0.004889935255050659},
 'noseSneerRight': {'browLateralL': 0.03099999949336052, 'noseWrinkleR': 1.0},
 'tongueOut': {'browLateralL': 0.03099999949336052,
               'tongueDown': 0.8259999752044678,
               'tongueRight': 0.07000000029802322,
               'tongueOut': 0.7689999938011169,
               'tongueRollDown': 0.24731922149658203,
               'tongueWide': 0.628000020980835}}

KEYS = tuple(REFERENCE)
OUTPUT_KEYS = KEYS[:18] + ("mouthClose",) + KEYS[18:]
assert len(OUTPUT_KEYS) == 52 and OUTPUT_KEYS[17] == "jawOpen"


def _control(label):
    name = str(label).strip().lower()
    if name.startswith(("ctrl_expressions_", "ctrl_expressions.")):
        return name[len(PREFIX):]
    return None


def _clip(x):
    return 0.0 if x < 0 else (1.0 if x > 1 else x)


class Projector:
    """Box-constrained least squares by cyclic coordinate minimization."""

    def __init__(self, basis):
        self.cols = [{k.lower(): v for k, v in basis[name].items()} for name in KEYS]
        self.names = set().union(*self.cols)
        self.inputs = self.names.union(LIPS)
        self.direct, self.coupled = [], []
        # Precompute A^T A once. Most controls have no interactions.
        for i, col in enumerate(self.cols):
            norm2 = sum(v*v for v in col.values())
            if norm2 < 1e-12:
                raise ValueError("No basis vector for " + KEYS[i])
            cross = []
            for j, other in enumerate(self.cols):
                dot = sum(v * other.get(k, 0.0) for k, v in col.items())
                if j != i and abs(dot) > 1e-14:
                    cross.append((j, dot / norm2))
            self.direct.append(tuple((k, v / norm2) for k, v in col.items()))
            if cross:
                self.coupled.append((i, cross))

    def bind(self, labels):
        # An absent UE animation track contributes its zero delta.
        bound = {}
        for label in labels:
            key = _control(label)
            if key in self.inputs:
                if key in bound:
                    raise ValueError("Duplicate input curve: " + str(label))
                bound[key] = label
        if not self.names.intersection(bound):
            raise ValueError("No supported CTRL_expressions_* float curves. Choose a face AnimSequence.")
        return bound

    def solve(self, y, mouth_close=MOUTH_CLOSE):
        if not all(math.isfinite(v) for v in y.values()):
            raise ValueError("Non-finite curve value")
        rhs = [sum(w * y.get(k, 0.0) for k, w in col) for col in self.direct]
        x = [_clip(a) for a in rhs]
        for _ in range(100):
            step = 0.0
            for i, cross in self.coupled:
                new = _clip(rhs[i] - sum(w*x[j] for j, w in cross))
                step = max(step, abs(new - x[i]))
                x[i] = new
            if step < 1e-10:
                break
        else:
            raise ArithmeticError("Bounded least-squares iteration failed to converge")
        # In ABP_MH_LiveLink, lipsTogether = clamp(safeDivide(close, jaw), 0, 1).
        # Inverting it is ambiguous at saturation. In an independent MHA solve,
        # the controls do not necessarily obey this relationship at all.
        if mouth_close == "proxy":
            close = x[17] * _clip(sum(y.get(k, 0.0) for k in LIPS) / 4.0)
        elif mouth_close == "zero":
            close = 0.0
        else:
            raise ValueError("mouth_close must be proxy or zero")
        return x[:18] + [close] + x[18:]

    def coverage(self, bound):
        n = len(self.names.intersection(bound))
        lips = sum(k in bound for k in LIPS)
        return (f"{n}/{len(self.names)} basis controls, {lips}/4 lipsTogether controls. "
                "Missing tracks use zero. mouthClose is not a fitted pose.")


DEFAULT = Projector(REFERENCE)


def solve_frame(curves, mouth_close=MOUTH_CLOSE):
    """Convert a dict of prefixed raw control names to 52 lowerCamelCase weights."""
    labels = DEFAULT.bind(curves)
    y = {k: float(curves[label]) for k, label in labels.items()}
    return dict(zip(OUTPUT_KEYS, DEFAULT.solve(y, mouth_close)))


def _write(path, rows):
    # Never overwrite a previous export. Discard only our own incomplete file.
    out = path.open("x", encoding="utf-8", newline="")
    try:
        with out:
            writer = csv.writer(out)
            writer.writerow(("frame", "time_seconds", *OUTPUT_KEYS))
            count = 0
            for frame, time_s, values in rows:
                writer.writerow((frame, time_s, *(format(v, ".9g") for v in values)))
                count += 1
            if not count:
                raise ValueError("No frames to export")
            return count
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _available(folder, stem):
    path = folder / (stem + "_ARKit52.csv")
    i = 1
    while path.exists():
        path = folder / (stem + f"_ARKit52_{i}.csv")
        i += 1
    return path


def convert_csv(source, destination=None, fps=None, mouth_close=MOUTH_CLOSE):
    source = Path(source)
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("FPS must be positive")
    path = Path(destination) if destination else _available(source.parent, source.stem)
    with source.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        labels = DEFAULT.bind(header)
        indices = {k: header.index(n) for k, n in labels.items()}
        meta = {name.strip().lower(): i for i, name in enumerate(header)}
        print(DEFAULT.coverage(labels), "mouthClose:", mouth_close)

        def rows():
            n = 0
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"Wrong number of values at line {reader.line_num}")
                try:
                    frame = int(row[meta["frame"]]) if "frame" in meta else n
                    seconds = float(row[meta["time_seconds"]]) if "time_seconds" in meta else None
                    if seconds is None and fps:
                        seconds = frame / fps
                    if seconds is not None and not math.isfinite(seconds):
                        raise ValueError("Invalid time")
                    values = DEFAULT.solve({k: float(row[i]) for k, i in indices.items()}, mouth_close)
                except ValueError as exc:
                    raise ValueError(f"Line {reader.line_num}: {exc}") from exc
                yield frame, (seconds if seconds is not None else ""), values
                n += 1
        count = _write(path, rows())
    return path, count


def projector_from_ue(u):
    """Re-sample the installed PA's named source frames when available."""
    if "MetaHumanCharacter" not in u.PluginBlueprintLibrary.get_enabled_plugin_names():
        u.log("Using built-in 5.8.1 calibration (MetaHuman Creator PA unavailable).")
        return DEFAULT
    pa = u.load_asset(PA_PATH)
    if not pa:
        u.log_warning("Could not load the PA. Using built-in 5.8.1 calibration.")
        return DEFAULT
    seq = pa.get_editor_property("source_animation")
    names = [str(n).lower() for n in pa.get_pose_names()]
    al = u.AnimationLibrary
    if not pa.get_editor_property("additive_pose") or not seq or al.get_num_keys(seq) != len(names):
        raise ValueError("Unexpected mapping PA or source animation")
    t0 = al.get_time_at_frame(seq, names.index(str(pa.get_base_pose_name()).lower()))
    samples = {k: al.get_time_at_frame(seq, names.index(k.lower())) for k in KEYS}
    basis = {k: {} for k in KEYS}
    for raw in al.get_animation_curve_names(seq, u.RawCurveTrackTypes.RCT_FLOAT):
        key = _control(raw)
        if key is None:
            continue
        base = al.get_float_value_at_time(seq, raw, t0)
        for k, t in samples.items():
            delta = al.get_float_value_at_time(seq, raw, t) - base
            if abs(delta) > 1e-6:
                basis[k][key] = delta
    model = Projector(basis)
    if model.cols != DEFAULT.cols:
        u.log_warning("The installed PA/AS basis differs from the reference. Using the installed basis.")
    u.log(f"ARKit52: {len(names)} poses, {len(model.cols)} fitted, {len(model.names)} active curves.")
    return model


def export_ue(assets=None, folder=None):
    """Export selected AnimSequences, or pass a list of unreal.AnimSequence objects."""
    import unreal as u
    if assets is None:
        assets = u.EditorUtilityLibrary.get_selected_assets()
    sequences = [a for a in assets if isinstance(a, u.AnimSequence)]
    if not sequences:
        raise ValueError("Select one or more MetaHuman face AnimSequences in Content Browser first.")
    folder = Path(folder) if folder else Path(u.Paths.convert_relative_path_to_full(
        u.Paths.project_saved_dir())) / "ARKit52"
    folder.mkdir(parents=True, exist_ok=True)
    al = u.AnimationLibrary
    model = projector_from_ue(u)
    paths = []
    for seq in sequences:
        path = _available(folder, seq.get_name())
        try:
            bound = model.bind(al.get_animation_curve_names(seq, u.RawCurveTrackTypes.RCT_FLOAT))
        except ValueError as exc:
            u.log_warning(f"{seq.get_name()}: {exc}")
            continue
        u.log(f"{seq.get_name()}: {model.coverage(bound)} mouthClose: {MOUTH_CLOSE}")
        n = al.get_num_keys(seq)  # includes the last sampled key
        with u.ScopedSlowTask(n, "Exporting " + seq.get_name()) as task:
            task.make_dialog(True)

            def rows():
                for i in range(n):
                    if i % 32 == 0:
                        if task.should_cancel():
                            raise InterruptedError("Export cancelled")
                        task.enter_progress_frame(min(32, n - i))
                    t = al.get_time_at_frame(seq, i)
                    y = {k: al.get_float_value_at_time(seq, raw, t) for k, raw in bound.items()}
                    yield i, t, model.solve(y)
            try:
                count = _write(path, rows())
            except InterruptedError:
                u.log_warning("Cancelled. Completed exports were kept.")
                return paths
        paths.append(path)
        u.log(f"ARKit52: wrote {count} frames to {path}")
    if not paths:
        raise ValueError("No usable face sequences.")
    return paths


def _main():
    try:
        import unreal
    except ModuleNotFoundError:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("source", type=Path)
        parser.add_argument("destination", nargs="?", type=Path)
        parser.add_argument("--fps", type=float, help="Only used if time_seconds is absent")
        parser.add_argument("--mouth-close", choices=("proxy", "zero"), default=MOUTH_CLOSE)
        args = parser.parse_args()
        path, count = convert_csv(args.source, args.destination, args.fps, args.mouth_close)
        print(f"{count} frames -> {path}")
    else:
        export_ue()


if __name__ == "__main__":
    _main()
