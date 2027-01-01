"""Historical rule-based reference for the diagnostic NPZ only."""

import numpy as np

from ..tracking.channels import INDEX, OUTPUT_KEYS


class ARKitMapper:
    """Construct once from MonoSolver.names or the names in a legacy JSONL header."""

    def __init__(self, names):
        raw = {name.removeprefix("CTRL_expressions_"): i for i, name in enumerate(names)}
        if len(raw) != len(names):
            raise ValueError("Duplicate MetaHuman control name")
        self._matrix = np.zeros((len(OUTPUT_KEYS), len(names)))

        def bind(target, *sources, scale=1.0):
            for source in sources:
                if source not in raw:
                    raise ValueError(f"Missing MetaHuman control CTRL_expressions_{source}")
                self._matrix[INDEX[target], raw[source]] = scale / len(sources)

        for side, suffix in (("Left", "L"), ("Right", "R")):
            for target, source in (
                ("eyeBlink", "eyeBlink"),
                ("eyeLookDown", "eyeLookDown"),
                ("eyeLookUp", "eyeLookUp"),
                ("eyeSquint", "eyeSquintInner"),
                ("eyeWide", "eyeWiden"),
                ("mouthSmile", "mouthCornerPull"),
                ("mouthFrown", "mouthCornerDepress"),
                ("mouthDimple", "mouthDimple"),
                ("mouthStretch", "mouthStretch"),
                ("mouthLowerDown", "mouthLowerLipDepress"),
                ("mouthUpperUp", "mouthUpperLipRaise"),
                ("browDown", "browDown"),
                ("browOuterUp", "browRaiseOuter"),
                ("cheekSquint", "eyeCheekRaise"),
                ("noseSneer", "noseWrinkle"),
            ):
                bind(target + side, source + suffix)
            # Both rigs name the performer's eyes. Looking in means looking at the nose.
            opposite = "Right" if side == "Left" else "Left"
            bind("eyeLookIn" + side, "eyeLook" + opposite + suffix)
            bind("eyeLookOut" + side, "eyeLook" + side + suffix)
            bind("mouthPress" + side, "mouthPressU" + suffix, "mouthPressD" + suffix)
        for name in ("jawLeft", "jawRight", "jawOpen", "mouthLeft", "mouthRight"):
            bind(name, name)
        bind("jawForward", "jawFwd", scale=1 / 0.999)
        bind("tongueOut", "tongueOut", scale=1 / 0.769)
        for target, source in (
            ("mouthClose", "mouthLipsTogether"),
            ("mouthPucker", "mouthLipsPurse"),
            ("mouthFunnel", "mouthFunnel"),
        ):
            bind(target, *(source + part for part in ("UL", "UR", "DL", "DR")))
        bind("mouthRollLower", "mouthLowerLipRollInL", "mouthLowerLipRollInR")
        bind("mouthRollUpper", "mouthUpperLipRollInL", "mouthUpperLipRollInR", scale=1 / 0.998)
        bind("mouthShrugLower", "jawChinRaiseDL", "jawChinRaiseDR")
        bind("mouthShrugUpper", "jawChinRaiseUL", "jawChinRaiseUR")
        bind("browInnerUp", "browRaiseInL", "browRaiseInR")
        bind("cheekPuff", "mouthCheekBlowL", "mouthCheekBlowR")

        # Invert shared components of the UE 5.8 MetaHuman ARKit reference poses.
        for dst, src, weight in (
            ("mouthRollUpper", "mouthRollLower", 0.5),
            ("browInnerUp", "browOuterUpLeft", 0.5),
            ("browInnerUp", "browOuterUpRight", 0.5),
            ("mouthDimpleRight", "mouthSmileRight", 0.003),
        ):
            self._matrix[INDEX[dst]] -= weight * self._matrix[INDEX[src]]
        try:
            self._press = raw["mouthLipsPressL"], raw["mouthLipsPressR"]
            self._roll_out = raw["mouthUpperLipRollOutL"], raw["mouthUpperLipRollOutR"]
            self._towards = tuple(raw["mouthLipsTowards" + part] for part in ("UL", "UR", "DL", "DR"))
        except KeyError as exc:
            raise ValueError(f"Missing MetaHuman control CTRL_expressions_{exc.args[0]}") from exc

    def __call__(self, values):
        raw = np.asarray(values, dtype=np.float64)
        if raw.shape != (self._matrix.shape[1],) or not np.isfinite(raw).all():
            raise ValueError("Expected one finite value per MetaHuman control")
        raw = np.clip(raw, 0.0, 1.0)
        v = self._matrix @ raw
        # Pucker also moves the funnel on the Epic rig. Only subtract the shared
        # part supported by the other two controls, preserving independent O shapes.
        towards = sum(raw[i] for i in self._towards) / 4
        v[INDEX["mouthFunnel"]] -= 0.752 * min(v[INDEX["mouthPucker"]], towards / 0.412)
        # Epic's lip seal can saturate even at rest. ARKit closure is additive:
        # bound it by the estimated gap from jaw opening and all four lip lifts.
        gap = v[INDEX["jawOpen"]] + 0.25 * sum(
            v[INDEX[n]]
            for n in (
                "mouthUpperUpLeft",
                "mouthUpperUpRight",
                "mouthLowerDownLeft",
                "mouthLowerDownRight",
            )
        )
        v[INDEX["mouthClose"]] = min(v[INDEX["mouthClose"]], gap)
        # The real-time network masks the split presses and upper chin raise.
        # Use its active lip press and upper lip eversion as fallbacks.
        for target, source in zip(("mouthPressLeft", "mouthPressRight"), self._press, strict=True):
            j = INDEX[target]
            v[j] = max(v[j], raw[source])
        j = INDEX["mouthShrugUpper"]
        v[j] = max(v[j], 0.5 * (raw[self._roll_out[0]] + raw[self._roll_out[1]]))
        return np.clip(v, 0.0, 1.0, out=v)
