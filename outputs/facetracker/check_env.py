"""按目标检查可用文件，不启动摄像头、推理模型或 UE。"""

import argparse
import os
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "facetracker"

from .inference.assets import MODELS, NATIVE, read_asset
from .settings import ENGINE, LANDMARKS, LOCAL_CONFIG, OUTPUTS, PACKAGE, WORK, has_unreal_rig

# Keep the three standalone paths independent from optional UE and rendering tools.
TRACKERS = ("metahuman", "curve", "landmark")
PROFILES = {
    "metahuman": ("MetaHuman 251", {"model", "expressions"}),
    "curve": ("ARKit 52 · A 曲线反解", {"model", "expressions", "tongue"}),
    "landmark": ("ARKit 52 · B 内置变形基", {"model", "basis", "tongue"}),
    "refine": ("ARKit 52 · B UE 反馈", {"model", "tongue", "rig", "ipc"}),
    "preview": ("四路预览", {"model", "expressions", "tongue", "rig", "ipc", "render", "capture"}),
    "batch": ("离线对比与视频", {"model", "expressions", "tongue", "rig", "render", "ffmpeg"}),
}
ASSETS = {
    "model": ("FaceDetector.onnx", "HeadPoseTracker.onnx", "rig.json"),
    "expressions": ("GenericRigSolver.onnx", "smoothing.json"),
    "tongue": ("tongue_keypoint.onnx",),
    "basis": ("landmark_basis.npz",),
}


def missing_files(directory, names):
    return [str(directory / name) for name in names if not (directory / name).is_file()]


def inspect_assets():
    missing = {key: [] for key in ASSETS}
    for group, names in ASSETS.items():
        for name in names:
            try:
                read_asset(name)
            except (OSError, ValueError, KeyError) as error:
                missing[group].append(str(error))
    missing["model"].extend(missing_files(NATIVE, ("sampling.dll", "gpu_tracker.dll")))
    return missing


def inspect_paths(engine, *, assets_only=False):
    missing = inspect_assets()
    if assets_only:
        return missing
    missing.update(
        {
            "capture": missing_files(PACKAGE, ("live/source.py",)),
            "rig": missing_files(
                engine,
                (
                    "Binaries/Win64/UnrealEditor-Cmd.exe",
                    LANDMARKS,
                    LANDMARKS.parents[1] / "SKM_Face.uasset",
                    LANDMARKS.parents[1] / "ABP_Face_PostProcess.uasset",
                    LANDMARKS.parents[1] / "ARKit/PA_MetaHuman_ARKit_Mapping.uasset",
                ),
            ),
            "ipc": [],
            "render": [],
            "ffmpeg": [],
        }
    )
    if sys.platform != "win32" or sys.maxsize <= 2**32 or sys.version_info < (3, 11):
        missing["model"].append("Windows x64 / Python 3.11+")
    if not (OUTPUTS / "mh_to_arkit.py").is_file():
        missing["model"].append(str(OUTPUTS / "mh_to_arkit.py"))
    if not (PACKAGE / "RigBench/RigBench.uproject").is_file():
        missing["rig"].append(str(PACKAGE / "RigBench/RigBench.uproject"))
    if not (WORK / "RigBench/Plugins/FaceBench/Binaries/Win64/UnrealEditor-FaceBench.dll").is_file():
        missing["rig"].extend(missing_files(engine, ("Build/BatchFiles/Build.bat",)))
    ort = find_spec("onnxruntime")
    if ort and ort.origin:
        runtime = Path(ort.origin).parent / "capi"
        missing["model"].extend(missing_files(runtime, ("DirectML.dll", "onnxruntime.dll")))
    else:
        missing["model"].append("onnxruntime-directml")
    for group, modules in {
        "model": ("numpy", "scipy", "cv2"),
        "ipc": ("win32event",),
        "render": ("PIL", "moderngl", "numba"),
    }.items():
        for module in modules:
            if find_spec(module) is None:
                missing[group].append("Python import " + module)
    font_dir = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
    missing["render"].extend(missing_files(font_dir, ("msyh.ttc", "msyhbd.ttc")))
    if not shutil.which("ffmpeg"):
        missing["ffmpeg"].append("FFmpeg，纯数据对比可用 Run_AB.cmd --no-video")
    return missing


def report(missing, target):
    problems = set()
    if target == "assets":
        profiles = [("模型、状态文件和原生库", set(ASSETS))]
    else:
        names = PROFILES if target == "all" else TRACKERS if target == "trackers" else (target,)
        profiles = [PROFILES[name] for name in names]
    for title, groups in profiles:
        unmet = sorted(group for group in groups if missing[group])
        problems.update(unmet)
        status = "缺少 " + " / ".join(unmet) if unmet else "文件齐备"
        print(f"  {title}    {status}")
    for group in sorted(problems):
        print(f"\n[{group}]")
        for issue in missing[group]:
            print("  " + issue)
    return not problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", choices=("all", "assets", "trackers", *PROFILES), help="检查指定功能"
    )
    parser.add_argument("--engine", type=Path, default=ENGINE)
    args = parser.parse_args()
    target = args.target or ("all" if has_unreal_rig(args.engine) else "trackers")
    print("Python", sys.executable)
    print("Models", MODELS)
    if target in ("all", "preview", "refine", "batch"):
        print("Engine", args.engine)
        print("Work", WORK)
    print("本地配置", LOCAL_CONFIG if LOCAL_CONFIG.is_file() else "使用默认路径")
    print("\n依赖与权重校验")
    ok = report(inspect_paths(args.engine, assets_only=target == "assets"), target)
    if target in ("all", "preview"):
        print("\n可选录制组件 PyAV", "已找到" if find_spec("av") else "缺少，按 V 录制需要安装 av")
    if target == "trackers":
        print("仅检查三条独立跟踪路径。检查 UE 反馈与白模工具请用 --target all。")
    if target != "assets":
        print("预检验证文件、权重和 Python 模块。GPU 与 UE 实际运行请用视频验证。")
    if not ok:
        print("参见 outputs/docs/runtime.md。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
