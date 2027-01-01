"""按目标检查可用文件，不启动摄像头、推理模型或 UE。"""

import argparse
import os
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path
from zipfile import BadZipFile, ZipFile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "facetracker"

from .settings import ENGINE, LANDMARKS, LOCAL_CONFIG, OUTPUTS, PACKAGE, REPO, WORK, epic_directory

# Independent profiles keep optional comparison dependencies out of the core trackers.
PROFILES = {
    "metahuman": ("MetaHuman 251", {"model"}),
    "curve": ("ARKit 52 · A 曲线反解", {"model"}),
    "landmark": ("ARKit 52 · B 关键点拟合", {"model", "gpu", "rig", "ipc"}),
    "preview": ("四路预览", {"model", "rig", "ipc", "render", "capture"}),
    "batch": ("离线对比与视频", {"model", "gpu", "rig", "render", "ffmpeg"}),
}
MODELS = {
    "GenericTracker/FaceDetector.onnx",
    "RealtimeMono/HeadPoseTracker.onnx",
    "RealtimeMono/GenericRigSolver.onnx",
    "rig.json",
}


def missing_files(directory, names):
    return [str(directory / name) for name in names if not (directory / name).is_file()]


def runtime_dir(live):
    """Mirror the lookup order in epic.load_solver without importing any native module."""
    local = live / ".venv/Lib/site-packages/onnxruntime"
    if local.is_dir():
        return local / "capi"
    spec = find_spec("onnxruntime")
    if spec is not None and spec.origin:
        return Path(spec.origin).parent / "capi"
    return None


def inspect_paths(repo, engine):
    live = epic_directory(repo)
    missing = {
        "model": missing_files(
            live, ("solver.py", "epic_assets.py", "gpu_models.py", "sampling.dll", "smoothing.json")
        ),
        "gpu": missing_files(live, ("gpu_tracker.dll",)),
        "capture": missing_files(live, ("capture.py",)),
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
    if sys.platform != "win32" or sys.maxsize <= 2**32 or sys.version_info < (3, 11):
        missing["model"].append("Windows x64 / Python 3.11+")
    if not (OUTPUTS / "mh_to_arkit.py").is_file():
        missing["model"].append(str(OUTPUTS / "mh_to_arkit.py"))
    if not (PACKAGE / "RigBench/RigBench.uproject").is_file():
        missing["rig"].append(str(PACKAGE / "RigBench/RigBench.uproject"))
    if not (WORK / "RigBench/Plugins/FaceBench/Binaries/Win64/UnrealEditor-FaceBench.dll").is_file():
        missing["rig"].extend(missing_files(engine, ("Build/BatchFiles/Build.bat",)))
    cache = live / "Models.zip"
    if cache.is_file():
        try:
            with ZipFile(cache) as archive:
                for item in sorted(MODELS.difference(archive.namelist())):
                    missing["model"].append(f"{cache} / {item}")
        except BadZipFile:
            missing["model"].append(f"{cache} 无法读取")
    else:
        missing["model"].append(f"{cache}，请先在 EpicMonoLive 环境运行 epic_assets.py 生成缓存")
    runtime = runtime_dir(live)
    if runtime:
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
    for name, (title, groups) in PROFILES.items():
        if target != "all" and name != target:
            continue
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
    parser.add_argument("--target", choices=("all", *PROFILES), default="all", help="单独检查一个目标")
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    args = parser.parse_args()
    live = epic_directory(args.repo)
    print("Python", sys.executable)
    print("EpicMonoLive", live)
    print("Engine", args.engine)
    print("Work", WORK)
    print("本地配置", LOCAL_CONFIG if LOCAL_CONFIG.is_file() else "未使用，参见 paths.example.ini")
    print("\n静态依赖检查")
    ok = report(inspect_paths(args.repo, args.engine), args.target)
    if args.target in ("all", "preview"):
        print("\n可选录制组件 PyAV", "已找到" if find_spec("av") else "缺少，按 V 录制需要安装 av")
    if args.target != "metahuman":
        missing_tongue = missing_files(live, ("arkit_tongue.py", "Models/tongue_keypoint.onnx"))
        print("可选舌头分类器", "未配置" if missing_tongue else "已找到")
        if len(missing_tongue) == 1:
            print("  分类器未启用，缺少", missing_tongue[0])
    print("检查范围限于文件和 Python 模块。GPU、C++ 编译与求解结果请用真实视频验证。")
    if not ok:
        print("查看 outputs/README.md 的依赖表，或按目标单独检查。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
