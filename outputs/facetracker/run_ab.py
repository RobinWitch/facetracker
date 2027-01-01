"""离线回归工具。用同一段视频对比 MetaHuman 251 与两种 ARKit 52 解算，输出曲线和白模评分。"""

import argparse
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Support the existing Run_AB.cmd, including paths containing spaces.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "facetracker"

from .settings import (
    LANDMARKS,
    OUTPUTS,
    SAMPLES,
    WORK,
    add_common_arguments,
    configure_process,
    epic_directory,
)

SAMPLE_FILES = ("default.wmv", "2015-10-15-15-14.avi", "changeLighting.wmv")
LOD0_VERTICES = 34657


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="单路导出请用 python -m facetracker.export --help。"
    )
    add_common_arguments(parser)
    parser.add_argument(
        "videos", type=Path, nargs="*", help="一个或多个视频。不传时仅使用已配置的三段回归样片"
    )
    parser.add_argument("--out", type=Path, help="新建输出目录，默认写入 outputs/runs/时间戳")
    parser.add_argument("--no-video", action="store_true", help="只导出数据和评分，省略对比视频")
    parser.add_argument("--build", action="store_true", help="强制重新编译 FaceBench")
    return parser.parse_args()


def _evaluate(root, engine, project, output, count, revised):
    from .offline.batch import fit_clips
    from .offline.data import read_arrays
    from .tracking.basis import POSE_COUNT, make_steps
    from .ue.mesh import write_requests
    from .ue.project import evaluate_batch

    poses = [
        read_arrays(root / f"track{i}.npz", "raw", "A", "arkit", "raw_names") for i in range(count)
    ]
    frame_count = sum(len(clip["A"]) for clip in poses)
    needed = (POSE_COUNT + 4 * frame_count) * LOD0_VERTICES * 12
    if shutil.disk_usage(root).free < needed + 2 * 1024**3:
        raise OSError(f"Need {needed / 1e9:.2f} GB of scratch space plus working overhead")

    def bench(name):
        evaluate_batch(engine, project, root, name, output)

    make_steps(root / "steps.csv")
    bench("steps")
    write_requests(root / "group_a.csv", poses, ["raw", "A"])
    bench("group_a")
    for refine, name in ((False, "first"), (True, "second")):
        fit_clips(root, engine / LANDMARKS, count, refine=refine, revised=revised)
        bench(name)


def run(args):
    engine, repo = args.engine.resolve(), args.repo.resolve()
    if not args.videos and SAMPLES is None:
        raise ValueError("请把视频拖到 Run_AB.cmd 上，或在终端运行 Run_AB.cmd take.mp4。")
    clips = [p.resolve() for p in args.videos] or [SAMPLES / name for name in SAMPLE_FILES]
    if not args.no_video and not shutil.which("ffmpeg"):
        raise FileNotFoundError("未找到 FFmpeg。请将其加入 PATH，或传 --no-video 只导出数据。")
    for path in (
        engine / "Binaries/Win64/UnrealEditor-Cmd.exe",
        engine / LANDMARKS,
        epic_directory(repo) / "solver.py",
        *clips,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"缺少 {path}。请核对输入路径和 Check_Environment.cmd --target batch。"
            )
    from .offline.capture import collect
    from .offline.results import evaluate
    from .ue.mesh import mesh_session
    from .ue.project import ensure_project

    now = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.out.resolve() if args.out else OUTPUTS / "runs" / now
    output.mkdir(parents=True, exist_ok=False)
    project = ensure_project(engine, force_build=args.build)
    revised = not args.legacy
    print("Output:", output, flush=True)
    print("A/B solvers:", "revised" if revised else "legacy", flush=True)
    with tempfile.TemporaryDirectory(dir=WORK, prefix="ab_") as tmp, mesh_session():
        root = Path(tmp)
        collect(repo, clips, root, revised=revised)
        _evaluate(root, engine, project, output, len(clips), revised)
        evaluate(root, output / "data", engine / LANDMARKS, len(clips), revised=revised)
        if not args.no_video:
            from .offline.video import compare

            compare(root, output / "comparison.mp4", len(clips))
    print("Complete:", output, flush=True)
    return output


def main():
    args = arguments()
    configure_process()
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        sys.exit(f"离线对比失败。{error}")


if __name__ == "__main__":
    main()
