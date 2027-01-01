"""单路视频导出。先选 MetaHuman 或 ARKit 52，仅 ARKit 需要指定解算方式。"""

import argparse
import csv
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "facetracker"

from .settings import OUTPUTS, add_common_arguments, configure_process

# The last 251 or 52 columns contain expressions. Pose is never a blend shape.
METADATA = (
    "frame",
    "time_seconds",
    "confidence",
    "position_x_cm",
    "position_y_cm",
    "position_z_cm",
    "rotation_x",
    "rotation_y",
    "rotation_z",
    "rotation_w",
)

EXAMPLES = """从 outputs 目录运行
  python -m facetracker.export take.mp4 --format metahuman
  python -m facetracker.export take.mp4 --format arkit52 --method curve
  python -m facetracker.export take.mp4 --format arkit52 --method landmark --csv take_B.csv

使用视频标称帧率。校准和丢失跟踪的帧不写入 CSV，保留原始帧号和时间。
"""


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video", type=Path, help="单人恒定帧率视频")
    parser.add_argument(
        "--format",
        choices=("metahuman", "arkit52"),
        required=True,
        help="MetaHuman 251 条原始曲线，或 ARKit 52 个表情系数",
    )
    parser.add_argument(
        "--method", choices=("curve", "landmark"), help="ARKit A 曲线反解，或 ARKit B 关键点拟合"
    )
    parser.add_argument("--csv", type=Path, help="输出文件。省略时在 outputs/runs 新建目录")
    parser.add_argument("--subtract-neutral", action="store_true", help="扣除个人的 ARKit 输出基线")
    passes = parser.add_mutually_exclusive_group()
    passes.add_argument(
        "--first", action="store_false", dest="refine", help="B 使用内置变形基，只做首轮拟合，无需 UE"
    )
    passes.add_argument(
        "--refine", action="store_true", help="B 强制使用 UE 反馈。省略时根据本机 UE 和资产自动选择"
    )
    parser.set_defaults(refine=None)
    parser.add_argument("--no-shape", action="store_true", help="B 不补偿个人静态脸型")
    add_common_arguments(parser)
    args = parser.parse_args(argv)
    if args.format == "metahuman" and (args.method or args.subtract_neutral or args.legacy):
        parser.error("MetaHuman 直接输出 251 条曲线，请移除 ARKit 解算参数。")
    if args.format == "arkit52" and not args.method:
        parser.error("ARKit 52 需要 --method curve 或 --method landmark。")
    if (args.refine is not None or args.no_shape) and args.method != "landmark":
        parser.error("--first、--refine 和 --no-shape 仅适用于 --method landmark。")
    return args


def create_tracker(args):
    from .trackers import ARKit52Tracker, MetaHumanTracker

    if args.format == "metahuman":
        return MetaHumanTracker()
    return ARKit52Tracker(
        method=args.method,
        engine=args.engine,
        subtract_neutral=args.subtract_neutral,
        correct_shape=not args.no_shape,
        refine=args.refine,
        revised=not args.legacy,
    )


def write_frames(tracker, images, fps, stream):
    """Write sparse source rows without changing the input clock or inventing a pose."""
    writer = csv.writer(stream)
    writer.writerow((*METADATA, *tracker.names))
    counts = Counter()
    for number, image in images:
        frame = tracker.step(image, dt=1 / fps)
        counts[tracker.state] += 1
        if frame is not None:
            writer.writerow(
                (
                    number,
                    number / fps,
                    frame.confidence,
                    *frame.position_cm,
                    *frame.rotation_xyzw,
                    *frame.values,
                )
            )
    if not counts["tracking"]:
        raise ValueError("没有有效表情帧。请检查人脸可见度，使用开头有半秒正脸中性表情的片段。")
    return counts


def export(args) -> Path:
    from .offline.capture import frames, open_video

    source = args.video.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入视频 {source}")
    label = args.format if args.method is None else f"{args.format}_{args.method}"
    folder = OUTPUTS / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = args.csv.resolve() if args.csv else folder / f"{source.stem}_{label}.csv"
    if target.exists():
        raise FileExistsError(f"已存在 {target}，请指定其他 --csv 文件名。")
    print(f"{source.name} → {label}", flush=True)
    tracker = create_tracker(args)
    if args.method == "landmark":
        print("B 使用 UE 二次反馈" if tracker.refine else "B 使用内置变形基，首轮拟合", flush=True)
    with open_video(source) as (capture, fps), tracker:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Only remove a partial file opened exclusively by this invocation.
        output = target.open("x", encoding="utf-8", newline="")
        try:
            with output:
                counts = write_frames(tracker, frames(capture), fps, output)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        print(
            f"{len(tracker.names)} 条表情曲线，写入 {counts['tracking']} 帧，"
            f"校准 {counts['calibrating']} 帧，丢失 {counts['lost']} 帧。"
        )
    print(target, flush=True)
    return target


def main():
    args = arguments()
    configure_process()
    export(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        sys.exit(f"导出失败。{error}")
