"""四路对比。原始输入、MetaHuman 251、ARKit 52 曲线反解和关键点拟合。"""

import argparse
import ctypes
import faulthandler
import sys
import traceback
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "facetracker"

from .settings import MODES, WORK, add_common_arguments, configure_process


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("source", nargs="?", type=Path, help="可选本地视频，支持拖到启动脚本")
    parser.add_argument("--camera", type=int, help="摄像头编号，省略视频时默认 0")
    parser.add_argument("--first", action="store_true", help="B 仅运行首轮拟合")
    parser.add_argument(
        "--mode", choices=MODES, default="original", help="参考列和 A 中性方式，按 N 切换"
    )
    parser.add_argument(
        "--a-subtract",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="A 曲线减中性，按 1 切换",
    )
    parser.add_argument(
        "--b-subtract",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="B 曲线减中性，按 2 切换",
    )
    parser.add_argument(
        "--b-shape",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="B 脸型校正，默认开启，按 3 切换",
    )
    parser.add_argument("--video", type=Path, help="从视频回放，和位置参数 source 二选一")
    parser.add_argument("--no-window", action="store_true", help="无窗口测试，需要视频或指定 --frames")
    parser.add_argument("--frames", type=int, default=0, help="最多处理的帧数，0 表示不限制")
    parser.add_argument("--shot", type=int, default=0, help="保存指定序号的预览帧，仅允许视频输入")
    args = parser.parse_args()
    if args.source and args.video:
        parser.error("只需提供一个视频路径。")
    args.video = args.video or args.source
    if args.video is not None and args.camera is not None:
        parser.error("请选择一个输入源，视频或摄像头。")
    args.camera = 0 if args.camera is None else args.camera
    if min(args.camera, args.frames, args.shot) < 0:
        parser.error("摄像头编号和帧数应为非负数。")
    if args.no_window and not (args.frames > 0 or args.video):
        parser.error("无窗口摄像头测试需要 --frames。")
    if args.shot and not args.video:
        parser.error("截图仅支持视频输入。")
    return args


def main():
    args = arguments()
    configure_process()
    if args.video is not None and not args.video.is_file():
        raise FileNotFoundError(f"找不到视频 {args.video}")
    WORK.mkdir(parents=True, exist_ok=True)
    from .live.preview import foreground, preview

    if not args.no_window and args.video is None and foreground():
        return
    if sys.stdout is None:
        # A second launch that only foregrounds an existing window must not truncate its log.
        sys.stdout = sys.stderr = (WORK / "live_preview.log").open("w", encoding="utf8", buffering=1)
    if sys.stderr is not None and hasattr(sys.stderr, "fileno"):
        faulthandler.enable()
    preview(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        if "--no-window" not in sys.argv:
            ctypes.windll.user32.MessageBoxW(
                None, f"预览启动失败\n{exc}\n\n日志目录\n{WORK}", "facetracker", 0x10
            )
        sys.exit(1)
