"""诊断工具。导出 MetaHuman、ARKit A 及 B 的输入观测。完整 B 请用 facetracker.export。"""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "facetracker"

from .settings import REPO, configure_process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--out", type=Path, required=True, help="track0.npz 等中间文件的目录")
    parser.add_argument("--legacy", action="store_true", help="关闭 A 的收嘴修正")
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    configure_process()
    from .offline.capture import collect

    collect(args.repo, args.videos, args.out, revised=not args.legacy, include_reference=True)


if __name__ == "__main__":
    main()
