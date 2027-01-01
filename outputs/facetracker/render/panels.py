"""Shared dimensions, typography and face crop used in all comparisons."""

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

W, H = 1600, 704
offsets = [20 + 392 * i for i in range(4)]
COLS = ["#a5b4c4", "#cad4df", "#49d9c2", "#ffa95f"]


def bgr(x):
    return tuple(int(x[j : j + 2], 16) for j in [5, 3, 1])


@lru_cache(maxsize=24)
def font(size, bold=False):
    filename = "msyhbd.ttc" if bold else "msyh.ttc"
    path = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / filename
    if not path.is_file():
        raise FileNotFoundError(f"白模预览需要微软雅黑字体 {path}。请安装 Windows 简体中文字体。")
    return ImageFont.truetype(str(path), size)


def text(draw, xy, msg, size, color="#e5edf6", bold=False, anchor="lt"):
    draw.text(xy, msg, font=font(size, bold), fill=color, anchor=anchor)


def source(frame, xy):
    p = xy[[894, 924]]
    center = p.mean(0)
    eyes = np.linalg.norm(p[1] - p[0])
    scale = eyes / 143.0
    mat = np.array([[scale, 0, center[0] - scale * 192], [0, scale, center[1] - scale * 208]])
    return cv2.warpAffine(
        frame,
        mat,
        (384, 440),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(46, 35, 28),
    )
