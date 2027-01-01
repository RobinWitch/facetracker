"""One-row camera and three white heads. All displayed cells share one source frame."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..render.panels import COLS, H, W, bgr, font, offsets, source, text
from ..render.white import Renderer
from .legend import HELP_RECT
from .options import LiveOptions

NEUTRAL = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
BG = "#0d131c"
MUTED = "#a4b7cb"
# Hit boxes in the same 1600 x 704 image coordinates used by OpenCV.
SWITCHES = (
    ("1", offsets[2] + 224, offsets[2] + 372, "曲线减中性", "a_subtract", 2),
    ("2", offsets[3] + 123, offsets[3] + 239, "减中性", "b_subtract", 3),
    ("3", offsets[3] + 245, offsets[3] + 375, "脸型校正", "b_shape", 3),
)


def switch_at(x, y):
    left, top, right, bottom = HELP_RECT
    if left <= x <= right and top <= y <= bottom:
        return "h"
    if 359 <= x <= 538 and 10 <= y <= 51:
        return "t"
    if 69 <= y <= 111:
        for key, left, right, *_ in SWITCHES:
            if left <= x <= right:
                return key
    return None


def draw_switches(d, options):
    color = "#63e4c9" if options.revised else "#ffcd8e"
    d.rounded_rectangle((359, 10, 538, 51), 8, fill="#1e2a3a", outline=color)
    text(d, (449, 30), "T   口眼修正   " + ("开" if options.revised else "关"), 17, color, True, "mm")
    for key, left, right, label, field, panel in SWITCHES:
        on = getattr(options, field)
        accent = COLS[panel] if on else "#a1b4c9"
        fill = ("#173d40" if panel == 2 else "#443429") if on else "#131e2b"
        d.rounded_rectangle((left, 71, right, 109), 7, fill=fill, outline=accent if on else "#425369")
        d.rounded_rectangle((left + 7, 79, left + 27, 101), 4, fill=accent if on else "#344456")
        text(d, (left + 17, 90), key, 15, "#14202c" if on else "#e5edf6", True, "mm")
        text(d, (left + 32, 90), label, 16, "#f0f5fc", False, "lm")
        text(d, (right - 8, 90), "开" if on else "关", 16, accent, True, "rm")


def splash(title, detail=""):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    text(d, (800, 234), "MetaHuman   /   ARKit 52", 35, "#49d9c2", True, "mt")
    text(d, (800, 317), title, 26, "#eff4fc", True, "mt")
    text(d, (800, 379), detail, 19, MUTED, False, "mt")
    text(d, (800, 616), "Esc   退出", 17, "#96adc0", False, "mt")
    return np.asarray(im)[:, :, ::-1].copy()


@lru_cache(maxsize=18)
def layout(phase, mirror, crop, video, options=None):
    if options is None:
        options = LiveOptions()
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    text(d, (21, 15), "单目面捕", 27, "#f1f6fb", True)
    text(d, (151, 22), "MH 251  /  ARKit 52", 17, MUTED)
    state, color = {
        "live": ("跟踪中", "#53dec0"),
        "seek": ("寻找人脸　请正对镜头", "#ffbb73"),
        "cal": ("正在校准　请平视、放松并自然闭嘴", "#ffbb73"),
        "pause": ("画面已暂停　按空格继续", "#f9d391"),
    }[phase]
    text(d, (1568, 19), state, 20, color, True, "rt")
    width = d.textlength(state, font=font(20, True))
    x = int(1548 - width)
    d.ellipse((x - 5, 26, x + 5, 36), fill=color)
    refine, mode = options.refine, options.mode
    a_name = "A   曲线反解" + (" · 缩放" if mode == "rescale" and options.a_subtract else "")
    titles = [
        ("视频输入" if video else "实时摄像头", "镜像" if mirror else "原向"),
        ("A    原始曲线反解", "52") if options.compare_a else ("原始 MetaHuman", "251"),
        (a_name, ""),
        ("B 关键点拟合", ""),
    ]
    for i, (name, sub) in enumerate(titles):
        x = offsets[i]
        d.rounded_rectangle([x, 63, x + 383, 117], 9, fill="#1d2836")
        d.rectangle([x, 101, x + 383, 117], fill="#1d2836")
        if i == 3:
            text(d, (x + 10, 90), name, 17, COLS[i], True, "lm")
        else:
            text(d, (x + 15, 79), name, 21, COLS[i], True)
        text(d, (x + 368, 82), sub, 16, COLS[i], True, "rt")
        if i == 0:
            for j, label in enumerate(["输入", "预览", "求解 + 白模"]):
                text(d, (x + 12, 572 + 32 * j), label, 16, "#c8d2dd")
        else:
            for j, label in enumerate(["张嘴", "微笑", "眨眼"]):
                text(d, (x + 13, 572 + 32 * j), label, 17, "#c8d2dd")
                y = 577 + 32 * j
                d.rounded_rectangle((x + 73, y, x + 290, y + 8), 3, fill="#2a3849")
    draw_switches(d, options)
    d.line((20, 665, 1579, 665), fill="#233142")
    cycle = {"original": "A 中性对照", "subtract": "A 缩放对照", "rescale": "原始四路"}
    shortcuts = [
        "R   重新校准",
        "N   " + cycle[mode],
        "M   镜像",
        "C   " + ("看全景" if crop else "看特写"),
        "B   " + ("仅用首轮" if refine else "开启反馈"),
        "空格   暂停 / 继续",
        "Esc   退出",
    ]
    for x, k in zip([28, 186, 353, 473, 605, 766, 964], shortcuts, strict=True):
        text(d, (x, 676), k, 16, "#b2c3d6")
    text(d, (1070, 676), "O   录制目录", 16, "#b2c3d6")
    d.rounded_rectangle(HELP_RECT, 7, fill="#1d2d40", outline="#465d77")
    text(d, (1276, 684), "H   解算说明", 16, "#dbe9f9", True, "mm")
    text(
        d,
        (1573, 676),
        "B   UE 反馈  " + ("开" if refine else "关"),
        16,
        COLS[3],
        False,
        "rt",
    )
    return np.asarray(im)[:, :, ::-1].copy()


def fullframe(img):
    h, w = img.shape[:2]
    scale = min(384 / w, 440 / h)
    w, h = round(w * scale), round(h * scale)
    tile = np.full((440, 384, 3), (46, 35, 28), np.uint8)
    y, x = (440 - h) // 2, (384 - w) // 2
    tile[y : y + h, x : x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return tile


class Display:
    def __init__(self, assets, video):
        self.renderer = Renderer(*assets, ss=1)
        self.still = self.renderer.frame(assets[0], NEUTRAL)
        self.video = video
        self.crop = True
        self.mirror = not video

    def draw(self, packet, fps, paused):
        sample, state, data, options, ms, progress = packet
        canvas = layout(
            "pause" if paused else state, self.mirror, self.crop, self.video, options
        ).copy()
        h, w = sample.image.shape[:2]
        rgb = (
            source(sample.image, data.points)
            if data is not None and self.crop
            else fullframe(sample.image)
        )

        def tile(x, im):
            canvas[118:558, x : x + 384] = cv2.flip(im, 1) if self.mirror else im

        tile(offsets[0], rgb)
        for i, x in enumerate(offsets[1:]):
            active = data is not None and (
                state == "live" or i == 0 or (not options.a_subtract and i == 1)
            )
            face = self.renderer.frame(data.vertices[i], data.rotation) if active else self.still
            tile(x, face)
            c = bgr(COLS[i + 1])
            for j in range(3):
                y = 577 + 32 * j
                num = "  -"
                if active:
                    value = float(np.clip(data.gauges[i, j], 0.0, 1.0))
                    if value > 0.001:
                        cv2.rectangle(
                            canvas, (x + 73, y), (x + 73 + round(217 * value), y + 8), c, -1, 16
                        )
                    num = f"{value:.3f}"
                cv2.putText(canvas, num, (x + 310, y + 11), 0, 0.55, c, 1, 16)
        if state == "cal":
            x = offsets[3]
            cv2.rectangle(canvas, (x + 30, 531), (x + 354, 536), bgr("#314357"), -1)
            if progress:
                cv2.rectangle(
                    canvas, (x + 30, 531), (x + 30 + int(progress * 324), 536), bgr(COLS[3]), -1
                )
        stats = [
            f"{w} x {h}   /   {sample.fps:4.1f} fps",
            f"{fps:4.1f} fps" if fps > 0 else "...",
            f"{ms:4.1f} ms" if data is not None else "-",
        ]
        for j, info in enumerate(stats):
            cv2.putText(canvas, info, (161, 586 + 32 * j), 0, 0.55, (220, 206, 187), 1, 16)
        return canvas
