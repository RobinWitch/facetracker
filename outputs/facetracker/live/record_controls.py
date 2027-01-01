"""User-initiated local recording and markers for the four-panel comparison."""

import os
import time
import traceback
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..render.panels import text
from .display import BG
from .recording import Take


@lru_cache(maxsize=20)
def toolbar(recording, paused, message, failed):
    im = Image.new("RGB", (650, 60), BG)
    d = ImageDraw.Draw(im)
    red = "#ff777d"
    d.rounded_rectangle(
        (1, 10, 167, 51),
        8,
        fill="#53232e" if recording else "#1e2a3a",
        outline=red if recording else "#485a6d",
    )
    if recording:
        d.rounded_rectangle((16, 23, 30, 37), 2, fill=red)
    else:
        d.ellipse((16, 23, 30, 37), fill=red)
    text(d, (44, 30), "V   停止录制" if recording else "V   开始录制", 18, "#f1f6fb", True, "lm")
    d.rounded_rectangle((179, 10, 307, 51), 8, fill="#202e3f", outline="#485a6d")
    text(
        d,
        (243, 30),
        "F   标记问题" if recording else "O   录制目录",
        16,
        "#ffd18d" if recording else "#cfdfef",
        True,
        "mm",
    )
    if message and recording and not failed:
        text(d, (636, 30), message, 16, "#ffd18d", True, "rm")
    elif message:
        text(d, (322, 30), message, 16, red if failed else "#75e4c9", True, "lm")
    elif not recording:
        text(d, (322, 30), "原片 + 四路预览 + 逐帧数据  ·  无声", 16, "#aec3d8", False, "lm")
    elif paused:
        text(d, (322, 30), "录制暂停", 16, "#ffd18d", True, "lm")
    return np.asarray(im)[:, :, ::-1].copy()


class RecordControls:
    def __init__(self, root):
        self.root = root
        self.last = self.take = None
        self.message = ""
        self.failed = False
        self.until = 0.0

    def hit(self, x, y):
        if 10 <= y <= 51:
            if 561 <= x <= 727:
                return "v"
            if 739 <= x <= 867:
                return "f" if self.take else "o"
        return None

    def alert(self, message, failed=False):
        self.message, self.failed = message, failed
        self.until = time.monotonic() + (8 if failed else 3)

    def command(self, key, raw_names, video):
        try:
            if key == "v":
                if self.take:
                    self.finish()
                else:
                    self.take = Take(self.root, raw_names, video)
                    self.last = self.take.path
                    self.until = 0.0
            elif key == "f":
                if self.take and self.take.count:
                    self.take.mark()
                    self.alert(f"标记 {self.take.markers}  ·  #{self.take.count}")
                else:
                    self.alert("有画面后再标记" if self.take else "开始录制后按 F 标记当前帧")
            elif key == "o":
                self.root.mkdir(parents=True, exist_ok=True)
                os.startfile(str(self.last if self.last and self.last.exists() else self.root))
        except Exception:
            traceback.print_exc()
            self.alert(
                {"v": "录制失败，请检查磁盘和日志", "f": "标记写入失败", "o": "无法打开录制目录"}[key],
                True,
            )

    def finish(self):
        take, self.take = self.take, None
        if take is None:
            return
        try:
            take.close()
            if take.error:
                self.alert("录制中断，请检查磁盘和日志", True)
            elif not take.written:
                self.alert("没有录到画面", True)
            else:
                self.alert(f"已保存 {take.written} 帧   ·   {take.markers} 个标记")
        except Exception:
            traceback.print_exc()
            self.alert("录制保存失败，请检查日志", True)

    def present(self, image, packet, view, paused, fresh):
        if self.take and self.take.error:
            self.finish()
        take = self.take
        if paused and take:
            take.last_stamp = None
        message = self.message if time.monotonic() < self.until else ""

        def stamp():
            image[:60, 560:1210] = toolbar(bool(take), paused, message, self.failed)
            if take and not (message and self.failed):
                sec = take.ms // 1000
                note = f"{sec // 60:02d}:{sec % 60:02d}.{take.ms % 1000 // 100}   #{take.count:05d}"
                if take.skips and not message and not paused:
                    note += f"   skip {take.skips}"
                cv2.putText(
                    image,
                    note,
                    (965 if paused and not message else 884, 37),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (139, 190, 255) if paused or take.skips else (176, 201, 255),
                    1,
                    cv2.LINE_AA,
                )

        if take and fresh and not paused:
            take.submit(image, packet, view.mirror, view.crop, stamp)
        else:
            stamp()
