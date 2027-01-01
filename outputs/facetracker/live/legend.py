"""Explanatory layer for the operator. Never write this layer to a recording."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from ..render.panels import COLS, text

HELP_RECT = (1208, 668, 1345, 701)


@lru_cache(maxsize=2)
def legend(compare_a):
    """Cover the mesh area only. Tracking, recording and the status bar stay live."""
    panel = Image.new("RGB", (1560, 440), "#101925")
    draw = ImageDraw.Draw(panel)
    muted = "#a9bdd2"
    text(draw, (32, 22), "两种输出格式，三路表情结果", 25, bold=True)
    text(draw, (1525, 28), "H  返回画面     ·     帮助层不写入录像", 17, muted, anchor="rt")
    sections = [
        (
            "MetaHuman  /  251",
            COLS[1],
            [
                "GenericRigSolver → GUI 174 → raw 251",
                "保留模型原始曲线，作为表演参考。",
                "当前第二列是未减中性的 A。" if compare_a else "当前第二列是 MetaHuman 原始输出。",
                "N  切换参考列与 A 的中性处理方式",
            ],
        ),
        (
            "ARKit 52    A  /  曲线反解",
            COLS[2],
            [
                "从 raw 曲线反解 PA 映射的表情系数。",
                "另用下巴开度与合唇量估算 mouthClose。",
                "1  在输出空间扣除 A 的中性基线",
                "T  同时切换 A、B 的收嘴和眼部修正",
            ],
        ),
        (
            "ARKit 52    B  /  关键点拟合",
            COLS[3],
            [
                "用图像点、头姿和 UE 变形基拟合。",
                "2  在输出空间扣除 B 的中性基线",
                "3  在拟合前校正个人静态脸型",
                "B  用首轮白模顶点反馈，再拟合一次",
            ],
        ),
    ]
    for col, (title, color, lines) in enumerate(sections):
        x = 32 + 508 * col
        draw.line((x, 80, x + 475, 80), color, 2)
        text(draw, (x, 100), title, 21, color, True)
        for i, line in enumerate(lines):
            text(draw, (x, 148 + 38 * i), line, 18, "#d7e2f0")
    draw.line((32, 312, 1525, 312), "#334456", 1)
    text(draw, (32, 337), "校准与对照", 18, muted, True)
    text(
        draw,
        (187, 337),
        "保持正脸、睁眼、放松并自然闭嘴约半秒。R 重新校准。空格暂停后可在同一帧切换条件。",
        18,
    )
    text(draw, (32, 384), "记录与复查", 18, muted, True)
    text(
        draw,
        (187, 384),
        "V 开始或停止录制，F 标记问题帧，O 打开目录。保存完整输入、四路预览和逐帧数据，不含音频。",
        18,
    )
    return np.asarray(panel)[:, :, ::-1].copy()


def with_legend(image, compare_a):
    result = image.copy()
    result[118:558, 20:1580] = legend(compare_a)
    return result
