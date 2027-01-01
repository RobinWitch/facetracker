"""Export a silent one-row comparison using the same crop and renderer as live preview."""

import subprocess
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..render.panels import COLS, H, W, bgr, offsets, source, text
from ..render.white import Renderer
from ..tracking.channels import GAUGES, gauge_values, raw_gauges
from ..ue.mesh import mesh
from .capture import open_video
from .data import read_arrays


def template(clip, total, src, fps, neutral=False):
    im = Image.new("RGB", (W, H), "#0d131c")
    draw = ImageDraw.Draw(im)
    text(draw, (22, 16), "中性表情校准" if neutral else "单目面捕对比", 28, bold=True)
    text(
        draw,
        (235, 23),
        "A    /    反解后减去开头约半秒的各通道中位数"
        if neutral
        else "UE 5.8.1    /    SKM_Face    /    RigLogic",
        17,
        "#92a9be",
    )
    text(
        draw,
        (1578, 23),
        f"{clip + 1:02}   /   {total:02}      {src.name}      ·      {fps:g} fps",
        18,
        "#bacedf",
        anchor="rt",
    )
    mid = (
        [("A    原始曲线反解", "52"), ("A    减去中性", "52")]
        if neutral
        else [("原始 MetaHuman", "251"), ("A    曲线反解", "52")]
    )
    for i, (h, sub) in enumerate([("输入视频", "RGB"), *mid, ("B    关键点直接拟合", "52")]):
        x = offsets[i]
        draw.rounded_rectangle([x, 65, x + 383, 118], 8, fill="#1d2836")
        draw.rectangle([x, 105, x + 383, 118], fill="#1d2836")
        text(draw, (x + 16, 81), h, 21, COLS[i], True)
        text(draw, (x + 368, 84), sub, 16, COLS[i], True, "rt")
        if i == 0:
            text(draw, (x + 2, 592), "源帧", 17, "#bdcad7")
            text(draw, (x + 2, 634), "时间", 17, "#bdcad7")
        else:
            for j, desc in enumerate(["张嘴", "微笑", "眨眼"]):
                text(draw, (x + 13, 578 + 35 * j), desc, 17, "#c8d2dd")
                draw.rounded_rectangle((x + 73, 583 + 35 * j, x + 290, 591 + 35 * j), 3, fill="#2a3849")
    return np.asarray(im)[:, :, ::-1].copy()


def _draw_frame(renderer, background, frame, faces, d, k, gauges):
    n = len(d["valid"])
    fn = d["valid"][k]
    fps = float(d["fps"])
    q = Rotation.from_quat(d["q"][k]).as_matrix()
    canvas = background.copy()
    canvas[118:558, 20:404] = source(frame, d["xy"][k])
    for j, vs in enumerate(faces, start=1):
        x = offsets[j]
        canvas[118:558, x : x + 384] = renderer.frame(vs, q)
        c = bgr(COLS[j])
        for idx, val in enumerate(gauges[j - 1][k]):
            y = 583 + 35 * idx
            if val > 0.001:
                cv2.rectangle(canvas, (x + 73, y), (x + 73 + round(217 * val), y + 8), c, -1, 16)
            cv2.putText(canvas, f"{val:.3f}", (x + 311, y + 11), 0, 0.55, c, 1, 16)
    cv2.putText(
        canvas,
        f"{fn + 1:04d} / {int(d['expected']):04d}",
        (91, 608),
        0,
        0.66,
        (230, 238, 244),
        1,
        16,
    )
    cv2.putText(canvas, f"{fn / fps:05.2f} s", (91, 650), 0, 0.66, (230, 238, 244), 1, 16)
    cv2.rectangle(canvas, (21, 679), (1579, 682), (54, 40, 32), -1)
    cv2.rectangle(canvas, (21, 679), (21 + round(1558 * (k + 1) / n), 682), (201, 175, 139), -1)
    return canvas


@contextmanager
def _encoder(out):
    """Wait for FFmpeg and close its input even after a decode or render error."""
    # fmt: off
    command=[
        "ffmpeg","-loglevel","error","-y","-f","rawvideo","-vcodec","rawvideo",
        "-pix_fmt","bgr24","-s",f"{W}x{H}","-r","30","-i","-","-an","-c:v","libx264",
        "-threads","6","-crf","17","-preset","veryfast","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(out),
    ]
    # fmt: on
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        yield proc.stdin
    if proc.returncode:
        raise RuntimeError(f"FFmpeg exited with code {proc.returncode}")


def compare(root, out, count, fast=False, shot=None):
    from contextlib import nullcontext

    root, out = Path(root), Path(out)
    v, tri, sections, _ = mesh(root / "steps")
    a = mesh(root / "group_a")[0]
    b = mesh(root / "second")[0]
    renderer = Renderer(v[0], tri, sections, ss=1 if fast else 2)
    start = 0
    cv2.setNumThreads(1)
    with _encoder(out) if shot is None else nullcontext() as video:
        for i in range(count):
            d = read_arrays(root / f"track{i}.npz")
            n = len(d["valid"])
            if shot is not None and shot[0] != i:
                start += n
                continue
            fps = float(d["fps"])
            path = Path(str(d["video_path"]))
            background = template(i, count, path, fps)
            weights = read_arrays(root / f"final{i}.npz", "B")["B"]
            values = [d["raw"][:, raw_gauges(d["raw_names"])], d["A"][:, GAUGES], weights[:, GAUGES]]
            gauges = [gauge_values(x) for x in values]
            cursor = written = 0
            with open_video(path) as (capture, _):
                for k, fn in enumerate(d["valid"]):
                    while cursor <= fn:
                        ok, frame = capture.read()
                        if not ok:
                            raise ValueError(f"Failed to decode frame {cursor} of {path}")
                        cursor += 1
                    if shot is not None and shot[1] != fn:
                        continue
                    faces = (a[2 * start + k], a[2 * start + n + k], b[start + k])
                    canvas = _draw_frame(renderer, background, frame, faces, d, k, gauges)
                    if shot is not None:
                        cv2.imwrite(str(out), canvas)
                        return
                    if i == 0 and fn == 232:
                        cv2.imwrite(
                            str(out.with_suffix(".jpg")), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]
                        )
                    target = round((fn + 1) * 30 / fps)
                    if target > written:
                        pixels = canvas.tobytes()
                        for _ in range(target - written):
                            video.write(pixels)
                    written = target
            print("rendered", i, n, flush=True)
            start += n
