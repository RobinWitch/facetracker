"""One capture/solver worker with a latest-only live queue and paused-frame redraws."""

import queue
import sys
import threading
import time
import traceback
from collections import deque

import cv2

from ..epic import tracker_session
from ..settings import LANDMARKS
from ..ue.live_rig import LiveRig
from .frames import PreviewPacket
from .options import LiveOptions
from .solver import LiveFit


class Stream:
    def __init__(self, args):
        self.args = args
        self.stop = threading.Event()
        self.recenter = threading.Event()
        self.render_ready = threading.Event()
        self.paused = threading.Event()
        self.options = LiveOptions(
            mode=args.mode,
            a_subtract=args.mode != "original" if args.a_subtract is None else args.a_subtract,
            b_subtract=args.b_subtract,
            b_shape=args.b_shape,
            refine=not args.first,
            revised=not getattr(args, "legacy", False),
        )
        self.stills = deque(maxlen=1)
        self.events = queue.Queue()
        self.frames = queue.Queue(maxsize=1)
        self.worker = threading.Thread(target=self.run, name="LiveRigWorker")

    def stage(self, title, detail=""):
        print(title, detail, flush=True)
        self.events.put(("status", (title, detail)))

    def change(self, key, packet):
        self.options = self.options.toggle(key)
        if self.paused.is_set() and packet is not None:
            self.stills.append((packet, self.options))
        print("Controls", self.options, flush=True)

    def redraw_still(self, fit):
        if not self.stills:
            self.stop.wait(0.012)
            return
        packet, options = self.stills.popleft()
        sample, phase, data, _, ms, progress = packet
        if data is not None:
            data = fit.render(data.sample, options)
        self.events.put(("still", PreviewPacket(sample, phase, data, options, ms, progress)))

    def run(self):
        try:
            self.stage("正在加载人脸追踪模型", "DirectML    /    本地计算")
            with tracker_session(self.args.repo) as (_, model, tongue):
                self.raw_names = tuple(model.names)
                print("Tracker", model.backend, flush=True)
                if self.stop.is_set():
                    return
                self.stage("正在启动 UE 5.8 白模", "加载 SKM_Face、ARKit 映射和 RigLogic")
                with LiveRig(self.args.engine, model.names) as rig:
                    fit = LiveFit(rig, self.args.engine / LANDMARKS, model, tongue)
                    self.stage("正在准备三路白模", "请正对镜头，睁眼、放松并自然闭嘴，保持约半秒")
                    self.events.put(("assets", (rig.steps[0].copy(), rig.tri, rig.sections)))
                    while not self.render_ready.wait(0.05):
                        if self.stop.is_set():
                            return
                    self.capture(fit)
        except BaseException:
            traceback.print_exc()
            self.events.put(("error", str(sys.exc_info()[1])))
        finally:
            self.events.put(("end", None))

    def capture(self, fit):
        from capture import FrameSource  # Loaded after tracker_session opens.

        class Source(FrameSource):
            def open(self, backend):
                # Prefer the physical camera's DirectShow MJPEG format at 720p30.
                return super().open(cv2.CAP_DSHOW if backend == cv2.CAP_MSMF else cv2.CAP_MSMF)

        args = self.args
        video = args.video is not None
        src = Source(args.video, args.camera, self.stop)
        self.stage(
            "正在打开视频" if video else "正在连接摄像头",
            "请正对镜头，睁眼、放松并自然闭嘴，保持约半秒",
        )
        src.thread.start()
        idx = 0
        generation = 0
        last_stamp = None
        last_ok = time.perf_counter()
        retry = False
        count = 0
        was_live = False
        try:
            while not self.stop.is_set():
                if self.paused.is_set():
                    self.redraw_still(fit)
                    last_stamp = None
                    last_ok = time.perf_counter()
                    continue
                state, sample = src.next(idx)
                if sample is None:
                    if state == "finished":
                        return
                    if state == "error":
                        raise RuntimeError("Video capture failed")
                    if not retry and time.perf_counter() - last_ok > 3:
                        self.stage("等待摄像头画面", "请检查相机是否连接、被占用或禁用。正在自动重试")
                        retry = True
                    continue
                retry = False
                last_ok = time.perf_counter()
                idx = sample.index
                if generation != sample.generation:
                    generation = sample.generation
                    last_stamp = None
                    fit.reset()
                    print("Source", src.info, flush=True)
                if self.recenter.is_set():
                    self.recenter.clear()
                    fit.reset()
                    last_stamp = None
                dt = 1 / src.nominal_fps if last_stamp is None or video else sample.read_at - last_stamp
                last_stamp = sample.read_at
                if dt > 0.28:
                    fit.lost()
                if not video and abs(dt - 1 / src.nominal_fps) < 0.008:
                    dt = 1 / src.nominal_fps
                dt = max(1 / 60, min(1 / 10, dt))
                options = self.options
                t = time.perf_counter()
                data = fit.solve(sample.image, dt, options)
                ms = (time.perf_counter() - t) * 1000
                phase = "seek" if data is None else ("cal" if fit.calibration is None else "live")
                if (phase == "live") != was_live:
                    was_live = phase == "live"
                    print("State", phase, flush=True)
                packet = PreviewPacket(sample, phase, data, options, ms, len(fit.samples) / fit.target)
                try:
                    self.frames.put_nowait(packet)
                except queue.Full:
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                    self.frames.put_nowait(packet)
                count += 1
                if args.frames and count >= args.frames:
                    return
        finally:
            self.stop.set()
            src.thread.join(timeout=2.5)
            print("Camera released", not src.thread.is_alive(), "frames processed", count, flush=True)
