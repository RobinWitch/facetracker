"""Windows/OpenCV live comparison UI. Only this thread touches the native window."""

import ctypes
import queue
import time
from collections import deque

import cv2
import numpy as np

from ..settings import RECORDINGS, WORK
from .display import Display, splash, switch_at
from .legend import with_legend
from .record_controls import RecordControls
from .stream import Stream

TITLE = "facetracker    |    MetaHuman 251    |    ARKit 52    -    Live comparison"
u32 = ctypes.windll.user32
u32.FindWindowW.restype = ctypes.c_void_p
u32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]


def foreground():
    hwnd = u32.FindWindowW(None, TITLE)
    if hwnd:
        h = ctypes.c_void_p(hwnd)
        if u32.IsIconic(h):
            u32.ShowWindow(h, 9)
        u32.SetForegroundWindow(h)
    return bool(hwnd)


def window(options):
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    sw, sh = u32.GetSystemMetrics(0), u32.GetSystemMetrics(1)
    w = int(min(sw * 0.88, sh * 1.76, 2688)) // 50 * 50
    h = round(w * 704 / 1600)
    cv2.resizeWindow(TITLE, w, h)
    cv2.moveWindow(TITLE, max(0, (sw - w) // 2), max(0, (sh - h) // 2 - 50))
    detail = (
        "输入    /    MetaHuman 251    /    ARKit 52 · A 曲线反解    /    ARKit 52 · B 关键点拟合"
        if not options.compare_a
        else "输入    /    原始 A    /    A 中性校准    /    B 关键点拟合"
    )
    cv2.imshow(TITLE, splash("正在启动实时对比", detail))
    cv2.waitKey(1)
    foreground()


class Preview:
    """Own the display, current frame and recording controls on the UI thread."""

    def __init__(self, args):
        self.args = args
        self.visible = not args.no_window
        self.video = args.video is not None
        self.stream = Stream(args)
        self.recorder = RecordControls(RECORDINGS)
        self.view = self.packet = None
        self.commands = deque()
        self.times = deque(maxlen=61)
        self.stats = []
        self.count = self.fps = self.next_log = 0
        self.ended = self.redraw = False
        self.show_help = False

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.packet is not None:
            key = switch_at(x, y) or self.recorder.hit(x, y)
            if key:
                self.commands.append(key)

    def _events(self):
        """Apply messages from the capture worker without accepting stale redraws."""
        stream = self.stream
        while True:
            try:
                kind, value = stream.events.get_nowait()
            except queue.Empty:
                return
            if kind == "assets":
                self.view = Display(value, self.video)
                stream.render_ready.set()
            elif kind == "status" and self.visible:
                cv2.imshow(TITLE, splash(*value))
            elif kind == "still":
                if (
                    stream.paused.is_set()
                    and self.packet is not None
                    and value.source is self.packet.source
                    and value.options == stream.options
                ):
                    self.packet = value
                    self.redraw = True
            elif kind == "error":
                raise RuntimeError(value)
            elif kind == "end":
                self.ended = True

    def _command(self, cmd):
        stream = self.stream
        if cmd == "h":
            self.show_help = not self.show_help
        elif cmd == "r":
            stream.recenter.set()
            stream.paused.clear()
            self.times.clear()
        elif cmd == "m":
            self.view.mirror = not self.view.mirror
        elif cmd == "c":
            self.view.crop = not self.view.crop
        elif cmd in ("1", "2", "3", "n", "b", "t"):
            stream.change(cmd, self.packet)
        elif cmd in ("v", "f", "o") and self.packet is not None:
            self.recorder.command(cmd, stream.raw_names, self.video)
        elif cmd == " " and self.packet is not None:
            if stream.paused.is_set():
                stream.paused.clear()
                self.times.clear()
            else:
                stream.paused.set()
                if self.packet.options != stream.options:
                    stream.stills.append((self.packet, stream.options))
        else:
            return
        self.redraw = True

    def _poll_controls(self):
        # pollKey dispatches the close message. Check before imshow can reopen it.
        key = cv2.pollKey()
        if key == 27 and self.show_help:
            key = ord("h")
        if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1 or key in (27, ord("q"), ord("Q")):
            return False
        if self.view is not None and key >= 0:
            self.commands.append(chr(key & 255).lower())
        while self.commands:
            self._command(self.commands.popleft())
        return True

    def _next_frame(self):
        if self.stream.paused.is_set():
            time.sleep(0.015)
            return False
        try:
            # The final frame can still be waiting after the worker signals end.
            self.packet = self.stream.frames.get(timeout=0.0 if self.ended else 0.008)
        except queue.Empty:
            return False
        self.count += 1
        now = time.perf_counter()
        self.times.append(now)
        if len(self.times) > 2:
            self.fps = (len(self.times) - 1) / (now - self.times[0])
        return True

    def _log(self, start):
        packet = self.packet
        end = time.perf_counter()
        self.stats.append((packet.fit_ms, (end - start) * 1000, (end - packet.source.read_at) * 1000))
        if end > self.next_log:
            print(
                f"Display {self.count}  input {packet.source.fps:.1f} fps  preview {self.fps:.1f} fps  "
                f"{packet.state}  {packet.options}  "
                f"median ms [fit+UE, draw, capture-read to submit]",
                np.median(self.stats, axis=0).round(1),
                flush=True,
            )
            self.stats.clear()
            self.next_log = end + (3.0 if self.count < 300 else 15.0)

    def _draw(self, fresh):
        start = time.perf_counter()
        paused = self.stream.paused.is_set()
        image = self.view.draw(self.packet, self.fps, paused)
        self.recorder.present(image, self.packet, self.view, paused, fresh)
        if self.visible:
            # The recorder may be encoding the original buffer on its worker thread.
            if self.show_help:
                image = with_legend(image, self.packet.options.compare_a)
            cv2.imshow(TITLE, image)
        if fresh:
            self._log(start)
            if self.video and self.count == self.args.shot:
                cv2.imwrite(str(WORK / "live_video_test.png"), image)

    def run(self):
        if self.visible:
            window(self.stream.options)
            cv2.setMouseCallback(TITLE, self.on_mouse)
        self.stream.worker.start()
        try:
            while not self.ended:
                self.redraw = False
                self._events()
                if self.visible and not self._poll_controls():
                    break
                fresh = self._next_frame()
                if (self.redraw or fresh) and self.packet is not None:
                    self._draw(fresh)
        finally:
            self.stream.stop.set()
            self.recorder.finish()
            if self.visible:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            self.stream.worker.join()
        print("Preview closed", self.count, "frames", flush=True)


def preview(args):
    u32.SetProcessDPIAware()
    cv2.setNumThreads(1)
    Preview(args).run()
