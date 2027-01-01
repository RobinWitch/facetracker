"""One user-started take. Both videos and the diagnostic data use the same clock."""

import csv
import datetime
import json
import queue
import shutil
import threading
import traceback
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..tracking.channels import COUNT, OUTPUT_KEYS
from .frames import FaceSample, FrameCurves
from .options import LiveOptions

# Import the optional codec before capture starts. A cold import on the recording
# thread can otherwise consume its whole frame queue. No files are opened here.
try:
    import av
except (ImportError, OSError):
    av = None

TIMEBASE = Fraction(1, 1000)
BLOCK = 300
COLUMNS = (
    "frame",
    "time_ms",
    "source_frame",
    "source_generation",
    "state",
    "calibration",
    "mode",
    "a_subtract",
    "b_subtract",
    "b_shape",
    "refine",
    "mirror",
    "crop",
    "capture_fps",
    "fit_ms",
    "dt_ms",
    "face_score",
    "tongue_score",
    "record_skips",
    "revised",
)


@dataclass(slots=True)
class TrackRow:
    """Only this lightweight data remains in memory for a 300-frame block."""

    number: int
    ms: int
    face: FaceSample | None
    curves: FrameCurves | None
    revised: bool


@dataclass(slots=True)
class PendingPair:
    """One source image and matching preview, without the full UE vertex arrays."""

    row: TrackRow
    source: object
    preview: np.ndarray
    state: str
    options: LiveOptions
    fit_ms: float
    mirror: bool
    crop: bool
    skips: int

    def metadata(self, calibration):
        face = self.row.face
        return dict(
            frame=self.row.number,
            time_ms=self.row.ms,
            source_frame=self.source.index,
            source_generation=self.source.generation,
            state=self.state,
            calibration=calibration,
            mode=self.options.mode,
            a_subtract=int(self.options.a_subtract),
            b_subtract=int(self.options.b_subtract),
            b_shape=int(self.options.b_shape),
            refine=int(self.options.refine),
            mirror=int(self.mirror),
            crop=int(self.crop),
            capture_fps=round(self.source.fps, 3),
            fit_ms=round(self.fit_ms, 3),
            dt_ms=round(face.dt * 1000, 3) if face else "",
            face_score=face.confidence if face else "",
            tongue_score=face.tongue_score if face and np.isfinite(face.tongue_score) else "",
            record_skips=self.skips,
            revised=int(self.row.revised),
        )


class Movie:
    def __init__(self, stack, path, shape, rate, crf):
        self.size = h, w = shape[:2]
        self.file = stack.enter_context(av.open(str(path), "w", format="mp4"))
        self.video = self.file.add_stream("libx264", rate=rate)
        self.video.width, self.video.height = w, h
        self.video.pix_fmt = "yuv420p" if not (w % 2 or h % 2) else "yuv444p"
        self.video.time_base = self.video.codec_context.time_base = TIMEBASE
        self.video.codec_context.thread_count = 3
        self.video.options = {
            "crf": str(crf),
            "preset": "veryfast",
            "tune": "zerolatency",
            "g": str(rate),
            "bf": "0",
        }
        stack.callback(self.flush)

    def write(self, image, ms):
        if image.shape[:2] != self.size:
            raise ValueError("Camera resolution changed. Start a new take.")
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts, frame.time_base = ms, TIMEBASE
        for packet in self.video.encode(frame):
            self.file.mux(packet)

    def flush(self):
        for packet in self.video.encode():
            self.file.mux(packet)


def save_calibration(path, cal):
    """The take may start after calibration. Keep its numeric references, never earlier RGB."""
    obs = cal.fitters[True].o
    values = dict(
        point_ids=obs.obs,
        vertex_ids=obs.idx,
        fit_mask=obs.fit,
        identity_cm=obs.identity,
        a_zero=cal.rest_a.zero,
        a_axes=cal.rest_a.axes,
    )
    for shape, fitter in cal.fitters.items():
        values[f"eye_normal_shape{int(shape)}"] = [fitter.eye_normal[k] for k in (924, 894)]
        for refine in (False, True):
            name = f"b_zero_shape{int(shape)}_refine{int(refine)}"
            values[name] = cal.rest_b[shape, refine].zero
            if cal.legacy is not None:
                values["legacy_" + name] = cal.legacy.rest_b[shape, refine].zero
    np.savez(path, **values)


class Take:
    """The UI submits only complete pairs. A slow encoder cannot stall tracking."""

    def __init__(self, root, raw_names, video):
        if av is None:
            raise RuntimeError("Recording needs PyAV in the viewer's Python environment")
        self.path = Path(root) / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.path.mkdir(parents=True, exist_ok=False)
        self.raw_names = tuple(raw_names)
        self.info = dict(
            source="file" if video else "camera",
            audio=False,
            frame_base=1,
            format_version=2,
            block_frames=BLOCK,
            time_unit="ms",
            state="recording",
        )
        self.queue = queue.Queue(maxsize=12)
        self.stop = threading.Event()
        self.error = None
        self.count = self.ms = self.skips = self.markers = self.written = 0
        self.last_stamp = self.last_source = None
        self.elapsed = 0.0
        self.save_status()
        with (self.path / "markers.csv").open("w", newline="", encoding="utf8") as f:
            csv.writer(f).writerow(("marker", "frame", "time_ms", "source_frame"))
        self.thread = threading.Thread(target=self.run, name="ABRecording")
        self.thread.start()
        print("Recording started", self.path, flush=True)

    def save_status(self):
        temp = self.path / "session.tmp"
        temp.write_text(json.dumps(self.info, indent=2), encoding="utf8")
        temp.replace(self.path / "session.json")

    def mark(self):
        if not self.count:
            return
        with (self.path / "markers.csv").open("a", newline="", encoding="utf8") as f:
            csv.writer(f).writerow((self.markers + 1, self.count, self.ms, self.last_source))
        self.markers += 1
        print("Marker", self.markers, self.count, self.ms, flush=True)

    def submit(self, image, packet, mirror, crop, stamp):
        # Only the UI produces queue entries. If full, drop the entire pair.
        if self.queue.full():
            self.skips += 1
            stamp()
            return
        sample, state, data, options, fit_ms, _ = packet
        if self.count:
            delta = (
                sample.read_at - self.last_stamp
                if self.last_stamp is not None
                else 1 / max(sample.fps, 1.0)
            )
            self.elapsed += max(0.001, delta)
            self.ms = max(self.ms + 1, round(self.elapsed * 1000))
        self.count += 1
        self.last_stamp, self.last_source = sample.read_at, sample.index
        stamp()
        # Do not retain UE vertex buffers across the encoding queue.
        face, curves = (data.sample, data.curves) if data is not None else (None, None)
        row = TrackRow(self.count, self.ms, face, curves, options.revised)
        self.queue.put_nowait(
            PendingPair(row, sample, image, state, options, fit_ms, mirror, crop, self.skips)
        )

    def close(self):
        self.stop.set()
        self.thread.join()
        self.info.update(
            state="error" if self.error else ("complete" if self.written else "empty"),
            frames=self.written,
            last_time_ms=self.ms,
            markers=self.markers,
            record_skips=self.skips,
            error=self.error,
        )
        self.save_status()
        print("Recording closed", self.path, self.info, flush=True)

    def _open_movies(self, stack, item):
        rate = max(1, min(120, round(item.source.fps)))
        shape = item.source.image.shape
        preview_shape = item.preview.shape
        self.info.update(input_wh=list(shape[1::-1]), preview_wh=list(preview_shape[1::-1]))
        return (
            Movie(stack, self.path / "input.mp4", shape, rate, 14),
            Movie(stack, self.path / "preview.mp4", preview_shape, rate, 17),
        )

    def _pending(self):
        while not self.stop.is_set() or not self.queue.empty():
            try:
                yield self.queue.get(timeout=0.04)
            except queue.Empty:
                continue

    def run(self):
        try:
            with ExitStack() as stack:
                f = stack.enter_context(
                    (self.path / "frames.csv").open("w", newline="", encoding="utf8")
                )
                rows = csv.DictWriter(f, fieldnames=COLUMNS)
                rows.writeheader()
                block = []
                last_calibration = None
                calibration_id = 0
                for item in self._pending():
                    row = item.row
                    if (row.number - 1) % 60 == 0 and shutil.disk_usage(self.path).free < 256 * 1024**2:
                        self.error = "Low disk space"
                        break
                    if row.number == 1:
                        original, preview = self._open_movies(stack, item)
                    if (
                        item.source.image.shape[:2] != original.size
                        or item.preview.shape[:2] != preview.size
                    ):
                        self.error = "Camera resolution changed. Start a new take."
                        break
                    calibration = row.face.calibration if row.face else None
                    if calibration is not None and calibration is not last_calibration:
                        last_calibration = calibration
                        calibration_id += 1
                        save_calibration(self.path / f"neutral_{calibration_id:03d}.npz", calibration)
                    preview.write(item.preview, row.ms)
                    original.write(item.source.image, row.ms)
                    rows.writerow(item.metadata(calibration_id if calibration else 0))
                    block.append(row)
                    self.written = row.number
                    if len(block) == BLOCK:
                        self.save_block(block)
                        block.clear()
                        f.flush()
                if block:
                    self.save_block(block)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            traceback.print_exc()

    def save_block(self, block):
        # Fixed row order even when the face is lost. Missing estimates are NaN.
        n = len(block)
        values = {
            k: np.full((n, *s), np.nan, np.float32)
            for k, s in (
                ("xy", (1573, 2)),
                ("raw", (len(self.raw_names),)),
                ("rotation", (3, 3)),
                ("position_cm", (3,)),
                ("A_inverse", (COUNT,)),
                ("A_raw", (COUNT,)),
                ("A", (COUNT,)),
                ("B_first", (COUNT,)),
                ("B_raw", (COUNT,)),
                ("B", (COUNT,)),
            )
        }
        for j, row in enumerate(block):
            face, curves = row.face, row.curves
            if face is None:
                continue
            values["xy"][j], values["raw"][j] = face.points, face.raw
            values["rotation"][j], values["position_cm"][j] = face.rotation, face.position
            values["A_inverse"][j] = face.a
            values["A_raw"][j] = face.raw_a(row.revised)
            values["A"][j] = curves.a
            if curves.b_first is not None:
                values["B_first"][j] = curves.b_first
                values["B_raw"][j] = curves.b_raw
                values["B"][j] = curves.b
        np.savez(
            self.path / f"tracks_{block[0].number:06d}.npz",
            frame=[r.number for r in block],
            time_ms=[r.ms for r in block],
            arkit_names=OUTPUT_KEYS,
            raw_names=self.raw_names,
            **values,
        )
