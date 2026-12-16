"""Recording of the camera's whole field of view as an MP4, to replay a tracking afterwards with another tracker (MIL, KCF, CSRT ...) on the same footage.

What is written, in DIR (the video service's `DUCALE_RECORD_DIR`, `/data/video` on the Jetson's NVMe, `~/video` on its card when that is missing), for one recording named after the date and time it started
(`2026-12-15_19-31-38`, the session clock of the ducale logs, so the files line up with them and with the tlog):

  DATE.mp4          the pictures: the whole field of view (the crop never moves), in colour, 1280 x 720 (`DUCALE_RECORD_W/H`), H.264, a plain MP4
                    (the index is reserved up front and rewritten every second: a power cut or a crash loses the last second, not the file). Every picture carries its real time, so a gap where pictures
                    were dropped is a gap in the video, not a shift.
  DATE.events.jsonl one JSON line per event: `recording` (the settings), `first_frame` (`t_frame`: the clock time, seconds since 1970 like the ducale
                    logs, of the first picture: the time of a picture is `t_frame` + its time in the MP4), then what the tracker was told or said
                    (`track_start` with the box the VLM found, its age, the zoom and the view; `started`, `lost`, `stopped`), each with its time `t`.

`FrameRecorder.push` never blocks the pipeline: pictures go to a short queue and a thread encodes and writes them, and when the queue is full the
picture is dropped (and counted). It stops by itself when the disk is nearly full or after `max_s`. The encoder is GStreamer's x264 (`Mp4Writer`), on
the CPU: the Orin Nano has no hardware encoder; `make_writer` is the seam for another one (and for the tests)."""
import json
import os
import re
import shutil
import threading
import time
from collections import deque

SUFFIX = ".mp4"


def session_name(t=None):
    return time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(t))


def read_events(path):
    """The events of a recording (the .events.jsonl next to the .mp4, or given directly); [] when there is none."""
    if path.endswith(SUFFIX):
        path = path[:-len(SUFFIX)] + ".events.jsonl"
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except OSError:
        return []


class Mp4Writer:
    """Pictures (I420 bytes by default, `fmt="GRAY8"` for grey: width x height pixels) -> an H.264 MP4 through its own small GStreamer
    pipeline (appsrc ... mp4mux), independent of the video service's pipeline. A plain MP4 (every player and OpenCV read it), muxed so that it survives a
    crash: space for the index is reserved at the start (`max_s` plus a margin) and the index is rewritten every second, so a power cut loses the last
    second, not the file. (GStreamer 1.20's fragmented MP4, the Jetson's, has one `trun` box per sample, which decoders read as one picture a second.) The picture's time becomes its presentation time. `quantizer`: x264's
    constant quality (lower = better, bigger); `threads`: the encoder's, so that it leaves cores to the stream and the VLM."""

    def __init__(self, path, width, height, fps=20, quantizer=23, max_s=1200, fmt="I420", threads=2):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self.Gst, self.width, self.height, self.t0, self.frame_s = Gst, width, height, None, 1.0 / fps
        self.size = width * height if fmt == "GRAY8" else width * height * 3 // 2
        self.pipeline = Gst.parse_launch(
            f"appsrc name=src is-live=false format=time block=false max-bytes=4000000 "
            f"caps=video/x-raw,format={fmt},width={width},height={height},framerate={fps}/1 "
            f"! videoconvert ! x264enc speed-preset=ultrafast pass=quant quantizer={quantizer} threads={threads} key-int-max={fps} bframes=0 "
            f"! video/x-h264,stream-format=avc,alignment=au "
            f"! mp4mux reserved-max-duration={int((max_s * 1.1 + 10) * 1e9)} reserved-moov-update-period=1000000000 "
            f"! filesink location={path}")
        self.src = self.pipeline.get_by_name("src")
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("could not start the MP4 encoder (is x264enc installed?)")

    def write(self, picture, t):
        """Returns the time of the first picture (the MP4's zero) on the first call, so that it can be logged; None after."""
        Gst = self.Gst
        first = None
        if self.t0 is None:
            self.t0 = first = t
        data = picture.tobytes() if hasattr(picture, "tobytes") else bytes(picture)
        if len(data) != self.size:
            raise ValueError(f"picture of {len(data)} bytes, expected {self.size} ({self.width}x{self.height})")
        buf = Gst.Buffer.new_wrapped(data)
        buf.pts = buf.dts = int(max(0.0, t - self.t0) * Gst.SECOND)
        buf.duration = int(self.frame_s * Gst.SECOND)
        ret = self.src.emit("push-buffer", buf)
        if ret != Gst.FlowReturn.OK:
            raise RuntimeError(f"the MP4 encoder refused a picture ({ret.value_nick})")
        return first

    def close(self):
        Gst = self.Gst
        try:
            self.src.emit("end-of-stream")
            bus = self.pipeline.get_bus()
            bus.timed_pop_filtered(10 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)     # the file is complete once the muxer saw EOS
        finally:
            self.pipeline.set_state(Gst.State.NULL)


class FrameRecorder:
    """`make_writer(path)` gives an object with write(picture, t) (-> the time of the first picture on the first call) and close(); see Mp4Writer. `on_stop()` is
    called once when a recording ends, whatever the reason (the pipeline then closes its valve)."""

    def __init__(self, folder, make_writer, on_stop=None, clock=time.time, min_free_mb=1024, max_s=1200, queue=40, disk_free=None):
        self.folder, self.make_writer, self.on_stop, self.clock = folder, make_writer, on_stop, clock
        self.min_free_mb, self.max_s, self.queue_len = min_free_mb, max_s, queue
        self.disk_free = disk_free or (lambda: shutil.disk_usage(self.folder).free)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue = deque()
        self._reset()

    def _reset(self):
        self.name, self.started, self.ended, self.frames, self.dropped = None, None, None, 0, 0
        self.reason, self._writer, self._events, self._thread, self._active, self._path = None, None, None, None, False, None

    @property
    def active(self):
        return self._active

    def start(self, name=None):
        """-> status. Raises RuntimeError when one is running, or when the disk is already too full."""
        os.makedirs(self.folder, exist_ok=True)
        with self._lock:
            if self._active:
                raise RuntimeError(f"already recording ({self.name})")
            if self.disk_free() < self.min_free_mb * 1e6:
                raise RuntimeError(f"not enough disk space ({self.disk_free() / 1e6:.0f} MB free, {self.min_free_mb} MB needed)")
            name = re.sub(r"[^A-Za-z0-9_.-]", "_", name or "") or session_name(self.clock())
            if os.path.exists(os.path.join(self.folder, name + SUFFIX)):
                name += "_" + session_name(self.clock())[-8:]
            self._reset()
            self.name, self.started, self.reason = name, self.clock(), None
            self._path = os.path.join(self.folder, name + SUFFIX)
            self._writer = self.make_writer(self._path)
            self._events = open(os.path.join(self.folder, name + ".events.jsonl"), "w")
            self._active = True
            self._queue.clear()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        self.event("recording", max_s=self.max_s, min_free_mb=self.min_free_mb)
        return self.status()

    def push(self, picture, t=None):
        """Called by the pipeline for every picture while the valve is open. Never waits."""
        if not self._active:
            return
        t = self.clock() if t is None else t
        with self._cond:
            if not self._active:
                return
            if len(self._queue) >= self.queue_len:
                self.dropped += 1
                return
            self._queue.append((t, picture))
            self._cond.notify()

    def event(self, kind, **info):
        """One line in the events file (ignored when nothing is recording)."""
        with self._lock:
            if not self._active or self._events is None:
                return
            self._events.write(json.dumps(dict({"t": round(self.clock(), 3)}, **info, kind=kind)) + "\n")
            self._events.flush()

    def _run(self):
        last_check = 0.0
        while True:
            with self._cond:
                if self._active and not self._queue:
                    self._cond.wait(0.5)
                done = not self._active and not self._queue
                item = self._queue.popleft() if self._queue else None
            if done:
                self._close_files()
                return
            now = self.clock()
            if now - last_check > 1.0:
                last_check = now
                if now - self.started > self.max_s:
                    self._finish("the maximum length was reached")
                elif self.disk_free() < self.min_free_mb * 1e6:
                    self._finish("the disk is nearly full")
            if item is None:
                continue
            try:
                first = self._writer.write(item[1], item[0])
                self.frames += 1
                if first is not None:
                    self.event("first_frame", t_frame=first)
            except Exception as e:                        # a full disk, a bad picture: end the recording, say why
                self._finish(f"write error: {type(e).__name__}: {e}")

    def _finish(self, reason):
        with self._cond:
            if not self._active:
                return False
            self._active, self.reason, self.ended = False, reason, self.clock()
            self._cond.notify_all()
        callback = self.on_stop
        if callback is not None:
            callback()
        return True

    def stop(self, reason="stopped"):
        """Ends the recording (the file is complete when this returns) and gives its summary (status), or None when nothing was recording."""
        if not self._finish(reason):
            return None
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(15)
        self._close_files()
        return self.status()

    def _close_files(self):
        with self._lock:
            writer, events, self._writer, self._events = self._writer, self._events, None, None
        if writer is not None:
            try:
                writer.close()
            except Exception as e:
                self.reason = f"{self.reason}; closing the file failed: {e}"
        if events is not None:
            events.close()

    def size_mb(self):
        try:
            return round(os.path.getsize(self._path) / 1e6, 1) if self._path else 0.0
        except OSError:
            return 0.0

    def status(self):
        out = {"active": self._active, "name": self.name, "frames": self.frames, "dropped": self.dropped,
               "mb": self.size_mb(), "reason": self.reason, "max_s": self.max_s}
        if self.started is not None:
            out["seconds"] = round((self.clock() if self._active else self.ended) - self.started, 1)
        try:
            out["free_mb"] = round(self.disk_free() / 1e6)
        except OSError:
            out["free_mb"] = None
        return out

    def files(self, limit=10):
        """The recordings in the folder, newest first: name and size."""
        try:
            names = sorted((f for f in os.listdir(self.folder) if f.endswith(SUFFIX)), reverse=True)[:limit]
            return [{"name": n[:-len(SUFFIX)], "mb": round(os.path.getsize(os.path.join(self.folder, n)) / 1e6, 1)} for n in names]
        except OSError:
            return []
