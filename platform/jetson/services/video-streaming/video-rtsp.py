#!/usr/bin/env python3
"""RTSP server for the drone camera.

Serves rtsp://<jetson>:8554/video to any client on the hotspot -- no
hardcoded ground-station IP. Each client gets its own unicast RTP flow,
so 802.11 link-layer retries apply (unlike UDP broadcast, which is
unacknowledged on WiFi and would shred a 10 Mbit/s stream).

Pipeline notes (measured on this board, Orin Nano / L4T R36.4.4):
  - Decode, crop and scale are all on the Jetson's hardware (2026-12-09): nvv4l2decoder mjpeg=1 (JPEG engine) and nvvidconv (VIC) with the
    crop as its properties. The frames stay in NVMM (GPU-side) memory until nvvidconv writes the 1280x720 I420 picture. Before that: jpegdec
    (software, single-threaded, 4K capped around 23 fps, ~40 ms of CPU a frame) and videocrop + videoscale. Do NOT put a software element
    (videocrop, videoscale) on a 4K frame copied out of NVMM: the copy fails ("NvBufSurfaceCopy: buffer size mismatch") once the crop changes,
    and the picture is garbage or solid green (seen on 2026-12-09).
    nvjpegdec is broken here (<2.5 fps) and avdec_mjpeg is slower.
  - No NVENC on Orin Nano, so x264enc speed-preset must stay 'ultrafast';
    veryfast drops to 18 fps, faster to 13.
  - bitrate 10000 costs ~0.6 fps vs 4000 and is the main quality win.
  - shared=True   -> one camera pipeline serves all clients.
  - suspend_mode=NONE -> pipeline keeps running when clients disconnect,
    so /snapshot (and the vision API) keep working with nobody watching.

Virtual zoom / pan / tilt
  The sensor delivers 3840x2160. A videocrop + videoscale pair cuts a 16:9
  window out of it and scales it to a fixed 1280x720, so the encoder never
  renegotiates. The window is described by (cx, cy, zoom):
    cx, cy  centre of the window, in FULL-FRAME source pixels (0..3840, 0..2160)
    zoom    relative to the full frame: window width = 3840 / zoom
            x1 = whole sensor (downscaled, the default), x3 = native 1:1 crop,
            above x3 is upscaled.
  Changes are animated (default 2 s, geometric zoom + smoothstep easing).

  HTTP API (JSON, port 8080, only from localhost / hotspot / USB subnets):
    GET  /view
    POST /view   {"zoom": 3}                          zoom around current centre
                 {"cx": 1920, "cy": 1080, "zoom": 3}  absolute, source pixels
                 optional "duration": seconds (0 = instant, default 2)
    POST /vlm/query|detect|encode, GET /vlm/health
                 forwarded to the vision service (127.0.0.1:8090, services/vision-api),
                 so everything is reachable on this one port. 502 if it is down.
    GET  /snapshot?cx=&cy=&zoom=     JPEG (1280x720) cut from the live 4K frame,
                 independent of the current view. Default = the whole field of
                 view. Headers X-Rect "left,top,width,height" (source pixels) and
                 X-Source give the exact region. Used by the vision API.

Env overrides:
  VIEW_API_PORT=8080    HTTP API port (0 = disable)
  VIEW_DURATION=2.0     default transition time in seconds
  VIEW_ZOOM_MAX=6       maximum zoom
  VIEW_ZOOM_DEFAULT=2   zoom at boot
"""
import ipaddress
import json
import math
import os
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlparse

import gi

gi.require_version('Gst', '1.0')
gi.require_version('GstRtspServer', '1.0')
from gi.repository import Gst, GstRtspServer, GLib  # noqa: E402

Gst.init(None)

PORT = '8554'
MOUNT = '/video'

SRC_W, SRC_H = 3840, 2160
OUT_W, OUT_H = 1280, 720

# A queue right after the decoder puts decode (single-threaded, ~43 ms per 4K
# frame) and crop/scale/convert/encode in separate streaming threads. Without
# it everything shares one thread and any extra work in the crop stage delays
# decoding the next frame. Buffer limits are by count only (a 4K I420 frame is
# 12 MB, above the queue's default byte limit).
DECODE_QUEUE = '! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 '

# The tracker's picture: the whole field of view, reduced on the VIC to TRACK_W x TRACK_H (I420: the first TRACK_W*TRACK_H bytes are the grey
# picture, which is all the tracker needs). 960x540 keeps 5 seconds of frames (the VLM takes 2-3 s) in about 50 MB.
TRACK_W, TRACK_H = int(os.environ.get("TRACK_W", "960")), int(os.environ.get("TRACK_H", "540"))

# The recording's picture: the whole field of view in colour (I420), 1280x720 by default. A recording is never started while tracking: both ask the
# pipeline for a whole-view copy, the encode below is the heavy part. DUCALE_RECORD_W / _H = 960 / 540 if the CPU does not keep up.
REC_W, REC_H = int(os.environ.get("DUCALE_RECORD_W", "1280")), int(os.environ.get("DUCALE_RECORD_H", "720"))

def build_pipeline():
    """The GStreamer launch string. The 4K MJPEG is decoded on the JPEG engine (nvv4l2decoder mjpeg=1), and both crops (the streamed view and the
    on-demand snapshot) are done by nvvidconv, which reads the NVMM frame and writes a fixed 1280x720 I420 picture: the output caps never change, so
    changing the crop every frame never renegotiates, and no 4K frame is ever copied to system memory. Measured on files (2026-12-09): 18 ms of CPU
    a frame for this against 51 ms with jpegdec + videocrop + videoscale."""
    # nvvidconv crop properties are absolute coordinates (left/top/right/bottom).
    crop = ('! nvvidconv name=%s interpolation-method=2 '
            'left=1280 right=2560 top=720 bottom=1440 '
            '! video/x-raw,format=I420,width=1280,height=720 ')
    return (
        'v4l2src device=/dev/video0 '
        '! image/jpeg,width=3840,height=2160,framerate=20/1 '
        # num-extra-surfaces: the tee's queues hold up to 3 decoded frames, the decoder must not starve
        '! jpegparse ! nvv4l2decoder mjpeg=1 num-extra-surfaces=4 '
        '! tee name=raw '
        'raw. ' + DECODE_QUEUE + (crop % 'vcrop') +
        '! videoconvert '
        '! queue max-size-buffers=4 leaky=downstream '
        '   ! video/x-raw,format=I420 '
        '   ! x264enc tune=zerolatency bitrate=10000 speed-preset=ultrafast '
        '     threads=4 sliced-threads=false key-int-max=20 '
        '   ! h264parse ! rtph264pay name=pay0 pt=96 config-interval=-1 '
        # On-demand snapshot branch. The valve is closed (frames dropped right
        # away) until /snapshot opens it for one frame. It sits AFTER the queue so
        # the queue's thread runs valve/crop/encode strictly one frame at a time;
        # the crop is only ever changed from that thread (snap_probe).
        'raw. ! queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream '
        '   ! valve name=snapvalve drop=true '
        '   ' + (crop % 'snapcrop') +
        '   ! videoconvert ! jpegenc quality=92 '
        '   ! appsink name=snapsink drop=true max-buffers=1 sync=false async=false '
        # Tracker branch: the valve is closed (nothing is copied, no CPU) until a `track` plan asks for frames (POST /track/prepare); the whole
        # view is fixed, the crop never changes, and the frames go to the tracker inside this process (no JPEG, no HTTP).
        + ('raw. ! queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream '
           '   ! valve name=trkvalve drop=true '
           '   ! nvvidconv interpolation-method=2 left=0 right=%d top=0 bottom=%d '
           '   ! video/x-raw,format=I420,width=%d,height=%d '
           '   ! appsink name=trksink drop=true max-buffers=2 sync=false async=false' % (SRC_W, SRC_H, TRACK_W, TRACK_H))
        # Recording branch: the same whole view in colour at REC_W x REC_H (1280x720 by default), copied to this process only while a recording
        # runs (POST /record/start opens the valve), where it is encoded to an MP4 (ducale/recording.py).
        + (' raw. ! queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream '
           '   ! valve name=recvalve drop=true '
           '   ! nvvidconv interpolation-method=2 left=0 right=%d top=0 bottom=%d '
           '   ! video/x-raw,format=I420,width=%d,height=%d '
           '   ! appsink name=recsink drop=true max-buffers=2 sync=false async=false' % (SRC_W, SRC_H, REC_W, REC_H))
    )


PIPELINE = build_pipeline()

# ---------------------------------------------------------------------------
# View model: (cx, cy, zoom) with animated transitions.
# ---------------------------------------------------------------------------

VIEW_API_PORT = int(os.environ.get("VIEW_API_PORT", "8080"))
DEFAULT_DURATION = float(os.environ.get("VIEW_DURATION", "2.0"))
ZOOM_MIN = 1.0
ZOOM_MAX = float(os.environ.get("VIEW_ZOOM_MAX", "6"))
# The view at boot: centre, x2 by default (x1 = the whole sensor, x3 = the native 1:1 crop).
DEFAULT_ZOOM = float(os.environ.get("VIEW_ZOOM_DEFAULT", "2"))
DEFAULT_VIEW = (SRC_W / 2.0, SRC_H / 2.0, min(max(DEFAULT_ZOOM, ZOOM_MIN), ZOOM_MAX))
ANIM_HZ = 20.0


def _even(v):
    return int(round(v / 2.0)) * 2


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _smoothstep(u):
    u = _clamp(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class View:
    """Current/target view, advanced once per video frame.

    The animation is driven by the frame timestamps (see crop_probe), not by a
    wall-clock timer, so every frame moves by exactly one equal step no matter
    how the camera/decoder timing jitters.

    Each transition is a cubic Hermite curve from the current state to the
    target, starting with the CURRENT velocity and ending at rest. From rest it
    is exactly smoothstep (ease in/out). A new target set while still moving
    therefore continues smoothly instead of braking to a stop and restarting.
    Zoom is interpolated geometrically (in log(zoom)) so it feels like constant
    speed; the centre moves in source pixels.
    """

    def __init__(self):
        self.lock = threading.Lock()
        cx, cy, z = DEFAULT_VIEW
        self.target = (cx, cy, math.log(z))
        self.start = self.target
        self.v0 = (0.0, 0.0, 0.0)    # velocity at t0, units per second
        self.t0 = 0.0
        self.dur = 0.0
        self.pending = None          # (target, duration) waiting for next frame
        self.cur = self.target       # state at the last rendered frame
        self.last_t = 0.0

    def _eval(self, t):
        if self.dur <= 0:
            return self.target
        u = _clamp((t - self.t0) / self.dur, 0.0, 1.0)
        h00 = 2*u**3 - 3*u**2 + 1
        h10 = u**3 - 2*u**2 + u
        h01 = -2*u**3 + 3*u**2
        return tuple(h00*p0 + h10*self.dur*v + h01*p1
                     for p0, v, p1 in zip(self.start, self.v0, self.target))

    def _velocity(self, t):
        if self.dur <= 0 or t >= self.t0 + self.dur:
            return (0.0, 0.0, 0.0)
        u = _clamp((t - self.t0) / self.dur, 0.0, 1.0)
        d00 = 6*u**2 - 6*u
        d10 = 3*u**2 - 4*u + 1
        d01 = -6*u**2 + 6*u
        return tuple((d00*p0 + d10*self.dur*v + d01*p1) / self.dur
                     for p0, v, p1 in zip(self.start, self.v0, self.target))

    def at(self, t):
        """Called once per frame with the frame timestamp (seconds)."""
        with self.lock:
            if self.pending is not None:
                # continue from where we are, at the speed we are going (both
                # computed from the OLD curve before it is replaced)
                pos, vel = self._eval(t), self._velocity(t)
                self.start, self.v0 = pos, vel
                self.target, self.dur = self.pending
                self.t0 = t
                self.pending = None
            cx, cy, lz = self._eval(t)
            lz = _clamp(lz, math.log(ZOOM_MIN), math.log(ZOOM_MAX))   # no overshoot
            self.cur = (cx, cy, lz)
            self.last_t = t
        return cx, cy, math.exp(lz)

    def snap(self):
        """Drop any animation (new pipeline => timestamps restart)."""
        with self.lock:
            if self.pending is not None:
                self.target = self.pending[0]
            self.start = self.cur = self.target
            self.v0 = (0.0, 0.0, 0.0)
            self.dur, self.t0, self.pending = 0.0, 0.0, None

    def current(self):
        with self.lock:
            cx, cy, lz = self.cur
        return cx, cy, math.exp(lz)

    def target_view(self):
        with self.lock:
            cx, cy, lz = (self.pending[0] if self.pending else self.target)
        return cx, cy, math.exp(lz)

    def remaining(self):
        with self.lock:
            if self.pending is not None:
                return self.pending[1]
            return max(0.0, self.t0 + self.dur - self.last_t)

    def set_target(self, cx, cy, zoom, duration):
        zoom = _clamp(zoom, ZOOM_MIN, ZOOM_MAX)
        # Clamp the centre to what is reachable at the target zoom, so the stored
        # state is what is actually on screen (at x1 the centre is always the
        # frame centre; zooming back in from there stays centred).
        half_w = SRC_W / zoom / 2.0
        half_h = half_w * OUT_H / OUT_W
        cx = _clamp(cx, half_w, SRC_W - half_w)
        cy = _clamp(cy, half_h, SRC_H - half_h)
        with self.lock:
            self.pending = ((cx, cy, math.log(zoom)), max(0.0, duration))


VIEW = View()

# Rectangle actually produced by the render loop: (left, top, w, h)
_current_rect = None
_applied_rect = None
_rect_lock = threading.Lock()

_applied_rect = None


def compute_rect(cx, cy, zoom):
    """Return (left, top, w, h): an even-sized 16:9 window inside the frame."""
    w = _clamp(_even(SRC_W / zoom), 2, SRC_W)
    h = _clamp(_even(w * OUT_H / OUT_W), 2, SRC_H)
    left = _clamp(_even(cx - w / 2.0), 0, SRC_W - w)
    top = _clamp(_even(cy - h / 2.0), 0, SRC_H - h)
    return left, top, w, h


def _apply_rect(vc, rect):
    """Push a rect to the crop element. Called from the streaming thread right
    before the frame is processed, so no intermediate state is ever seen."""
    global _applied_rect
    left, top, w, h = rect
    vc.set_property("left", left)            # nvvidconv: absolute coordinates
    vc.set_property("right", left + w)
    vc.set_property("top", top)
    vc.set_property("bottom", top + h)
    _applied_rect = rect


def crop_probe(pad, info, vc):
    """Runs on the streaming thread right before each frame reaches videocrop:
    advance the animation by this frame's timestamp and set the crop for it."""
    global _current_rect
    try:
        pts = info.get_buffer().pts
        t = pts / 1e9 if pts != Gst.CLOCK_TIME_NONE else time.monotonic()
        cx, cy, zoom = VIEW.at(t)
        rect = compute_rect(cx, cy, zoom)
        with _rect_lock:
            _current_rect = rect
        if rect != _applied_rect:
            _apply_rect(vc, rect)
    except Exception as e:                      # never break the video path
        print(f"view: probe error: {e}", flush=True)
    return Gst.PadProbeReturn.OK


# ---------------------------------------------------------------------------
# On-demand snapshot of any region of the live 4K frame.
# ---------------------------------------------------------------------------

_snap = {"valve": None, "crop": None, "sink": None}
_snap_lock = threading.Lock()
_snap_pending = [None]        # rect for the next frame, applied by snap_probe
_snap_applied = [None]        # (rect, pts of the first frame cut with it)


def snap_probe(pad, info, crop):
    """Runs on the snapshot branch's streaming thread before each frame reaches
    its videocrop: the only place the snapshot crop is ever written, so a frame
    can never see a half-updated rectangle (left/right/top/bottom are separate
    properties)."""
    rect = _snap_pending[0]
    if rect is not None:
        left, top, w, h = rect
        crop.set_property("left", left)                  # nvvidconv: absolute coordinates
        crop.set_property("right", left + w)
        crop.set_property("top", top)
        crop.set_property("bottom", top + h)
        _snap_pending[0] = None
        _snap_applied[0] = (rect, info.get_buffer().pts)
    return Gst.PadProbeReturn.OK


def _drain(sink):
    while sink.emit("try-pull-sample", 0) is not None:
        pass


def take_snapshot(cx, cy, zoom, timeout=3.0):
    """Return (jpeg_bytes, (left, top, w, h)) for the window (cx, cy, zoom) of
    the source frame, scaled to 1280x720. Does not touch the streamed view."""
    sink, valve = _snap["sink"], _snap["valve"]
    if sink is None or valve is None or _snap["crop"] is None:
        raise RuntimeError("video pipeline not ready")
    left, top, w, h = compute_rect(cx, cy, zoom)
    rect = (left, top, w, h)
    with _snap_lock:
        _snap_pending[0] = rect               # applied before the next frame
        _drain(sink)                          # stale frames from earlier requests
        valve.set_property("drop", False)
        deadline = time.monotonic() + timeout
        try:
            while True:
                left_s = deadline - time.monotonic()
                sample = (sink.emit("try-pull-sample", int(left_s * Gst.SECOND))
                          if left_s > 0 else None)
                if sample is None:
                    raise TimeoutError("no frame within %.1fs" % timeout)
                # A frame that was already past the crop when this request came
                # in carries the previous rectangle: only accept frames cut
                # with ours (timestamp at or after the first one that was).
                applied = _snap_applied[0]
                if (applied is not None and applied[0] == rect
                        and sample.get_buffer().pts >= applied[1]):
                    break
        finally:
            valve.set_property("drop", True)
            _drain(sink)
        buf = sample.get_buffer()
        return buf.extract_dup(0, buf.get_size()), rect


# ---------------------------------------------------------------------------
# On-board tracker: `track X` follows an object with the crop, on the pipeline's own frames (ducale/tracking.py has the logic; it is
# imported on use, so a missing OpenCV or ducale folder only makes /track answer 503, the video itself is never affected).
# ---------------------------------------------------------------------------

DUCALE_HOME = os.environ.get("DUCALE_HOME", "/home/nano/drone-ai")        # the folder that holds the ducale package
_trk = {"valve": None, "sink": None, "tracker": None, "error": None}
_trk_lock = threading.Lock()


def _trk_valve(open_):
    valve = _trk["valve"]
    if valve is not None:
        valve.set_property("drop", not open_)
        if not open_ and _trk["sink"] is not None:
            _drain(_trk["sink"])


def get_tracker():
    """The OnboardTracker (made on first use). Raises RuntimeError with a message ducale shows as it is."""
    with _trk_lock:
        if _trk["tracker"] is not None:
            return _trk["tracker"]
        if _trk["sink"] is None:
            raise RuntimeError("video pipeline not ready")
        try:
            import sys
            if DUCALE_HOME not in sys.path:
                sys.path.append(DUCALE_HOME)
            from ducale.tracking import OnboardTracker
        except Exception as e:
            raise RuntimeError(f"the tracker is not installed on the video service ({type(e).__name__}: {e})") from None
        _trk["tracker"] = OnboardTracker(_trk_valve, lambda cx, cy, z, d: VIEW.set_target(cx, cy, z, d), on_event=_record_event)
        return _trk["tracker"]


RECORD_DIR_NVME, RECORD_DIR_CARD = "/data/video", "/home/nano/video"


def record_dir():
    """Where recordings go: DUCALE_RECORD_DIR, else /data/video on the NVMe (115 GB; the root card has 57 GB and the models and system fill it) when that
    folder exists and nano can write it, else ~/video on the card (the NVMe is not mounted, or the folder was never made)."""
    return os.environ.get("DUCALE_RECORD_DIR") or (RECORD_DIR_NVME if os.access(RECORD_DIR_NVME, os.W_OK) else RECORD_DIR_CARD)


RECORD_MAX_S = float(os.environ.get("DUCALE_RECORD_MAX_S", "1200"))
_rec = {"recorder": None, "valve": None, "sink": None}


def _rec_valve(open_):
    valve = _rec["valve"]
    if valve is not None:
        valve.set_property("drop", not open_)
        if not open_ and _rec["sink"] is not None:
            _drain(_rec["sink"])


def _record_event(info):
    rec = _rec["recorder"]
    if rec is not None and rec.active:
        rec.event(info.get("kind", "event"), **{k: v for k, v in info.items() if k not in ("kind", "id")})


def get_recorder():
    """The FrameRecorder (made on first use; an H.264 MP4 of the grey pictures). Raises RuntimeError with a message ducale shows as it is."""
    with _trk_lock:
        if _rec["recorder"] is not None:
            return _rec["recorder"]
        if _rec["sink"] is None:
            raise RuntimeError("video pipeline not ready")
        try:
            import sys
            if DUCALE_HOME not in sys.path:
                sys.path.append(DUCALE_HOME)
            from ducale.recording import FrameRecorder, Mp4Writer
        except Exception as e:
            raise RuntimeError(f"the recorder is not installed on the video service ({type(e).__name__}: {e})") from None

        _rec["recorder"] = FrameRecorder(record_dir(), lambda path: Mp4Writer(path, REC_W, REC_H, quantizer=int(os.environ.get("DUCALE_RECORD_QP", "23")), max_s=RECORD_MAX_S),
                                         on_stop=lambda: _rec_valve(False),
                                         max_s=RECORD_MAX_S)
        return _rec["recorder"]


def handle_record(method, path, body):
    """The /record API -> (status, json). start: begin writing the tracker's pictures (and the events) to disk; stop; GET /record: state and files."""
    sub = path.rstrip("/")
    try:
        rec = get_recorder()
        if method == "GET" and sub == "/record":
            return 200, dict(rec.status(), recordings=rec.files())
        if method == "POST" and sub == "/record/start":
            tracker = _trk["tracker"]
            if tracker is not None and tracker.status().get("active"):
                return 409, {"error": "a tracking is running: stop it before recording"}
            _rec_valve(True)
            try:
                st = rec.start()
            except BaseException:
                _rec_valve(False)
                raise
            return 200, st
        if method == "POST" and sub == "/record/stop":
            summary = rec.stop("stopped")
            return 200, summary or dict(rec.status(), note="nothing was being recorded")
    except RuntimeError as e:
        return 503, {"error": str(e)}
    except (ValueError, TypeError, OSError) as e:
        return 400, {"error": str(e)}
    return 404, {"error": "not found"}


def trk_reader(sink):
    """Thread: hands every frame of the tracker branch to the tracker (only the grey plane), while the valve is open."""
    n = TRACK_W * TRACK_H
    while _trk["sink"] is sink:
        try:
            sample = sink.emit("try-pull-sample", 100 * Gst.MSECOND)
            tracker = _trk["tracker"]
            if tracker is None:
                continue
            tracker.tick()
            if sample is None:
                continue
            buf = sample.get_buffer()
            if buf.get_size() < n:
                continue
            import numpy as np
            tracker.push(np.frombuffer(buf.extract_dup(0, n), np.uint8).reshape(TRACK_H, TRACK_W))
        except Exception as e:
            print(f"tracker: reader error: {type(e).__name__}: {e}", flush=True)
            time.sleep(0.2)


def rec_reader(sink):
    """Thread: hands every picture of the recording branch (the whole I420 frame) to the recorder, while the valve is open."""
    n = REC_W * REC_H * 3 // 2
    while _rec["sink"] is sink:
        try:
            sample = sink.emit("try-pull-sample", 200 * Gst.MSECOND)
            rec = _rec["recorder"]
            if sample is None or rec is None or not rec.active:
                continue
            buf = sample.get_buffer()
            if buf.get_size() >= n:
                rec.push(buf.extract_dup(0, n), time.time())
        except Exception as e:
            print(f"recorder: reader error: {type(e).__name__}: {e}", flush=True)
            time.sleep(0.2)


def handle_track(method, path, body):
    """The /track API -> (status, json). prepare: start collecting frames; start: follow a box; stop; GET /track: state and events."""
    sub = path.rstrip("/")
    try:
        tracker = get_tracker()
        if method == "GET" and sub == "/track":
            return 200, tracker.status(int(body.get("since", 0)))
        if method == "POST" and sub == "/track/prepare":
            return 200, tracker.prepare()
        if method == "POST" and sub == "/track/start":
            box = body.get("box")
            if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
                return 400, {"error": "box must be [x0, y0, x1, y1] in source pixels"}
            _record_event({"kind": "track_start", "target": str(body.get("target", "object")), "box": box, "age_s": float(body.get("age_s", 0.0)),
                           "zoom": body.get("zoom"), "view": body.get("view"), "source": [SRC_W, SRC_H], "picture": [TRACK_W, TRACK_H]})
            return 200, tracker.start(str(body.get("target", "object")), box, float(body.get("age_s", 0.0)),
                                      float(body.get("zoom", 1.0)), body.get("view") or (SRC_W / 2, SRC_H / 2),
                                      None if body.get("zoom_s") is None else float(body["zoom_s"]))
        if method == "POST" and sub == "/track/stop":
            return 200, {"target": tracker.stop(str(body.get("reason", "stopped")))}
    except RuntimeError as e:
        return 503, {"error": str(e)}
    except (ValueError, TypeError) as e:
        return 400, {"error": str(e)}
    return 404, {"error": "not found"}


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

VISION_UPSTREAM = os.environ.get("VISION_UPSTREAM", "http://127.0.0.1:8090").rstrip("/")
PROXY_TIMEOUT = 120.0                 # a VLM job can take a while


def _is_proxied(path):
    """Paths served by the vision service, forwarded as they are."""
    p = path.split("?")[0].rstrip("/")
    return p == "/vlm" or p.startswith("/vlm/")


ALLOWED_NETS = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.42.0.0/24", "192.168.55.0/24")]


def _state_json():
    cx, cy, zoom = VIEW.current()
    tx, ty, tz = VIEW.target_view()
    with _rect_lock:
        rect = _current_rect or compute_rect(cx, cy, zoom)
    left, top, w, h = rect
    return {
        "cx": round(cx, 1), "cy": round(cy, 1), "zoom": round(zoom, 3),
        "target": {"cx": round(tx, 1), "cy": round(ty, 1), "zoom": round(tz, 3)},
        "transition_remaining_s": round(VIEW.remaining(), 2),
        "rect": {"left": left, "top": top, "width": w, "height": h},
        "source": {"width": SRC_W, "height": SRC_H},
        "output": {"width": OUT_W, "height": OUT_H},
        "zoom_range": [ZOOM_MIN, ZOOM_MAX],
    }


def _num(body, key):
    v = body.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"'{key}' must be a finite number")
    return float(v)


def handle_post_view(body):
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    known = {"cx", "cy", "zoom", "duration"}
    extra = set(body) - known
    if extra:
        raise ValueError(f"unknown field(s): {', '.join(sorted(extra))}")
    tx, ty, tz = VIEW.target_view()
    cx, cy, zoom = _num(body, "cx"), _num(body, "cy"), _num(body, "zoom")
    dur = _num(body, "duration")
    if zoom is not None and not (ZOOM_MIN <= zoom <= ZOOM_MAX):
        raise ValueError(f"zoom must be within {ZOOM_MIN}..{ZOOM_MAX}")
    if dur is not None and not (0 <= dur <= 30):
        raise ValueError("duration must be within 0..30 seconds")
    VIEW.set_target(tx if cx is None else cx,
                    ty if cy is None else cy,
                    tz if zoom is None else zoom,
                    DEFAULT_DURATION if dur is None else dur)


class ApiHandler(BaseHTTPRequestHandler):
    server_version = "view-api/1"

    def log_message(self, fmt, *args):   # keep journald quiet
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode() + b"\n"
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _allowed(self):
        try:
            ip = ipaddress.ip_address(self.client_address[0])
        except ValueError:
            return False
        return any(ip in n for n in ALLOWED_NETS)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 4096:
            raise ValueError("body too large")
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw or b"{}")

    def do_GET(self):
        if not self._allowed():
            return self._send(403, {"error": "forbidden"})
        if _is_proxied(self.path):
            return self._proxy("GET")
        url = urlparse(self.path)
        path = url.path.rstrip("/")
        if path == "/view":
            return self._send(200, _state_json())
        if path == "/snapshot":
            return self._snapshot(parse_qs(url.query))
        if path == "/record":
            return self._send(*handle_record("GET", path, {}))
        if path == "/track":
            q = parse_qs(url.query)
            return self._send(*handle_track("GET", path, {"since": (q.get("since") or ["0"])[0]}))
        self._send(404, {"error": "not found"})

    def _proxy(self, method):
        """Forward the request to the vision service and relay its answer
        (status, content type and body, so JSON and overlay images both work)."""
        body = None
        if method == "POST":
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._send(400, {"error": "bad Content-Length"})
            if n > 8192:
                return self._send(400, {"error": "body too large"})
            body = self.rfile.read(n)
        headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
        if self.headers.get("Host"):
            headers["Host"] = self.headers["Host"]     # lets it build URLs for this address
        req = urllib.request.Request(VISION_UPSTREAM + self.path, data=body,
                                     method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=PROXY_TIMEOUT) as r:
                status, hdrs, data = r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:            # 4xx/5xx from the service: relay
            status, hdrs, data = e.code, e.headers, e.read()
        except (urllib.error.URLError, OSError) as e:
            return self._send(502, {"error": f"vision service unavailable: {e}",
                                    "code": "vision_unavailable", "retry_after_s": 10})
        self.send_response(status)
        self.send_header("Content-Type", hdrs.get("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(data)))
        for h in ("Cache-Control", "Retry-After"):
            if hdrs.get(h):
                self.send_header(h, hdrs[h])
        self.end_headers()
        self.wfile.write(data)

    def _snapshot(self, q):
        try:
            def f(name, default):
                return float(q[name][0]) if name in q else default
            cx, cy = f("cx", SRC_W / 2.0), f("cy", SRC_H / 2.0)
            zoom = f("zoom", 1.0)
            if not all(math.isfinite(v) for v in (cx, cy, zoom)):
                raise ValueError("non-finite value")
            if not (ZOOM_MIN <= zoom <= ZOOM_MAX):
                raise ValueError(f"zoom must be within {ZOOM_MIN}..{ZOOM_MAX}")
        except ValueError as e:
            return self._send(400, {"error": str(e)})
        try:
            jpeg, rect = take_snapshot(cx, cy, zoom)
        except TimeoutError as e:
            return self._send(504, {
                "error": f"{e}: the camera pipeline is not running. It only runs while a "
                         "stream client is connected: is video-keepalive.service active?",
                "code": "video_no_frame", "retry_after_s": 5})
        except RuntimeError as e:
            return self._send(503, {"error": str(e)})
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(jpeg)))
        self.send_header("X-Rect", "%d,%d,%d,%d" % rect)
        self.send_header("X-Source", f"{SRC_W}x{SRC_H}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(jpeg)

    def do_POST(self):
        if not self._allowed():
            return self._send(403, {"error": "forbidden"})
        if _is_proxied(self.path):
            return self._proxy("POST")
        path = self.path.rstrip("/")
        try:
            if path == "/view":
                handle_post_view(self._body())
            elif path.startswith("/track/"):
                return self._send(*handle_track("POST", path, self._body()))
            elif path.startswith("/record/"):
                return self._send(*handle_record("POST", path, self._body()))
            else:
                return self._send(404, {"error": "not found"})
        except (ValueError, json.JSONDecodeError) as e:
            return self._send(400, {"error": str(e)})
        self._send(200, _state_json())


def api_loop():
    while True:
        try:
            srv = ThreadingHTTPServer(("0.0.0.0", VIEW_API_PORT), ApiHandler)
            srv.daemon_threads = True
            print(f"view API on :{VIEW_API_PORT}", flush=True)
            srv.serve_forever()
        except Exception as e:
            print(f"view API: {e}; retrying in 3s", flush=True)
            time.sleep(3)


class CameraFactory(GstRtspServer.RTSPMediaFactory):
    def __init__(self):
        super().__init__()
        self.set_launch('( %s )' % PIPELINE)
        self.set_shared(True)
        self.set_suspend_mode(GstRtspServer.RTSPSuspendMode.NONE)
        self.set_latency(0)


def on_media_configure(factory, media):
    """Hook the per-frame crop probe onto the shared media's videocrop."""
    global _applied_rect
    pipeline = media.get_element()
    vc = pipeline.get_by_name('vcrop')
    if vc is None:
        print("view: videocrop NOT FOUND", flush=True)
        return
    VIEW.snap()
    _applied_rect = None
    _snap.update(valve=pipeline.get_by_name('snapvalve'),
                 crop=pipeline.get_by_name('snapcrop'),
                 sink=pipeline.get_by_name('snapsink'))
    if None in _snap.values():
        print("view: snapshot branch NOT FOUND", flush=True)
    else:
        _snap["crop"].get_static_pad('sink').add_probe(
            Gst.PadProbeType.BUFFER, snap_probe, _snap["crop"])
    rec = _rec["recorder"]
    if rec is not None:
        rec.stop("the video pipeline restarted")
    _rec.update(valve=pipeline.get_by_name('recvalve'), sink=pipeline.get_by_name('recsink'))
    if _rec["valve"] is None or _rec["sink"] is None:
        print("recorder: branch NOT FOUND", flush=True)
        _rec.update(valve=None, sink=None)
    else:
        threading.Thread(target=rec_reader, args=(_rec["sink"],), daemon=True).start()
    old = _trk["tracker"]
    if old is not None:                                          # a new pipeline: whatever was following belongs to the old one
        old.stop("the video pipeline restarted")
    _trk.update(valve=pipeline.get_by_name('trkvalve'), sink=pipeline.get_by_name('trksink'))
    if _trk["valve"] is None or _trk["sink"] is None:
        print("tracker: branch NOT FOUND", flush=True)
        _trk.update(valve=None, sink=None)
    else:
        threading.Thread(target=trk_reader, args=(_trk["sink"],), daemon=True).start()
    vc.get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER, crop_probe, vc)
    print("view: crop elements bound (nvv4l2decoder + nvvidconv, all on the Jetson hardware)", flush=True)


def main():
    server = GstRtspServer.RTSPServer()
    server.set_service(PORT)
    factory = CameraFactory()
    factory.connect('media-configure', on_media_configure)
    server.get_mount_points().add_factory(MOUNT, factory)
    server.attach(None)
    if VIEW_API_PORT:
        threading.Thread(target=api_loop, daemon=True).start()
    print('RTSP ready: rtsp://<host>:%s%s' % (PORT, MOUNT), flush=True)
    GLib.MainLoop().run()


if __name__ == '__main__':
    main()
