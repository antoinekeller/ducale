#!/usr/bin/env python3
"""RTSP server for the drone camera.

Serves rtsp://<jetson>:8554/video to any client on the hotspot -- no
hardcoded ground-station IP. Each client gets its own unicast RTP flow,
so 802.11 link-layer retries apply (unlike UDP broadcast, which is
unacknowledged on WiFi and would shred a 10 Mbit/s stream).

Pipeline notes (measured on this board, Orin Nano / L4T R36.4.4):
  - MJPEG decode is on the Jetson's JPEG engine: nvv4l2decoder mjpeg=1 (2026-12-09: 52-83 fps on 4K files, ~8 ms CPU a frame).
    Before that jpegdec was used: software, single-threaded, 4K decode capped around 23 fps and ~40 ms of CPU a frame;
    nvjpegdec is broken here (<2.5 fps) and avdec_mjpeg is slower.
  - No NVENC on Orin Nano, so x264enc speed-preset must stay 'ultrafast';
    veryfast drops to 18 fps, faster to 13.
  - bitrate 10000 costs ~0.6 fps vs 4000 and is the main quality win.
  - shared=True   -> one camera pipeline serves all clients.
  - suspend_mode=NONE -> pipeline keeps running when clients disconnect,
    so /tmp/latest.jpg keeps updating with nobody watching.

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
                 {"view_x": 900, "view_y": 200, "zoom": 5}
                      pixel of the CURRENT 1280x720 image to centre on
                 optional "duration": seconds (0 = instant, default 2)
    POST /view/reset                                  back to centre, x1
    POST /zoom_on, /find, /vlm/query|detect|points|encode, GET /vlm/health|last|overlay/..
                 forwarded to the vision service (127.0.0.1:8090, services/vision-api),
                 so everything is reachable on this one port. 502 if it is down.
    GET  /snapshot?cx=&cy=&zoom=     JPEG (1280x720) cut from the live 4K frame,
                 independent of the current view. Default = the whole field of
                 view. Headers X-Rect "left,top,width,height" (source pixels) and
                 X-Source give the exact region. Used by the vision API.

Virtual gimbal (RC wheel)
  An RC channel (default 11 = the Zorro's S1 wheel) adds a vertical pitch
  offset on top of the API position: wheel centred = no offset, full travel
  = +-720 source pixels. With the default view this reproduces the previous
  behaviour exactly. RC_CHANNELS comes from mavlink-router; nothing is ever
  sent to the FC: this is a passive reader.

Env overrides:
  GIMBAL=0              disable the RC wheel
  GIMBAL_CHANNEL=11     RC channel to follow
  GIMBAL_MAVLINK=...    default tcp:127.0.0.1:5760
  GIMBAL_RC_MIN/MAX     RC endpoints (default 1000/2000)
  GIMBAL_INVERT=1       flip wheel direction
  GIMBAL_ALPHA=0.25     smoothing (lower = smoother/laggier)
  GIMBAL_DEADBAND=4     ignore sub-N-pixel wheel moves
  VIEW_API_PORT=8080    HTTP API port (0 = disable)
  VIEW_DURATION=2.0     default transition time in seconds
  VIEW_SCALER=sw|nv     crop/scale engine (or put it in /home/nano/video-scaler.conf)
  VIEW_ZOOM_MAX=6       maximum zoom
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

# VIEW_SCALER=nv: crop+scale on the Jetson VIC hardware via nvvidconv.
# The output caps are fixed, so changing the crop every frame never forces a
# renegotiation and costs almost no CPU. VIEW_SCALER=sw: videocrop+videoscale
# (CPU, default; the crop size changing renegotiates caps and drops to ~14 fps while a
# zoom is animating).
SCALER_FILE = "/home/nano/video-scaler.conf"      # contains "sw" or "nv"
SCALER = os.environ.get("VIEW_SCALER", "sw")
try:
    with open(SCALER_FILE) as _f:
        SCALER = _f.read().strip() or SCALER
except OSError:
    pass
if SCALER == "nv" and Gst.ElementFactory.find("nvvidconv") is None:
    SCALER = "sw"

# A queue right after the decoder puts decode (single-threaded, ~43 ms per 4K
# frame) and crop/scale/convert/encode in separate streaming threads. Without
# it everything shares one thread and any extra work in the crop stage delays
# decoding the next frame. Buffer limits are by count only (a 4K I420 frame is
# 12 MB, above the queue's default byte limit).
DECODE_QUEUE = '! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 '

def build_pipeline(scaler):
    """The GStreamer launch string for a crop engine ("sw": videocrop + videoscale, "nv": nvvidconv).

    The camera's 4K MJPEG is decoded on the Jetson's JPEG engine (nvv4l2decoder mjpeg=1), not by jpegdec on one CPU core: measured on 2026-12-09 on
    4K JPEG files, 52-83 fps and 6-9 ms of CPU a frame against 22-26 fps and 36-45 ms, and 18-25 ms against 51 ms a frame for the whole pipeline
    (docs/backlog.md). The decoded frames stay in NVMM (GPU-side) memory: with the "nv" crop engine nvvidconv reads them there and writes the 1280x720
    I420 frame; with "sw" and for the snapshot branch one nvvidconv copy to system memory comes first."""
    to_sysmem = '! nvvidconv ! video/x-raw,format=I420 '          # NVMM -> system memory (VIC copy), for the software elements
    if scaler == "nv":
        # nvvidconv crop properties are absolute coordinates (left/top/right/bottom).
        crop_stage = (
            '! nvvidconv name=vcrop interpolation-method=2 '
            'left=1280 right=2560 top=720 bottom=1440 '
            '! video/x-raw,format=I420,width=1280,height=720 ')
    else:
        crop_stage = (
            to_sysmem +
            '! videocrop name=vcrop left=1280 right=1280 top=720 bottom=720 '
            '! videoscale n-threads=4 method=1 '
            '! video/x-raw,width=1280,height=720 ')
    return (
        'v4l2src device=/dev/video0 '
        '! image/jpeg,width=3840,height=2160,framerate=20/1 '
        # num-extra-surfaces: the tee's queues hold up to 3 decoded frames, the decoder must not starve
        '! jpegparse ! nvv4l2decoder mjpeg=1 num-extra-surfaces=4 '
        '! tee name=raw '
        'raw. ' + DECODE_QUEUE + crop_stage +
        '! videoconvert '
        '! tee name=t '
        't. ! queue max-size-buffers=4 leaky=downstream '
        '   ! video/x-raw,format=I420 '
        '   ! x264enc tune=zerolatency bitrate=10000 speed-preset=ultrafast '
        '     threads=4 sliced-threads=false key-int-max=20 '
        '   ! h264parse ! rtph264pay name=pay0 pt=96 config-interval=-1 '
        't. ! queue max-size-buffers=2 leaky=downstream '
        '   ! videorate ! video/x-raw,framerate=1/1 '
        '   ! videoconvert ! jpegenc quality=95 '
        '   ! multifilesink location=/tmp/latest.jpg next-file=0 max-files=1 '
        # On-demand snapshot branch. The valve is closed (frames dropped right
        # away) until /snapshot opens it for one frame. It sits AFTER the queue so
        # the queue's thread runs valve/crop/scale/encode strictly one frame at a
        # time; the crop is only ever changed from that thread (snap_probe).
        # The copy to system memory sits after the valve too: it is paid only for that one frame.
        'raw. ! queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream '
        '   ! valve name=snapvalve drop=true '
        '   ' + to_sysmem +
        '   ! videocrop name=snapcrop '
        '   ! videoscale n-threads=4 method=1 '
        '   ! video/x-raw,width=1280,height=720 '
        '   ! videoconvert ! jpegenc quality=92 '
        '   ! appsink name=snapsink drop=true max-buffers=1 sync=false async=false'
    )


PIPELINE = build_pipeline(SCALER)
print(f"video: nvv4l2decoder (hardware MJPEG), scaler={SCALER}", flush=True)

# ---------------------------------------------------------------------------
# View model: (cx, cy, zoom) with animated transitions.
# ---------------------------------------------------------------------------

VIEW_API_PORT = int(os.environ.get("VIEW_API_PORT", "8080"))
DEFAULT_DURATION = float(os.environ.get("VIEW_DURATION", "2.0"))
ZOOM_MIN = 1.0
ZOOM_MAX = float(os.environ.get("VIEW_ZOOM_MAX", "6"))
DEFAULT_VIEW = (SRC_W / 2.0, SRC_H / 2.0, 1.0)    # centre, the whole sensor (x3 is the native 1:1 crop)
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

# RC wheel pitch offset in source pixels (+ = window lower in the frame).
_wheel_offset = 0.0
# Rectangle actually produced by the render loop: (left, top, w, h)
_current_rect = None
_applied_rect = None
_rect_lock = threading.Lock()

_applied_rect = None


def compute_rect(cx, cy, zoom, offset_y):
    """Return (left, top, w, h): an even-sized 16:9 window inside the frame."""
    w = _clamp(_even(SRC_W / zoom), 2, SRC_W)
    h = _clamp(_even(w * OUT_H / OUT_W), 2, SRC_H)
    left = _clamp(_even(cx - w / 2.0), 0, SRC_W - w)
    top = _clamp(_even(cy + offset_y - h / 2.0), 0, SRC_H - h)
    return left, top, w, h


def _apply_rect(vc, rect):
    """Push a rect to the crop element. Called from the streaming thread right
    before the frame is processed, so no intermediate state is ever seen."""
    global _applied_rect
    left, top, w, h = rect
    if SCALER == "nv":                       # absolute coordinates
        vc.set_property("left", left)
        vc.set_property("right", left + w)
        vc.set_property("top", top)
        vc.set_property("bottom", top + h)
    else:                                    # margins
        vc.set_property("left", left)
        vc.set_property("right", SRC_W - w - left)
        vc.set_property("top", top)
        vc.set_property("bottom", SRC_H - h - top)
    _applied_rect = rect


def crop_probe(pad, info, vc):
    """Runs on the streaming thread right before each frame reaches videocrop:
    advance the animation by this frame's timestamp and set the crop for it."""
    global _current_rect
    try:
        pts = info.get_buffer().pts
        t = pts / 1e9 if pts != Gst.CLOCK_TIME_NONE else time.monotonic()
        cx, cy, zoom = VIEW.at(t)
        rect = compute_rect(cx, cy, zoom, _wheel_offset)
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
        crop.set_property("left", left)
        crop.set_property("right", SRC_W - w - left)
        crop.set_property("top", top)
        crop.set_property("bottom", SRC_H - h - top)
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
    left, top, w, h = compute_rect(cx, cy, zoom, 0.0)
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
# HTTP API
# ---------------------------------------------------------------------------

VISION_UPSTREAM = os.environ.get("VISION_UPSTREAM", "http://127.0.0.1:8090").rstrip("/")
PROXY_TIMEOUT = 120.0                 # a VLM job can take a while


def _is_proxied(path):
    """Paths served by the vision service, forwarded as they are."""
    p = path.split("?")[0].rstrip("/")
    return p in ("/zoom_on", "/find") or p == "/vlm" or p.startswith("/vlm/")


ALLOWED_NETS = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.42.0.0/24", "192.168.55.0/24")]


def _state_json():
    cx, cy, zoom = VIEW.current()
    tx, ty, tz = VIEW.target_view()
    with _rect_lock:
        rect = _current_rect or compute_rect(cx, cy, zoom, _wheel_offset)
    left, top, w, h = rect
    return {
        "cx": round(cx, 1), "cy": round(cy, 1), "zoom": round(zoom, 3),
        "target": {"cx": round(tx, 1), "cy": round(ty, 1), "zoom": round(tz, 3)},
        "transition_remaining_s": round(VIEW.remaining(), 2),
        "rect": {"left": left, "top": top, "width": w, "height": h},
        "wheel_offset_px": round(_wheel_offset, 1),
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
    known = {"cx", "cy", "zoom", "view_x", "view_y", "duration"}
    extra = set(body) - known
    if extra:
        raise ValueError(f"unknown field(s): {', '.join(sorted(extra))}")
    tx, ty, tz = VIEW.target_view()
    cx, cy, zoom = _num(body, "cx"), _num(body, "cy"), _num(body, "zoom")
    vx, vy = _num(body, "view_x"), _num(body, "view_y")
    dur = _num(body, "duration")
    if (vx is None) != (vy is None):
        raise ValueError("view_x and view_y must be given together")
    if vx is not None:
        if cx is not None or cy is not None:
            raise ValueError("use either cx/cy or view_x/view_y, not both")
        if not (0 <= vx <= OUT_W and 0 <= vy <= OUT_H):
            raise ValueError(f"view_x/view_y must be within 0..{OUT_W} x 0..{OUT_H}")
        with _rect_lock:
            rect = _current_rect
        if rect is None:
            raise ValueError("view not ready yet")
        left, top, w, h = rect
        cx = left + vx * w / OUT_W
        # the wheel offset is added on top of cy when rendering
        cy = top + vy * h / OUT_H - _wheel_offset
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
            elif path == "/view/reset":
                body = self._body()
                dur = _num(body, "duration") if isinstance(body, dict) else None
                VIEW.set_target(*DEFAULT_VIEW,
                                DEFAULT_DURATION if dur is None else dur)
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


# ---------------------------------------------------------------------------
# Virtual gimbal (RC wheel -> vertical offset)
# ---------------------------------------------------------------------------

GIMBAL_ENABLED = os.environ.get("GIMBAL", "1") != "0"
GIMBAL_CHANNEL = int(os.environ.get("GIMBAL_CHANNEL", "11"))
GIMBAL_MAVLINK = os.environ.get("GIMBAL_MAVLINK", "tcp:127.0.0.1:5760")
GIMBAL_RC_MIN = int(os.environ.get("GIMBAL_RC_MIN", "1000"))
GIMBAL_RC_MAX = int(os.environ.get("GIMBAL_RC_MAX", "2000"))
GIMBAL_INVERT = os.environ.get("GIMBAL_INVERT", "0") != "0"
GIMBAL_ALPHA = float(os.environ.get("GIMBAL_ALPHA", "0.25"))
GIMBAL_DEADBAND = int(os.environ.get("GIMBAL_DEADBAND", "4"))

Y_TRAVEL = SRC_H - OUT_H          # 1440 px, the wheel's full range


def gimbal_loop():
    global _wheel_offset
    from pymavlink import mavutil
    span = float(max(1, GIMBAL_RC_MAX - GIMBAL_RC_MIN))
    cur = None
    while True:
        try:
            print(f"gimbal: connecting to {GIMBAL_MAVLINK} (ch{GIMBAL_CHANNEL})",
                  flush=True)
            m = mavutil.mavlink_connection(GIMBAL_MAVLINK, source_system=251,
                                           source_component=191)
            print("gimbal: connected", flush=True)
            while True:
                msg = m.recv_match(type='RC_CHANNELS', blocking=True, timeout=10)
                if msg is None:
                    raise IOError("no RC_CHANNELS for 10s")
                raw = getattr(msg, f"chan{GIMBAL_CHANNEL}_raw", 0)
                if raw in (0, 65535):
                    continue
                n = (raw - GIMBAL_RC_MIN) / span
                n = min(1.0, max(0.0, n))
                if GIMBAL_INVERT:
                    n = 1.0 - n
                # n=1 (wheel max) -> window at top of frame -> looking up
                target = (1.0 - n) * Y_TRAVEL
                cur = target if cur is None else cur + GIMBAL_ALPHA * (target - cur)
                offset = cur - Y_TRAVEL / 2.0       # wheel centred -> 0
                if abs(offset - _wheel_offset) >= GIMBAL_DEADBAND:
                    _wheel_offset = offset
        except Exception as e:
            print(f"gimbal: {e}; reconnecting in 3s", flush=True)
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
    vc.get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER, crop_probe, vc)
    print(f"view: crop element bound (scaler={SCALER})", flush=True)


def main():
    server = GstRtspServer.RTSPServer()
    server.set_service(PORT)
    factory = CameraFactory()
    factory.connect('media-configure', on_media_configure)
    server.get_mount_points().add_factory(MOUNT, factory)
    server.attach(None)
    if VIEW_API_PORT:
        threading.Thread(target=api_loop, daemon=True).start()
    if GIMBAL_ENABLED:
        threading.Thread(target=gimbal_loop, daemon=True).start()
    else:
        print('gimbal disabled (GIMBAL=0)', flush=True)
    print('RTSP ready: rtsp://<host>:%s%s' % (PORT, MOUNT), flush=True)
    GLib.MainLoop().run()


if __name__ == '__main__':
    main()
