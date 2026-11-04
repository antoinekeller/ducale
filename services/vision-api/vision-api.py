#!/usr/bin/env python3
"""Vision API: "zoom on <something>" by combining the VLM and the video zoom API.

  POST /zoom_on  {"target": "the shoes"}            find it, then zoom the video on it
  POST /find     {"target": "the shoes"}            find it, do not move the view
  GET  /health                                      VLM socket + video API status
  GET  /last                                        result of the last request

/zoom_on options (all optional except target):
  padding   1.6        window = box * padding (>=1). Bigger = more context around it
  duration  2.0        zoom animation seconds (0..30)
  pick      "largest"  "largest" | "first" | "all" (box enclosing all) | <index>
  refine    true       second pass, see below

How /zoom_on works
  1. GET video-api /snapshot            full-field-of-view frame (1280x720)
  2. VLM detect_image(frame, target)    boxes, normalised 0..1
  3. box -> source pixels -> (cx, cy, zoom) and POST video-api /view
  Refine (default on): after step 2 the video already starts flying to a wide
  window around the box (a slow move that outlasts the refine, so the final
  target flows on from it without stopping), while a second snapshot of exactly that window (cut from
  the 4K source, so it has far more detail on the object than the downscaled full
  frame) is sent to the VLM. The tight box from that pass sets the final view.
  If the second pass finds nothing the first box is used.

Runs with the VLM's python (it has msgpack); everything else is the stdlib.
Coordinates everywhere in responses are SOURCE pixels (3840x2160) like the video API.

Env: VISION_PORT=8090  VIDEO_API=http://127.0.0.1:8080  VLM_SOCKET=/tmp/vlm.sock
"""
import ipaddress
import json
import math
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("VISION_PORT", "8090"))
VIDEO_API = os.environ.get("VIDEO_API", "http://127.0.0.1:8080").rstrip("/")
VLM_SOCKET = os.environ.get("VLM_SOCKET", "/tmp/vlm.sock")
WORKDIR = "/tmp/vision-api"          # served by image-server on :8000 at /vision-api/
VLM_TIMEOUT = 90.0

SRC_W, SRC_H = 3840, 2160
ZOOM_MIN, ZOOM_MAX = 1.0, 6.0
REFINE_CONTEXT = 3.0                 # refine window = box * this (min), see zoom_on
REFINE_OVERHEAD = 0.3                # snapshot + I/O around the second VLM pass (s)
COARSE_MARGIN = 1.0                  # first move outlasts the refine by this (s)
ALLOWED_NETS = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.42.0.0/24", "192.168.55.0/24")]


class ApiError(Exception):
    def __init__(self, status, message, **extra):
        super().__init__(message)
        self.status, self.message, self.extra = status, message, extra


# ---------------------------------------------------------------------------
# Pure geometry (unit-tested in tests/test_vision_math.py)
# ---------------------------------------------------------------------------

def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def normalize_target(text):
    """'  The   Shoes ' -> 'shoes'. The VLM detects noun phrases, not articles."""
    t = re.sub(r"\s+", " ", str(text).strip().lower())
    t = re.sub(r"^(the|a|an|some)\s+", "", t)
    return t


def box_to_source(obj, rect):
    """Normalised box of an image that shows `rect` (left, top, w, h in source
    pixels) -> (x0, y0, x1, y1) in source pixels."""
    left, top, w, h = rect
    x0 = left + clamp(obj["x_min"], 0.0, 1.0) * w
    x1 = left + clamp(obj["x_max"], 0.0, 1.0) * w
    y0 = top + clamp(obj["y_min"], 0.0, 1.0) * h
    y1 = top + clamp(obj["y_max"], 0.0, 1.0) * h
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def enclosing(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def pick_box(boxes, pick):
    """boxes: non-empty list of source-pixel boxes."""
    if pick == "largest":
        return max(boxes, key=area)
    if pick == "first":
        return boxes[0]
    if pick == "all":
        return enclosing(boxes)
    if isinstance(pick, int) and not isinstance(pick, bool):
        if not 0 <= pick < len(boxes):
            raise ApiError(400, f"pick index {pick} out of range (found {len(boxes)})")
        return boxes[pick]
    raise ApiError(400, "pick must be 'largest', 'first', 'all' or an index")


def view_for_box(box, padding):
    """(cx, cy, zoom): centre on the box and fit it, with `padding` margin, in the
    16:9 window. Zoom is limited to the video API's range."""
    bw, bh = max(box[2] - box[0], 1.0), max(box[3] - box[1], 1.0)
    zoom = min(SRC_W / (bw * padding), SRC_H / (bh * padding))
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0,
            clamp(zoom, ZOOM_MIN, ZOOM_MAX))


def coarse_move_duration(pass1_timings, duration):
    """Duration of the first (fly-towards) move: longer than the second VLM pass,
    estimated from the first one's measured encode + detect time."""
    expected_refine = (pass1_timings.get("encode", 2.0)
                       + pass1_timings.get("detect", 1.0) + REFINE_OVERHEAD)
    return round(max(duration, expected_refine + COARSE_MARGIN), 2)


def refine_choice(first, boxes, pick):
    """Pick, among the second-pass boxes, the one that is the first-pass object.
    Returns None if none of them overlaps it."""
    near = [b for b in boxes if intersection(b, first) > 0]
    if not near:
        return None
    if pick == "all":
        return enclosing(near)
    return max(near, key=lambda b: iou(b, first))


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def video_snapshot(cx, cy, zoom):
    """-> (jpeg bytes, rect) from the video service."""
    url = f"{VIDEO_API}/snapshot?cx={cx:.1f}&cy={cy:.1f}&zoom={zoom:.4f}"
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            rect = tuple(int(v) for v in r.headers["X-Rect"].split(","))
            return r.read(), rect
    except urllib.error.HTTPError as e:
        raise ApiError(502, f"video snapshot failed: HTTP {e.code} {e.read()[:200]!r}")
    except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
        raise ApiError(502, f"video API unreachable: {e}")


def video_set_view(cx, cy, zoom, duration):
    body = json.dumps({"cx": round(cx, 1), "cy": round(cy, 1),
                       "zoom": round(zoom, 4), "duration": duration}).encode()
    req = urllib.request.Request(f"{VIDEO_API}/view", data=body, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ApiError(502, f"video /view failed: HTTP {e.code} {e.read()[:200]!r}")
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ApiError(502, f"video API unreachable: {e}")


def vlm_request(request):
    import msgpack                      # only in the VLM virtualenv
    if not os.path.exists(VLM_SOCKET):
        raise ApiError(503, "VLM not ready (still loading or not running)")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(VLM_TIMEOUT)
    try:
        s.connect(VLM_SOCKET)
        s.sendall(msgpack.packb(request))
        unpacker = msgpack.Unpacker(raw=False)
        while True:
            chunk = s.recv(65536)
            if not chunk:
                raise ApiError(502, "VLM closed the connection")
            unpacker.feed(chunk)
            for obj in unpacker:
                return obj
    except ApiError:
        raise
    except (OSError, socket.timeout) as e:
        raise ApiError(503, f"VLM error: {e}")
    finally:
        s.close()


def vlm_detect(path, target, out):
    res = vlm_request({"cmd": "detect_image", "path": path, "question": target,
                       "out": out})
    if not isinstance(res, dict):
        raise ApiError(502, f"unexpected VLM reply: {res!r}"[:300])
    if "error" in res:
        raise ApiError(502, f"VLM: {res['error']}")
    return res


def detect_region(name, target, cx, cy, zoom):
    """Snapshot of (cx, cy, zoom) -> VLM -> boxes in source pixels."""
    jpeg, rect = video_snapshot(cx, cy, zoom)
    path = f"{WORKDIR}/{name}.jpg"
    with open(path, "wb") as f:
        f.write(jpeg)
    res = vlm_detect(path, target, f"{WORKDIR}/{name}_detect.png")
    boxes = [box_to_source(o, rect) for o in res["objects"]]
    return boxes, rect, res.get("timings", {})


def box_json(b):
    return {"x0": round(b[0]), "y0": round(b[1]), "x1": round(b[2]), "y1": round(b[3])}


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------

_busy = threading.Lock()        # one VLM job at a time (the GPU/RAM is tight)
_last = {}


def parse_common(body):
    if not isinstance(body, dict):
        raise ApiError(400, "body must be a JSON object")
    target = body.get("target")
    if not isinstance(target, str) or not normalize_target(target):
        raise ApiError(400, "'target' (text) is required")
    target = normalize_target(target)
    if len(target) > 100:
        raise ApiError(400, "'target' too long (max 100 characters)")
    return target


def number(body, key, default, lo, hi):
    v = body.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ApiError(400, f"'{key}' must be a number")
    if not lo <= v <= hi:
        raise ApiError(400, f"'{key}' must be within {lo}..{hi}")
    return float(v)


def op_find(body):
    target = parse_common(body)
    region = body.get("region") or {}
    cx = number(region, "cx", SRC_W / 2.0, 0, SRC_W)
    cy = number(region, "cy", SRC_H / 2.0, 0, SRC_H)
    zoom = number(region, "zoom", 1.0, ZOOM_MIN, ZOOM_MAX)
    t0 = time.time()
    boxes, rect, vt = detect_region("find", target, cx, cy, zoom)
    return {"target": target, "found": len(boxes),
            "boxes": [box_json(b) for b in boxes],
            "region": dict(zip(("left", "top", "width", "height"), rect)),
            "timings_s": {**vt, "total": round(time.time() - t0, 2)},
            "overlay": "/vision-api/find_detect.png"}


def op_zoom_on(body):
    target = parse_common(body)
    padding = number(body, "padding", 1.6, 1.0, 10.0)
    duration = number(body, "duration", 2.0, 0.0, 30.0)
    pick = body.get("pick", "largest")
    if not (pick in ("largest", "first", "all")
            or (isinstance(pick, int) and not isinstance(pick, bool) and pick >= 0)):
        raise ApiError(400, "pick must be 'largest', 'first', 'all' or an index >= 0")
    refine = body.get("refine", True)
    if not isinstance(refine, bool):
        raise ApiError(400, "'refine' must be true or false")
    t0 = time.time()
    timings = {}

    # 1. whole field of view
    boxes, rect, vt = detect_region("full", target, SRC_W / 2.0, SRC_H / 2.0, 1.0)
    timings["pass1"] = vt
    result = {"target": target, "found": len(boxes),
              "boxes": [box_json(b) for b in boxes],
              "overlays": {"full": "/vision-api/full_detect.png"}}
    if not boxes:
        result.update(error=f"no '{target}' found", moved=False,
                      timings_s={"total": round(time.time() - t0, 2), **timings})
        raise ApiError(404, result["error"], result=result)

    chosen = pick_box(boxes, pick)
    result["chosen"] = box_json(chosen)
    final = view_for_box(chosen, padding)
    result["refine"] = {"enabled": refine, "status": "skipped"}

    # 2. refine: fly to a wide window around the box while re-detecting in it
    if refine:
        ccx, ccy, cz = view_for_box(chosen, max(padding * 1.8, REFINE_CONTEXT))
        # The second pass takes about as long as the first. Make this move last
        # longer than that, so it is still in motion when the final target
        # arrives and the video flows on (the video API keeps the current
        # velocity when it is retargeted) instead of stopping and restarting.
        coarse_duration = 0.0 if duration == 0 else coarse_move_duration(vt, duration)
        video_set_view(ccx, ccy, cz, coarse_duration)
        boxes2, rect2, vt2 = detect_region("refine", target, ccx, ccy, cz)
        timings["pass2"] = vt2
        result["overlays"]["refine"] = "/vision-api/refine_detect.png"
        better = refine_choice(chosen, boxes2, pick) if boxes2 else None
        if better is not None:
            final = view_for_box(better, padding)
            result["refine"].update(status="refined", box=box_json(better),
                                    region=dict(zip(("left", "top", "width", "height"), rect2)))
        else:
            result["refine"].update(
                status="no_detection" if not boxes2 else "no_overlap",
                note="kept the first-pass box")

    # 3. final view
    state = video_set_view(*final, duration)
    result.update(moved=True, view={"cx": round(final[0], 1), "cy": round(final[1], 1),
                                    "zoom": round(final[2], 3)},
                  video=state.get("target"),
                  timings_s={"total": round(time.time() - t0, 2), **timings})
    return result


def health():
    out = {"vlm_socket": os.path.exists(VLM_SOCKET)}
    try:
        with urllib.request.urlopen(f"{VIDEO_API}/view", timeout=3) as r:
            out["video_api"] = r.status == 200
    except Exception as e:
        out["video_api"] = False
        out["video_error"] = str(e)
    out["ok"] = out["vlm_socket"] and out["video_api"]
    return out


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "vision-api/1"

    def log_message(self, fmt, *args):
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

    def _overlay_urls(self, result):
        host = (self.headers.get("Host") or "").split(":")[0]
        if not host:
            return
        def fix(v):
            return f"http://{host}:8000{v}" if isinstance(v, str) and v.startswith("/vision-api/") else v
        if isinstance(result.get("overlays"), dict):
            result["overlays"] = {k: fix(v) for k, v in result["overlays"].items()}
        if "overlay" in result:
            result["overlay"] = fix(result["overlay"])

    def do_GET(self):
        if not self._allowed():
            return self._send(403, {"error": "forbidden"})
        path = self.path.split("?")[0].rstrip("/")
        if path == "/health":
            return self._send(200, health())
        if path == "/last":
            return self._send(200, _last or {"note": "no request yet"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._allowed():
            return self._send(403, {"error": "forbidden"})
        path = self.path.split("?")[0].rstrip("/")
        op = {"/zoom_on": op_zoom_on, "/find": op_find}.get(path)
        if op is None:
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 8192:
                raise ApiError(400, "body too large")
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._send(400, {"error": "invalid JSON"})
        if not _busy.acquire(blocking=False):
            return self._send(429, {"error": "busy: another request is running"})
        try:
            result = op(body)
            status = 200
        except ApiError as e:
            status = e.status
            result = e.extra.get("result", {"error": e.message})
            result.setdefault("error", e.message)
        except Exception as e:                      # never kill the server
            status, result = 500, {"error": f"{type(e).__name__}: {e}"}
        finally:
            _busy.release()
        self._overlay_urls(result)
        _last.clear()
        _last.update({"request": path, "body": body, "status": status,
                      "result": result, "at": time.strftime("%H:%M:%S")})
        print(f"{path} {body.get('target')!r} -> {status} "
              f"{result.get('timings_s', {}).get('total', '')}s", flush=True)
        self._send(status, result)


def main():
    os.makedirs(WORKDIR, exist_ok=True)
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    print(f"vision API on :{PORT} (video {VIDEO_API}, vlm {VLM_SOCKET})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
