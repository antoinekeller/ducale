#!/usr/bin/env python3
"""Vision API: the VLM (Moondream2) and "zoom on <something>", over HTTP/JSON.

Listens on 127.0.0.1 only. The outside world reaches it through the video service's
port (8080), which forwards /zoom_on, /find and /vlm/* here (see video-rtsp.py).

  POST /zoom_on        {"target": "the shoes"}   find it, then zoom the video on it
  POST /vlm/query      {"question": "..."}       short answer about the image
  POST /vlm/detect     {"target": "shoes"}       boxes (source pixels) + overlay image
  POST /vlm/points     {"target": "shoes"}       points (source pixels) + overlay image
  POST /vlm/encode     {}                        keep an image encoded, returns image_id
  GET  /vlm/health  /vlm/last  /vlm/overlay/<file>
  GET  /vlm/progress[?after=N]   what the running job is doing, step by step (events with a growing `seq`)
  (/find is an alias of /vlm/detect)

Image source for query/detect/points/encode (default "full"):
  "source": "full"                   the whole field of view (cut from the live 4K frame)
  "source": "view"                   what the video stream shows right now
  "source": {"cx":..,"cy":..,"zoom":..}   any window of the frame (source pixels)
  "image_id": N                      reuse an image kept by /vlm/encode: no snapshot, no
                                     ~1.8 s encode. There is ONE cached image; encoding
                                     another (here or in the `vlm` console) expires the
                                     old id -> HTTP 410.

/zoom_on options: padding 1.6, duration 2.0, pick "largest"|"first"|"all"|<index>,
refine true. How it works: full-FOV snapshot -> VLM detect -> box -> (cx, cy, zoom)
-> POST /view. With refine, the video flies towards a wide window around the box (a
slow move that outlasts the refine, so the final target flows on from it) while a second
snapshot of exactly that window, cut from the 4K source and so far more detailed, is
detected again; its tighter box sets the final view.

While the VLM loads (~70 s) and warms up (~20 s) after a restart, VLM calls fail fast with
503 and {"code": "vlm_loading", "retry_after_s": N} plus a Retry-After header, before any
snapshot is taken. Other VLM failures: "vlm_not_running", "vlm_failed", "vlm_restarted"
(it went away during the request), "vlm_timeout" (504). The zoom API is unaffected.

Coordinates in every response are SOURCE pixels (3840x2160) like the video API.
Runs with the VLM's python (it has msgpack); everything else is the stdlib.

Env: VISION_PORT=8090  VISION_BIND=127.0.0.1  VIDEO_API=http://127.0.0.1:8080
     VLM_SOCKET=/tmp/vlm.sock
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
BIND = os.environ.get("VISION_BIND", "127.0.0.1")
VIDEO_API = os.environ.get("VIDEO_API", "http://127.0.0.1:8080").rstrip("/")
VLM_SOCKET = os.environ.get("VLM_SOCKET", "/tmp/vlm.sock")
WORKDIR = "/tmp/vision-api"
VLM_TIMEOUT = 90.0
VLM_STATUS_PATH = "/tmp/vlm-status.json"   # written by vlm-server.py
VLM_EXPECTED_LOAD_S = 100                  # measured: ~72 s model load + ~18 s warm-up

SRC_W, SRC_H = 3840, 2160
ZOOM_MIN, ZOOM_MAX = 1.0, 6.0
REFINE_CONTEXT = 3.0                 # refine window = box * this (min), see zoom_on
REFINE_OVERHEAD = 0.3                # snapshot + I/O around the second VLM pass (s)
COARSE_MARGIN = 1.0                  # first move outlasts the refine by this (s)
OVERLAY_PREFIX = "/vlm/overlay/"
ALLOWED_NETS = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.42.0.0/24", "192.168.55.0/24")]


class ApiError(Exception):
    def __init__(self, status, message, **extra):
        super().__init__(message)
        self.status, self.message, self.extra = status, message, extra


# ---------------------------------------------------------------------------
# Pure geometry (unit-tested in tests/test_vision_api.py)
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


def point_to_source(pt, rect):
    left, top, w, h = rect
    return (left + clamp(pt["x"], 0.0, 1.0) * w, top + clamp(pt["y"], 0.0, 1.0) * h)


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


def rect_json(rect):
    return dict(zip(("left", "top", "width", "height"), rect))


def box_json(b):
    return {"x0": round(b[0]), "y0": round(b[1]), "x1": round(b[2]), "y1": round(b[3])}


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def video_get_json(path):
    try:
        with urllib.request.urlopen(f"{VIDEO_API}{path}", timeout=5) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ApiError(502, f"video API unreachable: {e}")


def video_snapshot(cx, cy, zoom):
    """-> (jpeg bytes, rect) from the video service."""
    url = f"{VIDEO_API}/snapshot?cx={cx:.1f}&cy={cy:.1f}&zoom={zoom:.4f}"
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            rect = tuple(int(v) for v in r.headers["X-Rect"].split(","))
            return r.read(), rect
    except urllib.error.HTTPError as e:
        raise video_error("snapshot", e)
    except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
        raise ApiError(502, f"video API unreachable: {e}", code="video_unreachable",
                       retry_after_s=10)


def video_error(what, http_error):
    """An error answer from the video API -> an ApiError with its message and code."""
    try:
        info = json.loads(http_error.read())
        message = info.get("error") or f"HTTP {http_error.code}"
    except (ValueError, AttributeError):
        info, message = {}, f"HTTP {http_error.code}"
    extra = {"code": info.get("code") or "video_error"}
    if isinstance(info.get("retry_after_s"), (int, float)):
        extra["retry_after_s"] = info["retry_after_s"]
    return ApiError(503 if http_error.code in (503, 504) else 502,
                    f"video {what} failed: {message}", **extra)


def video_set_view(cx, cy, zoom, duration):
    body = json.dumps({"cx": round(cx, 1), "cy": round(cy, 1),
                       "zoom": round(zoom, 4), "duration": duration}).encode()
    req = urllib.request.Request(f"{VIDEO_API}/view", data=body, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise video_error("/view", e)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ApiError(502, f"video API unreachable: {e}")


def vlm_status():
    """What the VLM server says about itself (its status file, checked against the
    process that wrote it). -> {"state": ready|loading|warming_up|failed|not_running,
    "elapsed_s": seconds since that process started, "detail": ...}"""
    try:
        with open(VLM_STATUS_PATH) as f:
            st = json.load(f)
        pid = int(st["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return {"state": "not_running", "detail": "no status from the VLM server"}
    if not os.path.exists(f"/proc/{pid}"):
        return {"state": "not_running", "detail": "the VLM server process is gone"}
    state = st.get("state")
    if state not in ("ready", "loading", "warming_up", "failed"):
        state = "not_running"
    started = st.get("started")
    elapsed = round(time.time() - started) if isinstance(started, (int, float)) else None
    return {"state": state, "elapsed_s": elapsed, "detail": st.get("detail")}


def require_vlm():
    """Fail fast and clearly if the VLM cannot take requests (before any snapshot)."""
    st = vlm_status()
    state = st["state"]
    if state == "ready" and os.path.exists(VLM_SOCKET):
        return
    if state in ("loading", "warming_up"):
        elapsed = st.get("elapsed_s") or 0
        left = max(5, VLM_EXPECTED_LOAD_S - elapsed)
        what = "loading the model" if state == "loading" else "warming up"
        raise ApiError(503, f"VLM is {what} ({elapsed} s so far, usually ~{VLM_EXPECTED_LOAD_S} s "
                            f"in total): retry in about {left} s",
                       code="vlm_loading", retry_after_s=left, vlm_state=state)
    if state == "failed":
        raise ApiError(503, f"VLM failed to start: {st.get('detail')}", code="vlm_failed",
                       vlm_state=state)
    raise ApiError(503, "VLM is not running (restarting?): retry in about a minute",
                   code="vlm_not_running", retry_after_s=60, vlm_state="not_running")


def vlm_request(request):
    import msgpack                      # only in the VLM virtualenv
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(VLM_TIMEOUT)
    try:
        try:
            s.connect(VLM_SOCKET)
        except (FileNotFoundError, ConnectionRefusedError):
            require_vlm()                           # explains why, if it can
            raise ApiError(503, "VLM refused the connection: retry shortly",
                           code="vlm_unreachable", retry_after_s=10)
        s.sendall(msgpack.packb(request))
        unpacker = msgpack.Unpacker(raw=False)
        while True:
            chunk = s.recv(65536)
            if not chunk:
                raise ConnectionResetError
            unpacker.feed(chunk)
            for obj in unpacker:
                return obj
    except ApiError:
        raise
    except (ConnectionResetError, BrokenPipeError):
        raise ApiError(503, "the VLM server restarted or closed the connection during the "
                            "request: retry in about two minutes",
                       code="vlm_restarted", retry_after_s=VLM_EXPECTED_LOAD_S)
    except socket.timeout:
        raise ApiError(504, f"the VLM did not answer within {VLM_TIMEOUT:.0f} s",
                       code="vlm_timeout")
    except OSError as e:
        raise ApiError(503, f"VLM error: {e}", code="vlm_unreachable", retry_after_s=10)
    finally:
        s.close()


# The one image kept encoded in the VLM server, and the region of the frame it shows.
_cache = {"image_id": None, "rect": None}


def vlm_call(cmd, **fields):
    res = vlm_request({"cmd": cmd, **fields})
    if not isinstance(res, dict):
        raise ApiError(502, f"unexpected VLM reply: {res!r}"[:300])
    if "error" in res:
        if res.get("code") == "image_expired":
            _cache.update(image_id=None, rect=None)
            raise ApiError(410, res["error"], code="image_expired")
        raise ApiError(502, f"VLM: {res['error']}")
    return res


# ---------------------------------------------------------------------------
# Image sources
# ---------------------------------------------------------------------------

def number(body, key, default, lo, hi):
    v = body.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ApiError(400, f"'{key}' must be a number")
    if not lo <= v <= hi:
        raise ApiError(400, f"'{key}' must be within {lo}..{hi}")
    return float(v)


def current_view_window():
    """(cx, cy, zoom) of what the stream shows right now."""
    rect = video_get_json("/view")["rect"]
    return (rect["left"] + rect["width"] / 2.0, rect["top"] + rect["height"] / 2.0,
            clamp(SRC_W / rect["width"], ZOOM_MIN, ZOOM_MAX))


def parse_source(body):
    """'source' (or the older 'region') -> (cx, cy, zoom)."""
    src = body.get("source", body.get("region", "full"))
    if src is None or src == "full":
        return SRC_W / 2.0, SRC_H / 2.0, 1.0
    if src == "view":
        return current_view_window()
    if isinstance(src, dict):
        return (number(src, "cx", SRC_W / 2.0, 0, SRC_W),
                number(src, "cy", SRC_H / 2.0, 0, SRC_H),
                number(src, "zoom", 1.0, ZOOM_MIN, ZOOM_MAX))
    raise ApiError(400, "source must be 'full', 'view' or {cx, cy, zoom}")


def acquire(body, name):
    """The image an operation works on.
    -> (fields for the VLM request, rect shown by the image, snapshot jpeg path or None)"""
    image_id = body.get("image_id")
    if image_id is not None:
        if "source" in body or "region" in body:
            raise ApiError(400, "give either image_id or source, not both")
        if isinstance(image_id, bool) or not isinstance(image_id, int):
            raise ApiError(400, "'image_id' must be an integer")
        if _cache["image_id"] != image_id:
            raise ApiError(410, f"image_id {image_id} expired or unknown; POST /vlm/encode again",
                           code="image_expired")
        return {"image_id": image_id}, _cache["rect"], None
    cx, cy, zoom = parse_source(body)
    jpeg, rect = video_snapshot(cx, cy, zoom)
    path = f"{WORKDIR}/{name}.jpg"
    with open(path, "wb") as f:
        f.write(jpeg)
    return {"path": path}, rect, path


def text_field(body, key, max_len):
    v = body.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ApiError(400, f"'{key}' (text) is required")
    if len(v) > max_len:
        raise ApiError(400, f"'{key}' too long (max {max_len} characters)")
    return v.strip()


def object_body(body):
    if not isinstance(body, dict):
        raise ApiError(400, "body must be a JSON object")
    return body


def parse_common(body):
    target = normalize_target(text_field(object_body(body), "target", 100))
    if not target:
        raise ApiError(400, "'target' (text) is required")
    return target


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------

_busy = threading.Lock()        # one VLM job at a time (the GPU/RAM is tight)
_last = {}

# What the running job is doing, step by step, for GET /vlm/progress (the client polls it while a long POST is running; the
# video service's front door forwards whole answers, so a streamed reply would not get through).
_progress = {"seq": 0, "events": []}
_progress_lock = threading.Lock()


def note(step, text, state="running", seconds=None):
    """One progress event. A step is announced with state "running" and closed with state "done" (same step id)."""
    with _progress_lock:
        _progress["seq"] += 1
        event = {"seq": _progress["seq"], "step": step, "text": text, "state": state}
        if seconds is not None:
            event["seconds"] = round(seconds, 2)
        _progress["events"].append(event)
        del _progress["events"][:-200]


def progress_since(after):
    """GET /vlm/progress[?after=N]: the events newer than N, and the current position (without `after`: just the position)."""
    with _progress_lock:
        events = [] if after is None else [e for e in _progress["events"] if e["seq"] > after]
        return {"seq": _progress["seq"], "events": events}


def op_encode(body):
    object_body(body)
    if "image_id" in body:
        raise ApiError(400, "encode takes a source, not an image_id")
    require_vlm()
    t0 = time.time()
    fields, rect, _ = acquire(body, "encode")
    res = vlm_call("encode_image", path=fields["path"])
    _cache.update(image_id=res["image_id"], rect=rect)
    return {"image_id": res["image_id"], "region": rect_json(rect),
            "timings_s": {**res.get("timings", {}), "total": round(time.time() - t0, 2)},
            "note": "one cached image: encoding another one (here or in the vlm "
                    "console) expires this id"}


def op_query(body):
    question = text_field(object_body(body), "question", 300)
    brief = body.get("brief", True)
    if not isinstance(brief, bool):
        raise ApiError(400, "'brief' must be true or false")
    require_vlm()
    t0 = time.time()
    fields, rect, _ = acquire(body, "query")
    t_snapshot = round(time.time() - t0, 2)            # the frame grab from the video service (0 with an image_id)
    res = vlm_call("query_image", question=question, brief=brief, **fields)
    return {"question": question, "answer": res["answer"],
            "image_id": fields.get("image_id"), "region": rect_json(rect),
            "timings_s": {"snapshot": t_snapshot, **res.get("timings", {}), "total": round(time.time() - t0, 2)}}


def op_detect(body):
    target = parse_common(body)
    require_vlm()
    t0 = time.time()
    fields, rect, _ = acquire(body, "detect")
    res = vlm_call("detect_image", question=target, out=f"{WORKDIR}/detect.png", **fields)
    boxes = [box_to_source(o, rect) for o in res["objects"]]
    return {"target": target, "found": len(boxes), "boxes": [box_json(b) for b in boxes],
            "image_id": fields.get("image_id"), "region": rect_json(rect),
            "timings_s": {**res.get("timings", {}), "total": round(time.time() - t0, 2)},
            "overlay": OVERLAY_PREFIX + "detect.png"}


def op_points(body):
    target = parse_common(body)
    require_vlm()
    t0 = time.time()
    fields, rect, _ = acquire(body, "points")
    res = vlm_call("points_image", question=target, out=f"{WORKDIR}/points.png", **fields)
    pts = [point_to_source(p, rect) for p in res["points"]]
    return {"target": target, "found": len(pts),
            "points": [{"x": round(x), "y": round(y)} for x, y in pts],
            "image_id": fields.get("image_id"), "region": rect_json(rect),
            "timings_s": {**res.get("timings", {}), "total": round(time.time() - t0, 2)},
            "overlay": OVERLAY_PREFIX + "points.png"}


def detect_region(name, target, cx, cy, zoom, closer=False):
    """Snapshot of (cx, cy, zoom) -> VLM (encode, then detect on the encoded image) -> boxes in source pixels (for /zoom_on).
    Each stage is reported with note() as it starts and as it ends."""
    view = " in the closer view" if closer else ""
    t = time.time()
    note(f"{name}.snapshot", "Grabbing a closer frame" if closer else "Grabbing a frame")
    jpeg, rect = video_snapshot(cx, cy, zoom)
    path = f"{WORKDIR}/{name}.jpg"
    with open(path, "wb") as f:
        f.write(jpeg)
    note(f"{name}.snapshot", "Closer frame grabbed" if closer else "Frame grabbed", "done", time.time() - t)
    note(f"{name}.encode", "Encoding the closer view" if closer else "Encoding the image")
    enc = vlm_call("encode_image", path=path)
    note(f"{name}.encode", "Closer view encoded" if closer else "Image encoded", "done", enc.get("timings", {}).get("encode"))
    note(f"{name}.detect", f"Looking for '{target}'{view}")
    res = vlm_call("detect_image", image_id=enc["image_id"], question=target, out=f"{WORKDIR}/{name}_detect.png")
    boxes = [box_to_source(o, rect) for o in res["objects"]]
    note(f"{name}.detect", f"Found {len(boxes)} '{target}'{view}" if boxes else f"No '{target}' found{view}", "done",
         res.get("timings", {}).get("detect"))
    return boxes, rect, {**res.get("timings", {}), **enc.get("timings", {})}     # the encode time is the first call's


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
    require_vlm()
    t0 = time.time()
    timings = {}

    # 1. whole field of view
    boxes, rect, vt = detect_region("full", target, SRC_W / 2.0, SRC_H / 2.0, 1.0)
    timings["pass1"] = vt
    result = {"target": target, "found": len(boxes),
              "boxes": [box_json(b) for b in boxes],
              "overlays": {"full": OVERLAY_PREFIX + "full_detect.png"}}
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
        note("refine.move", "Moving the camera to a wider view")
        video_set_view(ccx, ccy, cz, coarse_duration)
        note("refine.move", "Camera moving to a wider view", "done")
        refine_error = None
        try:
            boxes2, rect2, vt2 = detect_region("refine", target, ccx, ccy, cz, closer=True)
        except ApiError as e:
            # The VLM went away (or failed) after the first pass. The video is already
            # on its way to the wide window: finish the zoom on the first-pass box
            # instead of failing and leaving the view half-way.
            boxes2, rect2, vt2, refine_error = [], None, {}, e
        timings["pass2"] = vt2
        result["overlays"]["refine"] = OVERLAY_PREFIX + "refine_detect.png"
        better = refine_choice(chosen, boxes2, pick) if boxes2 else None
        if refine_error is None:
            note("refine.result", "Position refined on the closer view" if better is not None
                 else "Kept the first position (the closer view did not improve it)", "done")
        if refine_error is not None:
            result["overlays"].pop("refine")
            result["refine"].update(status="failed", error=refine_error.message,
                                    code=refine_error.extra.get("code"),
                                    note="kept the first-pass box")
        elif better is not None:
            final = view_for_box(better, padding)
            result["refine"].update(status="refined", box=box_json(better),
                                    region=rect_json(rect2))
        else:
            result["refine"].update(
                status="no_detection" if not boxes2 else "no_overlap",
                note="kept the first-pass box")

    # 3. final view
    note("zoom", f"Zooming the camera to x{final[2]:.1f}")
    state = video_set_view(*final, duration)
    note("zoom", f"Zooming to x{final[2]:.1f}", "done")
    result.update(moved=True, view={"cx": round(final[0], 1), "cy": round(final[1], 1),
                                    "zoom": round(final[2], 3)},
                  video=state.get("target"),
                  timings_s={"total": round(time.time() - t0, 2), **timings})
    return result


def health():
    vlm = vlm_status()
    out = {"vlm": vlm, "vlm_socket": os.path.exists(VLM_SOCKET),
           "cached_image_id": _cache["image_id"]}
    try:
        with urllib.request.urlopen(f"{VIDEO_API}/view", timeout=3) as r:
            out["video_api"] = r.status == 200
    except Exception as e:
        out["video_api"] = False
        out["video_error"] = str(e)
    out["ok"] = vlm["state"] == "ready" and out["vlm_socket"] and out["video_api"]
    return out


ROUTES = {
    "/zoom_on": op_zoom_on,
    "/find": op_detect,                 # alias, the original name
    "/vlm/detect": op_detect,
    "/vlm/query": op_query,
    "/vlm/points": op_points,
    "/vlm/encode": op_encode,
}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "vision-api/2"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode() + b"\n"
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if isinstance(obj, dict) and isinstance(obj.get("retry_after_s"), (int, float)):
            self.send_header("Retry-After", str(int(obj["retry_after_s"])))
        self.end_headers()
        self.wfile.write(data)

    def _allowed(self):
        try:
            ip = ipaddress.ip_address(self.client_address[0])
        except ValueError:
            return False
        return any(ip in n for n in ALLOWED_NETS)

    def _absolute_urls(self, result):
        """Overlay paths -> full URLs on the host the client used (the video
        service forwards the Host header, so this is its public address:port)."""
        host = self.headers.get("Host") or ""
        if not host:
            return
        def fix(v):
            return f"http://{host}{v}" if isinstance(v, str) and v.startswith(OVERLAY_PREFIX) else v
        if isinstance(result.get("overlays"), dict):
            result["overlays"] = {k: fix(v) for k, v in result["overlays"].items()}
        if "overlay" in result:
            result["overlay"] = fix(result["overlay"])

    def _overlay(self, name):
        path = os.path.join(WORKDIR, name)
        if not re.fullmatch(r"[A-Za-z0-9_]+\.(png|jpg)", name) or not os.path.isfile(path):
            return self._send(404, {"error": "no such overlay"})
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "image/png" if name.endswith(".png") else "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._allowed():
            return self._send(403, {"error": "forbidden"})
        path, _, query = self.path.partition("?")
        if path.startswith(OVERLAY_PREFIX):
            return self._overlay(path[len(OVERLAY_PREFIX):])
        path = path.rstrip("/")
        if path == "/vlm/progress":
            after = None
            for part in query.split("&"):
                if part.startswith("after="):
                    try:
                        after = int(part[6:])
                    except ValueError:
                        return self._send(400, {"error": "'after' must be an integer"})
            return self._send(200, progress_since(after))
        if path in ("/vlm/health", "/health"):
            return self._send(200, health())
        if path in ("/vlm/last", "/last"):
            return self._send(200, _last or {"note": "no request yet"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._allowed():
            return self._send(403, {"error": "forbidden"})
        path = self.path.split("?")[0].rstrip("/")
        op = ROUTES.get(path)
        if op is None:
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 8192:
                raise ApiError(400, "body too large")
            body = json.loads(self.rfile.read(n) or b"{}")
        except ApiError as e:
            return self._send(e.status, {"error": e.message})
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
            for k, v in e.extra.items():
                if k != "result":
                    result.setdefault(k, v)
        except Exception as e:                      # never kill the server
            status, result = 500, {"error": f"{type(e).__name__}: {e}"}
        finally:
            _busy.release()
        self._absolute_urls(result)
        _last.clear()
        _last.update({"request": path, "body": body, "status": status,
                      "result": result, "at": time.strftime("%H:%M:%S")})
        label = (body.get("target") or body.get("question") or "") if isinstance(body, dict) else ""
        print(f"{path} {label!r} -> {status} "
              f"{result.get('timings_s', {}).get('total', '')}s", flush=True)
        self._send(status, result)


def main():
    os.makedirs(WORKDIR, exist_ok=True)
    srv = ThreadingHTTPServer((BIND, PORT), Handler)
    srv.daemon_threads = True
    print(f"vision API on {BIND}:{PORT} (video {VIDEO_API}, vlm {VLM_SOCKET})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
