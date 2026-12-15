"""Client for the drone camera's HTTP API (video-rtsp.py, port 8080 on the Jetson).

  POST /view     {"zoom": 2}                         virtual zoom, 1 = whole sensor
  POST /zoom_on  {"target": "the shoes", "pick": "all"}   VLM finds the target, then zooms on it
  GET  /view                                          current view, including transition_remaining_s

On the Jetson itself the URL is http://127.0.0.1:8080; from a laptop on the USB link it is
http://192.168.55.1:8080. zoom_on targets must be English (the vision model is English only).
"""
import json
import time
import urllib.error
import urllib.request

from .errors import CameraError


def _body(d):
    return json.dumps(d, separators=(",", ":"))


class Camera:
    def __init__(self, base_url="http://127.0.0.1:8080"):
        self.base = base_url.rstrip("/")
        self.last_curl = ""

    def curl(self, path, body):
        return f"curl -X POST {self.base}{path} -d '{_body(body)}'"

    def _request(self, path, body=None, timeout=10):
        data = None if body is None else _body(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read()).get("error", "")
            except Exception:
                detail = ""
            raise CameraError(f"HTTP {e.code} from {path}" + (f": {detail}" if detail else "")) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            hint = " - from a laptop use --camera http://192.168.55.1:8080 or set DRONE_CAMERA_URL" \
                if "127.0.0.1" in self.base or "localhost" in self.base else ""
            raise CameraError(f"camera API unreachable at {self.base} ({getattr(e, 'reason', e)}){hint}") from None

    @property
    def url(self):
        return self.base

    def reachable(self, timeout=1.0):
        """True if the camera API answers at all (an error reply still means it is there)."""
        try:
            self._request("/view", None, timeout)
            return True
        except CameraError as e:
            return not str(e).startswith("camera API unreachable")

    def view(self):
        return self._request("/view")

    def _settle(self, timeout=8.0):
        """Wait for the animated view change (2 s by default) to finish."""
        end = time.time() + timeout
        while time.time() < end:
            if self.view().get("transition_remaining_s", 0) <= 0.05:
                return
            time.sleep(0.2)

    def health(self):
        """The VLM/vision status ({"vlm": {"state": ...}, "ok": bool, ...}); the camera API answers it even when the model is down."""
        return self._request("/vlm/health")

    def set_zoom(self, level):
        body = {"zoom": int(level) if float(level).is_integer() else level}
        self.last_curl = self.curl("/view", body)
        self._request("/view", body)
        self._settle()
        return round(self.view().get("zoom", level), 2)

    def query(self, question, source="view"):
        """Ask the VLM (Moondream2) a question about the image: {"answer": "...", ...}. One short sentence. By default the picture is what the
        video stream shows right now (the crop that is streamed, cut from the 4K frame and scaled to 1280x720, so a zoomed view gives the VLM
        more detail); source="full" is the whole field of view."""
        body = {"question": question, "source": source}
        self.last_curl = self.curl("/vlm/query", body)
        return self._request("/vlm/query", body, timeout=90)         # encode the frame (~2 s) then answer

    is_dry_run = False

    def snapshot(self, cx=3840 / 2, cy=2160 / 2, zoom=1.0, timeout=5):
        """GET /snapshot: a JPEG (1280x720) cut from the live 4K frame; the default is the whole field of view (zoom 1), whatever the view
        the video is showing. Used to follow an object: the picture is the same wherever the camera crop is."""
        url = f"{self.base}/snapshot?cx={cx:.1f}&cy={cy:.1f}&zoom={zoom:.4f}"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise CameraError(f"HTTP {e.code} from /snapshot") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise CameraError(f"camera API unreachable at {self.base} ({getattr(e, 'reason', e)})") from None

    # The parts of zoom_on, one request each, so that the plan can show them as steps (ducale/zoom.py has the geometry).
    def encode(self, source="full"):
        """POST /vlm/encode: grab a frame ("full" or {cx, cy, zoom}) and encode it for the VLM -> {image_id, region, timings_s}."""
        body = {"source": source}
        self.last_curl = self.curl("/vlm/encode", body)
        return self._request("/vlm/encode", body, timeout=60)

    def detect(self, target, image_id):
        """POST /vlm/detect on an encoded image -> {found, boxes: [{x0, y0, x1, y1}] in source pixels, timings_s}."""
        body = {"target": target, "image_id": image_id}
        self.last_curl = self.curl("/vlm/detect", body)
        return self._request("/vlm/detect", body, timeout=60)

    def set_view(self, cx, cy, zoom, duration):
        """POST /view: fly the video to a window (an animation of `duration` seconds that goes on after this returns)."""
        body = {"cx": round(cx, 1), "cy": round(cy, 1), "zoom": round(zoom, 4), "duration": duration}
        self.last_curl = self.curl("/view", body)
        return self._request("/view", body)

    def settle(self):
        self._settle()

    # The tracker that runs inside the video service (ducale/tracking.py: OnboardTracker); a video service without it answers 404.
    def track_prepare(self):
        """POST /track/prepare: start collecting frames, before the VLM looks. Raises CameraError (404: the service has no /track)."""
        self.last_curl = self.curl("/track/prepare", {})
        return self._request("/track/prepare", {})

    def track_start(self, target, box, age_s, zoom, view, zoom_s=None):
        """POST /track/start: follow the box (x0, y0, x1, y1 source pixels) of the picture seen `age_s` seconds ago -> {tracker, caught_up}.
        `zoom_s`: the tracker also zooms on it (to `zoom`), over that many seconds."""
        body = {"target": target, "box": [round(v, 1) for v in box], "age_s": round(age_s, 3), "zoom": round(zoom, 4),
                "view": [round(v, 1) for v in view]}
        if zoom_s is not None:
            body["zoom_s"] = zoom_s
        self.last_curl = self.curl("/track/start", body)
        return self._request("/track/start", body, timeout=20)

    def track_stop(self, reason="stopped"):
        return self._request("/track/stop", {"reason": reason})

    def track_status(self, since=0):
        return self._request(f"/track?since={int(since)}")

    def zoom_on(self, target, pick="all"):
        body = {"target": target, "pick": pick}
        self.last_curl = self.curl("/zoom_on", body)
        res = self._request("/zoom_on", body, timeout=90)  # two VLM passes, several seconds
        self._settle()
        return res


class DryRunCamera(Camera):
    """Prints nothing itself; the executor shows last_curl. Pretends everything worked."""

    is_dry_run = True

    def __init__(self):
        super().__init__("http://127.0.0.1:8080")
        self.zoom = 1.0  # the video API's default view is x1
        self.cx, self.cy = 1920.0, 1080.0

    def view(self):
        return {"cx": self.cx, "cy": self.cy, "zoom": self.zoom}

    def health(self):
        return {"vlm": {"state": "dry-run"}, "ok": True}

    def set_zoom(self, level):
        self.last_curl = self.curl("/view", {"zoom": int(level) if float(level).is_integer() else level})
        self.zoom = float(level)
        return self.zoom

    def query(self, question, source="view"):
        self.last_curl = self.curl("/vlm/query", {"question": question, "source": source})
        return {"question": question, "answer": None, "dry_run": True}

    def encode(self, source="full"):
        self.last_curl = self.curl("/vlm/encode", {"source": source})
        return {"image_id": 1, "dry_run": True}

    def detect(self, target, image_id):
        self.last_curl = self.curl("/vlm/detect", {"target": target, "image_id": image_id})
        return {"target": target, "found": 1, "boxes": [{"x0": 1600, "y0": 900, "x1": 2240, "y1": 1260}], "dry_run": True}

    def set_view(self, cx, cy, zoom, duration):
        self.last_curl = self.curl("/view", {"cx": round(cx, 1), "cy": round(cy, 1), "zoom": round(zoom, 4), "duration": duration})
        self.zoom = float(zoom)
        half_w = 3840 / self.zoom / 2.0                  # the real video API clamps the centre to what is reachable at this zoom
        self.cx, self.cy = min(max(cx, half_w), 3840 - half_w), min(max(cy, half_w * 9 / 16), 2160 - half_w * 9 / 16)
        return {"dry_run": True}

    def settle(self):
        pass

    def zoom_on(self, target, pick="all"):
        self.last_curl = self.curl("/zoom_on", {"target": target, "pick": pick})
        return {"target": target, "found": 1, "moved": True, "dry_run": True}
