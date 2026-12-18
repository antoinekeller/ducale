"""Client for the drone camera's HTTP API (video-rtsp.py, port 8080 on the Jetson).

  POST /view     {"zoom": 2}                         virtual zoom, 1 = whole sensor
  POST /vlm/encode, /vlm/detect, /vlm/query   the VLM (zooming on an object is done by ducale: encode, detect, then /view)
  GET  /view                                          current view, including transition_remaining_s

On the Jetson itself the URL is http://127.0.0.1:8080; from a laptop on the USB link it is
http://192.168.55.1:8080. The targets of zoom_on, track, ... must be English (the vision model is English only).
"""
import json
import threading
import time
import urllib.error
import urllib.request

from ..errors import CameraError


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

    # The parts of zoom_on, one request each, so that the plan can show them as steps (ducale/geo/zoom.py has the geometry).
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

    # The tracker that runs inside the video service (ducale/onboard/tracker.py: OnboardTracker); a video service without it answers 404.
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


# ---------------------------------------------------------------------------------------------------------------------------------
# ducale's handles on the tracker that runs inside the video service (ducale/onboard/tracker.py: OnboardTracker): they only start it, stop it
# and hear what it says, over the camera API.
# ---------------------------------------------------------------------------------------------------------------------------------


class RemoteRecorder:
    """ducale's handle on the video service's frame ring while the plan is being built (what Executor.recorder holds)."""

    def __init__(self, camera):
        self.camera = camera
        self.adopted = False

    def stop(self):
        if not self.adopted:
            try:
                self.camera.track_stop("plan ended")
            except CameraError:
                pass


class RemoteFollower:
    """ducale's handle on a tracking that runs in the video service: stop() it, and a thread forwards what it says (lost, error)."""

    def __init__(self, camera, target, tracker_name, notify, period=0.4):
        self.camera, self.target, self.tracker_name, self.notify, self.period = camera, target, tracker_name, notify, period
        self.ended, self._stop, self.fps, self.lost, self.center, self._since = False, threading.Event(), 0.0, 0, None, 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        fails = 0
        while not self._stop.wait(self.period):
            try:
                st = self.camera.track_status(self._since)
                fails = 0
            except CameraError as e:
                fails += 1
                if fails >= 10:
                    self.ended = True
                    self.notify({"kind": "error", "target": self.target, "text": f"tracking '{self.target}' stopped: {e}"})
                    return
                continue
            for e in st.get("events", ()):
                self._since = max(self._since, e.get("id", 0))
                if e.get("kind") in ("lost", "error"):                # started / stopped are told by this side
                    self.ended = True
                    self.notify({"kind": e["kind"], "target": self.target, "text": e.get("text", "")})
                    return
            self.fps, self.lost, self.center = st.get("fps", 0.0), st.get("lost", 0), st.get("center")
            if not st.get("active"):
                self.ended = True
                return

    def stop(self, reason="stopped"):
        was_running = not self.ended
        self._stop.set()
        self.ended = True
        try:
            self.camera.track_stop(reason)
        except CameraError:
            pass
        if was_running:
            self.notify({"kind": "stopped", "target": self.target, "text": f"stopped tracking '{self.target}' ({reason})"})

    def status(self):
        return {"target": self.target, "tracker": self.tracker_name, "fps": self.fps, "lost": self.lost, "center": self.center}
