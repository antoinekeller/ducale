"""Client for the drone camera's HTTP API (video-rtsp.py, port 8080 on the Jetson).

  POST /view     {"zoom": 2}                         virtual zoom, 1 = whole sensor
  POST /zoom_on  {"target": "the shoes", "pick": "all"}   VLM finds the target, then zooms on it
  GET  /view                                          current view, including transition_remaining_s

On the Jetson itself the URL is http://127.0.0.1:8080; from a laptop on the USB link it is
http://192.168.55.1:8080. zoom_on targets must be English (the vision model is English only).
"""
import json
import threading
import time
import urllib.error
import urllib.request

from .errors import CameraError


def _body(d):
    return json.dumps(d, separators=(",", ":"))


class _Progress:
    """While a long request runs, poll GET /vlm/progress and hand every new event to `on_event` (the request itself returns only
    at the end; the video service forwards whole answers, so the server cannot stream). An older server without the endpoint
    just gives no events."""

    def __init__(self, camera, on_event, every=0.25):
        self.cam, self.on_event, self.every = camera, on_event, every
        self.after, self.thread, self._stop = None, None, threading.Event()

    def _drain(self):
        got = self.cam._request(f"/vlm/progress?after={self.after}", None, 3)
        for e in got.get("events", []):
            self.after = e["seq"]
            self.on_event({k: e[k] for k in ("step", "text", "state", "seconds") if k in e})

    def _run(self):
        while not self._stop.wait(self.every):
            try:
                self._drain()
            except (CameraError, KeyError, TypeError, ValueError):
                pass

    def __enter__(self):
        if self.on_event is None:
            return self
        try:
            self.after = self.cam._request("/vlm/progress", None, 2)["seq"]
        except (CameraError, KeyError, TypeError):
            return self                                    # no progress endpoint: carry on without sub-steps
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        if self.thread is not None:
            self._stop.set()
            self.thread.join(2)
            try:
                self._drain()                              # what happened since the last poll
            except (CameraError, KeyError, TypeError, ValueError):
                pass
        return False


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

    def query(self, question):
        """Ask the VLM (Moondream2) a question about the live image: {"answer": "...", ...}. One short sentence."""
        body = {"question": question}
        self.last_curl = self.curl("/vlm/query", body)
        return self._request("/vlm/query", body, timeout=90)         # encode the frame (~2 s) then answer

    def zoom_on(self, target, pick="all", on_event=None):
        """Find the target with the VLM, then zoom on it. `on_event` receives {step, text, state[, seconds]} for each stage
        while it runs (frame, encoding, detection, refinement, zoom), then one for waiting until the view has settled."""
        body = {"target": target, "pick": pick}
        self.last_curl = self.curl("/zoom_on", body)
        with _Progress(self, on_event):
            res = self._request("/zoom_on", body, timeout=90)  # two VLM passes, several seconds
        if on_event:
            on_event({"step": "settle", "text": "Waiting for the camera to finish zooming", "state": "running"})
        t = time.time()
        self._settle()
        if on_event:
            on_event({"step": "settle", "text": "Camera zoom finished", "state": "done", "seconds": round(time.time() - t, 2)})
        return res


class DryRunCamera(Camera):
    """Prints nothing itself; the executor shows last_curl. Pretends everything worked."""

    def __init__(self):
        super().__init__("http://127.0.0.1:8080")
        self.zoom = 3.0  # the video API's default view is x3

    def view(self):
        return {"cx": 1920.0, "cy": 1080.0, "zoom": self.zoom}

    def health(self):
        return {"vlm": {"state": "dry-run"}, "ok": True}

    def set_zoom(self, level):
        self.last_curl = self.curl("/view", {"zoom": int(level) if float(level).is_integer() else level})
        self.zoom = float(level)
        return self.zoom

    def query(self, question):
        self.last_curl = self.curl("/vlm/query", {"question": question})
        return {"question": question, "answer": None, "dry_run": True}

    def zoom_on(self, target, pick="all", on_event=None):
        self.last_curl = self.curl("/zoom_on", {"target": target, "pick": pick})
        return {"target": target, "found": 1, "moved": True, "dry_run": True}
