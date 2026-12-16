"""Tracking (ducale/onboard/tracker.py, the `track` and `stop_track` tools): a fake camera API shows a textured object moving across a textured
scene; the plan encodes, detects (on the picture of the moment the request was sent, so the box is stale when the VLM answers), zooms,
then follows; the crop (POST /view) must go after the object."""
import json
import os
import sys
import time
import unittest
from http.server import BaseHTTPRequestHandler

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

try:
    import cv2
    import numpy as np
except ImportError:                      # pragma: no cover
    cv2 = None

from ducale.onboard import tracker as tr

W, H = 1280, 720                 # a snapshot of the whole view
SCALE = 3.0                      # source pixels per snapshot pixel
OBJ = 80                         # the object's size in the snapshot


class Scene:
    """What the camera sees: a fixed textured background and a textured square at x(t) = x0 + speed * (t - t0)."""

    def __init__(self, x0=200.0, y=300.0, speed=120.0):
        rng = np.random.default_rng(1)
        self.bg = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (0, 0), 1.2)
        self.patch = cv2.GaussianBlur(rng.integers(0, 255, (OBJ, OBJ, 3), dtype=np.uint8), (0, 0), 1.0)
        cv2.rectangle(self.patch, (0, 0), (OBJ - 1, OBJ - 1), (255, 255, 255), 3)
        self.x0, self.y, self.speed, self.t0, self.visible = x0, y, speed, time.time(), True

    def x(self, t=None):
        return self.x0 + self.speed * ((time.time() if t is None else t) - self.t0)

    def jpeg(self):
        img = self.bg.copy()
        x = int(self.x())
        if self.visible and 0 <= x <= W - OBJ:
            img[int(self.y):int(self.y) + OBJ, x:x + OBJ] = self.patch
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes()


class Api(BaseHTTPRequestHandler):
    scene = None
    log = []                     # (time, path, body)
    encode_seconds = 1.0         # the VLM's latency: the object moves meanwhile
    seen_at = None               # where the object was when the encode request arrived (the picture the VLM saw)
    only_full = False            # the object is outside the current view: only a picture of the whole field of view shows it
    last_source = None

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/snapshot":
            data = Api.scene.jpeg()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Rect", "0,0,3840,2160")
            self.end_headers()
            self.wfile.write(data)
        elif path == "/view":
            self._send(200, {"zoom": 1.0, "transition_remaining_s": 0})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        Api.log.append((time.time(), self.path, body))
        if self.path == "/vlm/encode":
            Api.last_source = body["source"]
            Api.seen_at = (Api.scene.x(), Api.scene.y, Api.scene.visible and not (Api.only_full and body["source"] == "view"))
            time.sleep(Api.encode_seconds)
            return self._send(200, {"image_id": 1, "timings_s": {"encode": Api.encode_seconds}})
        if self.path == "/vlm/detect":
            x, y, visible = Api.seen_at
            boxes = [{"x0": round(x * SCALE), "y0": round(y * SCALE), "x1": round((x + OBJ) * SCALE), "y1": round((y + OBJ) * SCALE)}] \
                if visible else []
            return self._send(200, {"target": "square", "found": len(boxes), "boxes": boxes, "timings_s": {"detect": 0.3}})
        if self.path == "/view":
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})


class Model:
    def translate(self, text):
        return {"track": "track the square", "stop": "untrack", "zoom": "zoom 2", "zoomon": "zoomon the square"}[text]


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class Pieces(unittest.TestCase):
    def test_the_first_move_zooms_even_when_the_object_is_in_the_middle(self):
        sent = []
        cam = type("Cam", (), {"set_view": lambda self, *a: sent.append(a)})()
        f = tr.Follower(cam, None, None, "mil", "x", 3.0, (1920, 1080), 1.0, lambda e: None, 0, zoom_s=2.0)
        f.smooth = (1920, 1080)                                           # already in the dead zone
        f.move()
        f.move()
        self.assertEqual(sent, [(1920, 1080, 3.0, 2.0)])                  # one zoom over 2 s, then nothing: the normal dead zone is back

    def test_steer_holds_inside_the_dead_zone_and_never_leaves_the_frame(self):
        zoom = 4.0                                                        # the crop is 960 x 540 source pixels
        self.assertIsNone(tr.steer((1930, 1085), (1920, 1080), zoom))     # 10 px off: inside
        goal = tr.steer((2400, 1080), (1920, 1080), zoom)
        self.assertEqual(goal, (2400, 1080))
        edge = tr.steer((3800, 2100), (3000, 1500), zoom)                 # the object is at the edge of the frame
        self.assertEqual(edge, (3840 - 480, 2160 - 270))                  # the crop goes as far as it can
        self.assertIsNone(tr.steer((3800, 2100), (3360, 1890), zoom))     # and does not keep asking for an unreachable centre

    def test_the_start_frame_is_the_one_taken_nearest_the_encode_request(self):
        frames = [(1, 10.0, b"a"), (2, 10.2, b"b"), (3, 10.4, b"c"), (4, 10.6, b"d")]
        self.assertEqual(tr.pick_start(frames, 10.35)[0], 3)
        self.assertEqual(tr.pick_start(frames, 9.0)[0], 1)

    def test_an_opencv_folder_next_to_the_install_or_named_in_the_environment_is_preferred(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "cv2"))
            os.environ["DUCALE_OPENCV"] = d
            try:
                self.assertEqual(tr.opencv_dir(), d)
                os.environ["DUCALE_OPENCV"] = os.path.join(d, "nowhere")
                self.assertIsNone(tr.opencv_dir())                              # no cv2 inside: ignored
            finally:
                del os.environ["DUCALE_OPENCV"]

    def test_a_tracker_is_found_and_the_environment_can_choose(self):
        name, t = tr.make_tracker()
        self.assertIn(name, tr.TRACKERS)
        self.assertIsNotNone(t)
        os.environ["DUCALE_TRACKER"] = "mil"
        try:
            self.assertEqual(tr.make_tracker()[0], "mil")
            os.environ["DUCALE_TRACKER"] = "nonsense"
            self.assertIn(tr.make_tracker()[0], tr.TRACKERS)              # an unknown name falls back to the best one
        finally:
            del os.environ["DUCALE_TRACKER"]

    def test_a_recording_that_missed_the_vlm_moment_is_refused(self):
        class Rec:
            error = None

            def since(self, seq):
                return [(1, 100.0, b"x")]
        with self.assertRaises(RuntimeError) as cm:
            tr.start_following(None, Rec(), "the car", (0, 0, 10, 10), 90.0, 3.0, (0, 0), lambda i: None)
        self.assertIn("do not include the moment", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
