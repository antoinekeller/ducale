"""Tests for services/vision-api/vision-api.py (stdlib only, no Jetson needed).

    python3 -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "vision_api", os.path.join(HERE, "..", "services", "vision-api", "vision-api.py"))
va = importlib.util.module_from_spec(spec)
spec.loader.exec_module(va)


def even(v):
    return int(round(v / 2.0)) * 2


def window(cx, cy, zoom):
    """Same geometry as video-rtsp.py compute_rect (no wheel offset)."""
    w = even(3840 / zoom)
    h = even(w * 720 / 1280)
    left = max(0, min(3840 - w, even(cx - w / 2)))
    top = max(0, min(2160 - h, even(cy - h / 2)))
    return left, top, w, h


class Geometry(unittest.TestCase):
    def test_normalize_target(self):
        self.assertEqual(va.normalize_target("  The   Shoes "), "shoes")
        self.assertEqual(va.normalize_target("a red car"), "red car")
        self.assertEqual(va.normalize_target("the"), "the")      # not an article here
        self.assertEqual(va.normalize_target("   "), "")

    def test_box_to_source(self):
        obj = {"x_min": 0.25, "y_min": 0.5, "x_max": 0.75, "y_max": 1.0}
        self.assertEqual(va.box_to_source(obj, (0, 0, 3840, 2160)),
                         (960.0, 1080.0, 2880.0, 2160.0))
        # image showing the 1920x1080 region at (1000, 500)
        self.assertEqual(va.box_to_source(obj, (1000, 500, 1920, 1080)),
                         (1480.0, 1040.0, 2440.0, 1580.0))

    def test_box_to_source_clamps_and_orders(self):
        obj = {"x_min": 1.2, "y_min": -0.1, "x_max": 0.9, "y_max": 0.2}
        x0, y0, x1, y1 = va.box_to_source(obj, (0, 0, 1000, 1000))
        self.assertTrue(x0 <= x1 and y0 <= y1)
        self.assertEqual((x0, y0), (900.0, 0.0))

    def test_view_for_box(self):
        cx, cy, z = va.view_for_box((850, 400, 1150, 600), 1.6)   # 300x200 box
        self.assertEqual((cx, cy), (1000.0, 500.0))
        self.assertEqual(z, 6.0)                                   # clamped, would be 6.75
        cx, cy, z = va.view_for_box((0, 0, 3000, 1000), 1.6)       # huge box
        self.assertEqual(z, 1.0)
        # width-limited: 960 px wide, 100 px tall, padding 2 -> 3840/1920 = 2
        _, _, z = va.view_for_box((0, 0, 960, 100), 2.0)
        self.assertAlmostEqual(z, 2.0)
        # height-limited: 100 wide, 540 tall, padding 2 -> 2160/1080 = 2
        _, _, z = va.view_for_box((0, 0, 100, 540), 2.0)
        self.assertAlmostEqual(z, 2.0)

    def test_view_for_degenerate_box(self):
        _, _, z = va.view_for_box((500, 500, 500, 500), 1.6)
        self.assertEqual(z, 6.0)

    def test_pick_box(self):
        boxes = [(0, 0, 10, 10), (0, 0, 100, 100), (50, 50, 60, 60)]
        self.assertEqual(va.pick_box(boxes, "largest"), (0, 0, 100, 100))
        self.assertEqual(va.pick_box(boxes, "first"), (0, 0, 10, 10))
        self.assertEqual(va.pick_box(boxes, 2), (50, 50, 60, 60))
        self.assertEqual(va.pick_box(boxes, "all"), (0, 0, 100, 100))
        with self.assertRaises(va.ApiError):
            va.pick_box(boxes, 3)
        with self.assertRaises(va.ApiError):
            va.pick_box(boxes, "smallest")
        with self.assertRaises(va.ApiError):
            va.pick_box(boxes, True)

    def test_refine_choice(self):
        first = (100, 100, 200, 200)
        near = (110, 105, 205, 198)
        far = (900, 900, 1000, 1000)
        self.assertEqual(va.refine_choice(first, [far, near], "largest"), near)
        self.assertIsNone(va.refine_choice(first, [far], "largest"))
        self.assertEqual(va.refine_choice(first, [near, (150, 150, 300, 300)], "all"),
                         (110, 105, 300, 300))


class FakeVideo(BaseHTTPRequestHandler):
    log = []          # (method, path)
    last_rect = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: float(v[0]) for k, v in parse_qs(u.query).items()}
        rect = window(q["cx"], q["cy"], q["zoom"])
        FakeVideo.last_rect = rect
        FakeVideo.log.append(("GET", self.path))
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("X-Rect", "%d,%d,%d,%d" % rect)
        self.send_header("Content-Length", "4")
        self.end_headers()
        self.wfile.write(b"JPEG")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVideo.log.append(("POST", body))
        out = json.dumps({"target": body}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class Flow(unittest.TestCase):
    """zoom_on against a fake video API and a fake VLM that 'sees' an object at a
    known place in the source frame."""

    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeVideo)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        va.VIDEO_API = f"http://127.0.0.1:{cls.srv.server_port}"
        cls.tmp = tempfile.TemporaryDirectory()
        va.WORKDIR = cls.tmp.name

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.tmp.cleanup()

    def setUp(self):
        FakeVideo.log.clear()
        self.calls = []
        self.truth = (2400.0, 800.0, 2700.0, 950.0)    # 300x150 object, source px
        self.first_pass_error = (120.0, -60.0)         # pass 1 is sloppy
        self._orig = va.vlm_request
        va.vlm_request = self.fake_vlm

    def tearDown(self):
        va.vlm_request = self._orig

    def seen(self, rect, noise=(0.0, 0.0)):
        """Normalised box of the true object as it appears in a snapshot of rect."""
        left, top, w, h = rect
        x0, y0, x1, y1 = (self.truth[0] + noise[0], self.truth[1] + noise[1],
                          self.truth[2] + noise[0], self.truth[3] + noise[1])
        n = [(x0 - left) / w, (y0 - top) / h, (x1 - left) / w, (y1 - top) / h]
        if n[2] <= 0 or n[3] <= 0 or n[0] >= 1 or n[1] >= 1:
            return []                                   # outside this snapshot
        c = lambda v: max(0.0, min(1.0, v))
        return [{"x_min": c(n[0]), "y_min": c(n[1]), "x_max": c(n[2]), "y_max": c(n[3])}]

    def fake_vlm(self, request):
        self.calls.append(request)
        first = len(self.calls) == 1
        objs = self.seen(FakeVideo.last_rect, self.first_pass_error if first else (0, 0))
        return {"objects": objs, "size": [1280, 720], "timings": {"encode": 1.8, "detect": 1.2}}

    def posts(self):
        return [b for m, b in FakeVideo.log if m == "POST"]

    def test_refine_lands_on_object(self):
        r = va.op_zoom_on({"target": "The Box", "duration": 2})
        self.assertEqual(r["found"], 1)
        self.assertEqual(self.calls[0]["question"], "box")
        self.assertEqual(r["refine"]["status"], "refined")
        posts = self.posts()
        self.assertEqual(len(posts), 2)                 # fly to wide window, then final
        coarse, final = posts
        tcx, tcy = (self.truth[0] + self.truth[2]) / 2, (self.truth[1] + self.truth[3]) / 2
        # final view is centred on the TRUE object, not the sloppy first pass
        self.assertAlmostEqual(final["cx"], tcx, delta=2)
        self.assertAlmostEqual(final["cy"], tcy, delta=2)
        # and the object (padded) fits the window it was given
        left, top, w, h = window(final["cx"], final["cy"], final["zoom"])
        self.assertLessEqual(left, self.truth[0])
        self.assertGreaterEqual(left + w, self.truth[2])
        self.assertLess(coarse["zoom"], final["zoom"])  # coarse window is wider
        # the first move outlasts the second VLM pass (1.8 + 1.2 + overhead) so it is
        # still moving when the final target arrives
        self.assertGreater(coarse["duration"], 1.8 + 1.2 + va.REFINE_OVERHEAD)
        self.assertTrue(r["moved"])
        self.assertEqual(final["duration"], 2.0)

    def test_without_refine_uses_first_pass(self):
        r = va.op_zoom_on({"target": "box", "refine": False})
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.posts()), 1)
        tcx = (self.truth[0] + self.truth[2]) / 2
        self.assertAlmostEqual(self.posts()[0]["cx"], tcx + self.first_pass_error[0], delta=2)
        self.assertEqual(r["refine"]["status"], "skipped")

    def test_not_found_does_not_move(self):
        self.truth = (-5000, -5000, -4000, -4000)
        with self.assertRaises(va.ApiError) as cm:
            va.op_zoom_on({"target": "ghost"})
        self.assertEqual(cm.exception.status, 404)
        self.assertEqual(self.posts(), [])
        self.assertFalse(cm.exception.extra["result"]["moved"])

    def test_refine_finds_nothing_keeps_first_pass(self):
        orig = self.fake_vlm
        def vlm(req):
            r = orig(req)
            if len(self.calls) == 2:
                r["objects"] = []
            return r
        va.vlm_request = vlm
        r = va.op_zoom_on({"target": "box"})
        self.assertEqual(r["refine"]["status"], "no_detection")
        tcx = (self.truth[0] + self.truth[2]) / 2
        self.assertAlmostEqual(self.posts()[-1]["cx"], tcx + self.first_pass_error[0], delta=2)

    def test_instant_zoom_stays_instant(self):
        va.op_zoom_on({"target": "box", "duration": 0})
        self.assertEqual([p["duration"] for p in self.posts()], [0.0, 0.0])

    def test_coarse_move_duration(self):
        self.assertEqual(va.coarse_move_duration({"encode": 1.8, "detect": 0.6}, 2.0), 3.7)
        self.assertEqual(va.coarse_move_duration({"encode": 0.1, "detect": 0.1}, 2.0), 2.0)
        self.assertEqual(va.coarse_move_duration({}, 2.0), 4.3)

    def test_validation(self):
        for bad in ({}, {"target": ""}, {"target": 5}, {"target": "x" * 101},
                    {"target": "x", "padding": 0.5}, {"target": "x", "duration": -1},
                    {"target": "x", "refine": "yes"}, {"target": "x", "pick": "smallest"},
                    {"target": "x", "duration": True}, "nope"):
            with self.assertRaises(va.ApiError, msg=repr(bad)) as cm:
                va.op_zoom_on(bad)
            self.assertEqual(cm.exception.status, 400, repr(bad))
        self.assertEqual(self.calls, [])                # nothing reached the VLM

    def test_find_does_not_move(self):
        r = va.op_find({"target": "box", "region": {"cx": 2550, "cy": 875, "zoom": 3}})
        self.assertEqual(r["found"], 1)
        self.assertEqual(self.posts(), [])
        b = r["boxes"][0]
        self.assertAlmostEqual(b["x0"], self.truth[0] + self.first_pass_error[0], delta=2)


if __name__ == "__main__":
    unittest.main()
