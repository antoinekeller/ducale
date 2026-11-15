"""Tests for platform/jetson/services/vision-api/vision-api.py (stdlib only, no Jetson needed).

    python3 -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "vision_api", os.path.join(HERE, "..", "platform", "jetson", "services", "vision-api", "vision-api.py"))
va = importlib.util.module_from_spec(spec)
spec.loader.exec_module(va)
REAL_REQUIRE_VLM = va.require_vlm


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

    view_rect = {"left": 1000, "top": 500, "width": 1280, "height": 720}
    snapshot_error = None            # (status, json) to answer /snapshot with

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/view":
            out = json.dumps({"rect": FakeVideo.view_rect}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        if FakeVideo.snapshot_error:
            code, obj = FakeVideo.snapshot_error
            out = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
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
        va._cache.update(image_id=None, rect=None)
        self.calls = []
        self.encoded, self.detects = 0, 0
        self.truth = (2400.0, 800.0, 2700.0, 950.0)    # 300x150 object, source px
        self.first_pass_error = (120.0, -60.0)         # pass 1 is sloppy
        self._orig = va.vlm_request
        va.vlm_request = self.fake_vlm
        va.require_vlm = lambda: None             # readiness is tested separately

    def tearDown(self):
        va.vlm_request = self._orig
        va.require_vlm = REAL_REQUIRE_VLM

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
        cmd = request["cmd"]
        if cmd == "encode_image":
            self.encoded = getattr(self, "encoded", 0) + 1
            return {"image_id": self.encoded, "size": [1280, 720], "timings": {"encode": 1.8}}
        if cmd == "query_image":
            return {"answer": "a table", "size": [1280, 720], "timings": {"encode": 1.8, "query": 0.4}}
        if cmd == "points_image":
            return {"points": [{"x": 0.5, "y": 0.5}], "size": [1280, 720],
                    "timings": {"encode": 1.8, "points": 0.3}}
        self.detects = getattr(self, "detects", 0) + 1
        first = self.detects == 1                     # pass 1 is sloppy
        objs = self.seen(FakeVideo.last_rect, self.first_pass_error if first else (0, 0))
        return {"objects": objs, "size": [1280, 720], "timings": {"encode": 1.8, "detect": 1.2}}

    def posts(self):
        return [b for m, b in FakeVideo.log if m == "POST"]

    def test_refine_lands_on_object(self):
        r = va.op_zoom_on({"target": "The Box", "duration": 2})
        self.assertEqual(r["found"], 1)
        self.assertEqual(self.calls[1]["question"], "box")        # call 0 encodes, call 1 detects on that image
        self.assertEqual(self.calls[1]["image_id"], 1)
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

    def test_zoom_on_reports_each_step_as_it_goes(self):
        start = va.progress_since(None)["seq"]
        va.op_zoom_on({"target": "The Box", "duration": 2})
        ev = va.progress_since(start)["events"]
        self.assertEqual([e["seq"] for e in ev], sorted(e["seq"] for e in ev))
        steps = [(e["step"], e["state"]) for e in ev]
        self.assertEqual(steps[:6], [("full.snapshot", "running"), ("full.snapshot", "done"), ("full.encode", "running"),
                                     ("full.encode", "done"), ("full.detect", "running"), ("full.detect", "done")])
        self.assertEqual([e["text"] for e in ev[:6:2]], ["Grabbing a frame", "Encoding the image", "Looking for 'box'"])
        self.assertEqual(ev[3]["seconds"], 1.8)                       # the encode time, not the cached detect's 0
        self.assertEqual(ev[5]["seconds"], 1.2)
        self.assertEqual(ev[5]["text"], "Found 1 'box'")
        self.assertIn(("refine.detect", "done"), steps)
        self.assertEqual(steps[-2:], [("zoom", "running"), ("zoom", "done")])
        self.assertIn("Zooming to x", ev[-1]["text"])

    def test_nothing_found_reports_it_and_never_zooms(self):
        self.truth = (-5000, -5000, -4000, -4000)
        start = va.progress_since(None)["seq"]
        with self.assertRaises(va.ApiError):
            va.op_zoom_on({"target": "ghost"})
        ev = va.progress_since(start)["events"]
        self.assertEqual(ev[-1]["text"], "No 'ghost' found")
        self.assertNotIn("zoom", [e["step"] for e in ev])

    def test_progress_is_bounded_and_after_filters(self):
        for i in range(250):
            va.note("x", str(i))
        self.assertLessEqual(len(va.progress_since(0)["events"]), 200)
        now = va.progress_since(None)
        self.assertEqual(now["events"], [])
        va.note("y", "late")
        self.assertEqual([e["text"] for e in va.progress_since(now["seq"])["events"]], ["late"])

    def test_without_refine_uses_first_pass(self):
        r = va.op_zoom_on({"target": "box", "refine": False})
        self.assertEqual([c["cmd"] for c in self.calls], ["encode_image", "detect_image"])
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
            if self.detects == 2 and req["cmd"] == "detect_image":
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

    def test_idle_camera_pipeline_gives_a_clear_error(self):
        FakeVideo.snapshot_error = (504, {
            "error": "no frame within 3.0s: the camera pipeline is not running. It only runs "
                     "while a stream client is connected: is video-keepalive.service active?",
            "code": "video_no_frame", "retry_after_s": 5})
        try:
            with self.assertRaises(va.ApiError) as cm:
                va.op_query({"question": "q"})
        finally:
            FakeVideo.snapshot_error = None
        e = cm.exception
        self.assertEqual((e.status, e.extra["code"], e.extra["retry_after_s"]), (503, "video_no_frame", 5))
        self.assertIn("video-keepalive", e.message)
        self.assertNotIn("b'", e.message)                       # no raw bytes repr
        self.assertEqual(self.calls, [])                        # the VLM was never called

    def test_video_error_without_json_body(self):
        FakeVideo.snapshot_error = (500, {})                    # empty object
        try:
            with self.assertRaises(va.ApiError) as cm:
                va.op_query({"question": "q"})
        finally:
            FakeVideo.snapshot_error = None
        self.assertEqual(cm.exception.status, 502)
        self.assertEqual(cm.exception.extra["code"], "video_error")

    def test_video_api_down(self):
        saved = va.VIDEO_API
        va.VIDEO_API = "http://127.0.0.1:9"
        try:
            with self.assertRaises(va.ApiError) as cm:
                va.op_query({"question": "q"})
        finally:
            va.VIDEO_API = saved
        self.assertEqual((cm.exception.status, cm.exception.extra["code"]), (502, "video_unreachable"))

    def test_validation(self):
        for bad in ({}, {"target": ""}, {"target": 5}, {"target": "x" * 101},
                    {"target": "x", "padding": 0.5}, {"target": "x", "duration": -1},
                    {"target": "x", "refine": "yes"}, {"target": "x", "pick": "smallest"},
                    {"target": "x", "duration": True}, "nope"):
            with self.assertRaises(va.ApiError, msg=repr(bad)) as cm:
                va.op_zoom_on(bad)
            self.assertEqual(cm.exception.status, 400, repr(bad))
        self.assertEqual(self.calls, [])                # nothing reached the VLM

    def gets(self):
        return [p for m, p in FakeVideo.log if m == "GET"]

    def test_query_full_source(self):
        r = va.op_query({"question": "what is this?"})
        self.assertEqual(r["answer"], "a table")
        self.assertEqual(r["region"], {"left": 0, "top": 0, "width": 3840, "height": 2160})
        self.assertIn("cx=1920.0&cy=1080.0&zoom=1.0000", self.gets()[0])
        self.assertEqual(self.calls[0]["cmd"], "query_image")
        self.assertTrue(self.calls[0]["brief"])
        self.assertEqual(self.posts(), [])                       # never moves the view
        timings = r["timings_s"]                                 # where the time went: the frame grab, the VLM's two steps, all of it
        self.assertEqual(list(timings), ["snapshot", "encode", "query", "total"])
        self.assertTrue(all(isinstance(v, float) for v in timings.values()))

    def test_source_view_uses_what_the_stream_shows(self):
        FakeVideo.view_rect = {"left": 1000, "top": 500, "width": 1280, "height": 720}
        r = va.op_query({"question": "q", "source": "view"})
        self.assertIn("cx=1640.0&cy=860.0&zoom=3.0000", self.gets()[-1])
        self.assertEqual(r["region"]["width"], 1280)

    def test_source_window(self):
        va.op_query({"question": "q", "source": {"cx": 2000, "cy": 900, "zoom": 2}})
        self.assertIn("cx=2000.0&cy=900.0&zoom=2.0000", self.gets()[-1])
        for bad in ("nowhere", {"zoom": 99}, {"cx": "a"}, 7):
            with self.assertRaises(va.ApiError, msg=repr(bad)):
                va.op_query({"question": "q", "source": bad})

    def test_points_in_source_pixels(self):
        r = va.op_points({"target": "the shoes", "source": {"cx": 1920, "cy": 1080, "zoom": 3}})
        self.assertEqual(r["points"], [{"x": 1920, "y": 1080}])   # centre of that window
        self.assertEqual(self.calls[0]["question"], "shoes")
        self.assertEqual(r["overlay"], "/vlm/overlay/points.png")

    def test_encode_then_ask_with_id_skips_snapshot(self):
        e = va.op_encode({"source": {"cx": 2550, "cy": 875, "zoom": 3}})
        self.assertEqual(e["image_id"], 1)
        n_gets = len(self.gets())
        q = va.op_query({"question": "what?", "image_id": 1})
        d = va.op_detect({"target": "box", "image_id": 1})
        self.assertEqual(len(self.gets()), n_gets)                # no new snapshot
        self.assertEqual([c["cmd"] for c in self.calls[1:]], ["query_image", "detect_image"])
        for c in self.calls[1:]:
            self.assertEqual(c["image_id"], 1)
            self.assertNotIn("path", c)
        self.assertEqual(q["image_id"], 1)
        self.assertEqual(q["region"], e["region"])                # cached image's region
        # boxes convert with the cached image's region, not the full frame
        self.assertEqual(d["region"], e["region"])

    def test_expired_and_invalid_image_ids(self):
        with self.assertRaises(va.ApiError) as cm:               # nothing cached
            va.op_query({"question": "q", "image_id": 5})
        self.assertEqual(cm.exception.status, 410)
        self.assertEqual(self.calls, [])                          # rejected before the VLM
        va.op_encode({})
        with self.assertRaises(va.ApiError) as cm:
            va.op_query({"question": "q", "image_id": 2})
        self.assertEqual(cm.exception.status, 410)
        with self.assertRaises(va.ApiError) as cm:
            va.op_query({"question": "q", "image_id": 1, "source": "full"})
        self.assertEqual(cm.exception.status, 400)
        for bad in ("1", 1.5, True):
            with self.assertRaises(va.ApiError) as cm:
                va.op_query({"question": "q", "image_id": bad})
            self.assertEqual(cm.exception.status, 400, repr(bad))

    def test_vlm_says_expired_clears_cache(self):
        va.op_encode({})
        self.assertEqual(va._cache["image_id"], 1)
        orig = va.vlm_request
        va.vlm_request = lambda req: {"error": "image_id 1 expired", "code": "image_expired"}
        try:
            with self.assertRaises(va.ApiError) as cm:
                va.op_query({"question": "q", "image_id": 1})
        finally:
            va.vlm_request = orig
        self.assertEqual(cm.exception.status, 410)
        self.assertIsNone(va._cache["image_id"])
        self.assertEqual(cm.exception.extra["code"], "image_expired")

    def test_query_validation(self):
        for bad in ({}, {"question": ""}, {"question": 3}, {"question": "x" * 301},
                    {"question": "q", "brief": "yes"}, []):
            with self.assertRaises(va.ApiError, msg=repr(bad)) as cm:
                va.op_query(bad)
            self.assertEqual(cm.exception.status, 400)
        self.assertEqual(self.calls, [])

    def test_find_does_not_move(self):
        r = va.op_detect({"target": "box", "region": {"cx": 2550, "cy": 875, "zoom": 3}})
        self.assertEqual(r["found"], 1)
        self.assertEqual(self.posts(), [])
        b = r["boxes"][0]
        self.assertAlmostEqual(b["x0"], self.truth[0] + self.first_pass_error[0], delta=2)


class Http(unittest.TestCase):
    """The real request handler on a real socket."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        va.WORKDIR = cls.tmp.name
        with open(os.path.join(cls.tmp.name, "detect.png"), "wb") as f:
            f.write(b"\x89PNG fake")
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), va.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.tmp.cleanup()

    def req(self, method, path, body=None):
        import urllib.request, urllib.error
        data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
        r = urllib.request.Request(self.base + path, data=data, method=method)
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def test_bad_bodies_get_clean_errors_and_json_ends_with_newline(self):
        for body in (b"[]", b'"x"', b"nope", b"{}"):
            code, h, data = self.req("POST", "/vlm/query", body)
            self.assertEqual(code, 400, body)
            self.assertTrue(data.endswith(b"\n"))
            self.assertIn("error", json.loads(data))

    def test_routes(self):
        self.assertEqual(self.req("POST", "/nope", {})[0], 404)
        self.assertEqual(self.req("GET", "/nope")[0], 404)
        self.assertEqual(self.req("POST", "/find", {})[0], 400)      # alias exists, needs a target
        for p in ("/vlm/detect", "/vlm/points", "/vlm/query", "/vlm/encode", "/zoom_on"):
            self.assertIn(p, va.ROUTES)
        code, _, data = self.req("GET", "/vlm/last")
        self.assertEqual(code, 200)

    def test_progress_endpoint(self):
        code, _, data = self.req("GET", "/vlm/progress")
        pos = json.loads(data)
        self.assertEqual((code, pos["events"]), (200, []))
        va.note("t", "hello")
        code, _, data = self.req("GET", f"/vlm/progress?after={pos['seq']}")
        got = json.loads(data)
        self.assertEqual([e["text"] for e in got["events"]], ["hello"])
        self.assertEqual(got["seq"], pos["seq"] + 1)
        self.assertEqual(self.req("GET", "/vlm/progress?after=x")[0], 400)

    def test_overlay_served_and_path_traversal_refused(self):
        code, h, data = self.req("GET", "/vlm/overlay/detect.png")
        self.assertEqual((code, h["Content-Type"], data), (200, "image/png", b"\x89PNG fake"))
        self.assertEqual(self.req("GET", "/vlm/overlay/missing.png")[0], 404)
        for bad in ("../etc/passwd", "..%2f..%2fetc%2fpasswd", "a/b.png", ".hidden.png", "x.txt"):
            self.assertEqual(self.req("GET", "/vlm/overlay/" + bad)[0], 404, bad)

    def test_overlay_urls_use_the_clients_host(self):
        class H:                                    # minimal stand-in for the handler
            headers = {"Host": "192.168.55.1:8080"}
        res = {"overlay": "/vlm/overlay/detect.png",
               "overlays": {"full": "/vlm/overlay/full_detect.png"}}
        va.Handler._absolute_urls(H, res)
        self.assertEqual(res["overlay"], "http://192.168.55.1:8080/vlm/overlay/detect.png")
        self.assertEqual(res["overlays"]["full"], "http://192.168.55.1:8080/vlm/overlay/full_detect.png")


def write_status(path, state, elapsed=0, pid=None, detail=None):
    import time
    with open(path, "w") as f:
        json.dump({"state": state, "pid": os.getpid() if pid is None else pid,
                   "started": time.time() - elapsed, "since": time.time(), "detail": detail}, f)


class VlmLoading(unittest.TestCase):
    """What a client sees while the VLM server loads / restarts / is gone."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.status = os.path.join(self.tmp.name, "status.json")
        self.sock = os.path.join(self.tmp.name, "vlm.sock")
        self._saved = (va.VLM_STATUS_PATH, va.VLM_SOCKET, va.VLM_TIMEOUT, va.WORKDIR)
        va.VLM_STATUS_PATH, va.VLM_SOCKET, va.WORKDIR = self.status, self.sock, self.tmp.name
        va._cache.update(image_id=None, rect=None)
        FakeVideo.log.clear()

    def tearDown(self):
        va.VLM_STATUS_PATH, va.VLM_SOCKET, va.VLM_TIMEOUT, va.WORKDIR = self._saved
        self.tmp.cleanup()

    def err(self, fn, *a):
        with self.assertRaises(va.ApiError) as cm:
            fn(*a)
        return cm.exception

    def test_status_states(self):
        self.assertEqual(va.vlm_status()["state"], "not_running")           # no file
        write_status(self.status, "loading", elapsed=30)
        st = va.vlm_status()
        self.assertEqual(st["state"], "loading")
        self.assertAlmostEqual(st["elapsed_s"], 30, delta=2)
        write_status(self.status, "warming_up")
        self.assertEqual(va.vlm_status()["state"], "warming_up")
        write_status(self.status, "ready")
        self.assertEqual(va.vlm_status()["state"], "ready")
        write_status(self.status, "weird")
        self.assertEqual(va.vlm_status()["state"], "not_running")
        with open(self.status, "w") as f:
            f.write("{not json")
        self.assertEqual(va.vlm_status()["state"], "not_running")           # torn/garbage file

    def test_dead_process_is_not_trusted(self):
        import subprocess
        p = subprocess.Popen(["true"]); p.wait()
        write_status(self.status, "ready", pid=p.pid)         # the file outlived its process
        self.assertEqual(va.vlm_status()["state"], "not_running")
        write_status(self.status, "loading", pid=p.pid)
        self.assertEqual(va.vlm_status()["state"], "not_running")

    def test_loading_message_and_retry_hint(self):
        write_status(self.status, "loading", elapsed=30)
        e = self.err(REAL_REQUIRE_VLM)
        self.assertEqual((e.status, e.extra["code"]), (503, "vlm_loading"))
        self.assertIn("loading the model", e.message)
        self.assertAlmostEqual(e.extra["retry_after_s"], va.VLM_EXPECTED_LOAD_S - 30, delta=2)
        write_status(self.status, "warming_up", elapsed=85)
        e = self.err(REAL_REQUIRE_VLM)
        self.assertIn("warming up", e.message)
        self.assertAlmostEqual(e.extra["retry_after_s"], 15, delta=2)
        write_status(self.status, "loading", elapsed=500)      # slower than usual: never 0
        self.assertGreaterEqual(self.err(REAL_REQUIRE_VLM).extra["retry_after_s"], 5)

    def test_failed_and_not_running(self):
        write_status(self.status, "failed", detail="model load failed: CUDA out of memory")
        e = self.err(REAL_REQUIRE_VLM)
        self.assertEqual(e.extra["code"], "vlm_failed")
        self.assertIn("CUDA out of memory", e.message)
        os.remove(self.status)
        e = self.err(REAL_REQUIRE_VLM)
        self.assertEqual((e.status, e.extra["code"]), (503, "vlm_not_running"))

    def test_ready_but_no_socket_is_not_ready(self):
        write_status(self.status, "ready")
        self.assertEqual(self.err(REAL_REQUIRE_VLM).extra["code"], "vlm_not_running")
        open(self.sock, "w").close()
        REAL_REQUIRE_VLM()                                      # now it passes

    def test_every_vlm_call_fails_fast_before_any_snapshot(self):
        write_status(self.status, "loading", elapsed=10)
        calls = (va.op_query, {"question": "q"}), (va.op_detect, {"target": "x"}), \
                (va.op_points, {"target": "x"}), (va.op_encode, {}), (va.op_zoom_on, {"target": "x"}), \
                (va.op_query, {"question": "q", "source": "view"})
        for fn, body in calls:
            e = self.err(fn, body)
            self.assertEqual((e.status, e.extra["code"]), (503, "vlm_loading"), fn.__name__)
        self.assertEqual(FakeVideo.log, [])                     # no snapshot, no /view call

    def test_bad_input_is_still_a_400_while_loading(self):
        write_status(self.status, "loading")
        for fn, body in ((va.op_query, {}), (va.op_detect, {"target": ""}),
                         (va.op_zoom_on, {"target": "x", "pick": "nope"})):
            self.assertEqual(self.err(fn, body).status, 400)

    def test_health_reports_vlm_state(self):
        write_status(self.status, "loading", elapsed=12)
        h = va.health()
        self.assertEqual(h["vlm"]["state"], "loading")
        self.assertFalse(h["ok"])

    # -- real socket failures (a stub msgpack stands in where it is not installed) ----

    def ensure_msgpack(self):
        """msgpack lives only in the VLM virtualenv on the Jetson; a tiny stand-in
        (one JSON document per line) keeps these tests runnable anywhere."""
        try:
            import msgpack                                       # noqa: F401
        except ImportError:
            import types
            stub = types.ModuleType("msgpack")
            stub.packb = lambda o: json.dumps(o).encode() + b"\n"
            class Unpacker:
                def __init__(self, raw=False): self.buf = b""
                def feed(self, c): self.buf += c
                def __iter__(self):
                    while b"\n" in self.buf:
                        line, self.buf = self.buf.split(b"\n", 1)
                        yield json.loads(line)
            stub.Unpacker = Unpacker
            sys.modules["msgpack"] = stub
            self.addCleanup(sys.modules.pop, "msgpack", None)

    def with_socket_server(self, behaviour):
        import socket as pysock
        self.ensure_msgpack()
        srv = pysock.socket(pysock.AF_UNIX, pysock.SOCK_STREAM)
        srv.bind(self.sock); srv.listen(1)
        def run():
            conn, _ = srv.accept()
            conn.recv(65536)
            behaviour(conn)
        threading.Thread(target=run, daemon=True).start()
        self.addCleanup(srv.close)

    def test_socket_server_dies_mid_request(self):
        write_status(self.status, "ready")
        self.with_socket_server(lambda c: c.close())             # accepts, then vanishes
        e = self.err(va.vlm_request, {"cmd": "query_image"})
        self.assertEqual((e.status, e.extra["code"]), (503, "vlm_restarted"))
        self.assertGreater(e.extra["retry_after_s"], 30)

    def test_socket_server_never_answers(self):
        write_status(self.status, "ready")
        va.VLM_TIMEOUT = 0.3
        stop = threading.Event()
        self.with_socket_server(lambda c: stop.wait(5))
        self.addCleanup(stop.set)
        e = self.err(va.vlm_request, {"cmd": "query_image"})
        self.assertEqual((e.status, e.extra["code"]), (504, "vlm_timeout"))

    def test_stale_socket_file_after_a_crash(self):
        import socket as pysock
        s = pysock.socket(pysock.AF_UNIX, pysock.SOCK_STREAM)
        s.bind(self.sock); s.close()                             # file stays, nobody listens
        self.assertTrue(os.path.exists(self.sock))
        self.ensure_msgpack()
        write_status(self.status, "loading", elapsed=20)        # new process is starting
        self.assertEqual(self.err(va.vlm_request, {"cmd": "x"}).extra["code"], "vlm_loading")
        write_status(self.status, "ready")                       # claims ready, but refuses
        self.assertEqual(self.err(va.vlm_request, {"cmd": "x"}).extra["code"], "vlm_unreachable")

    def test_working_socket_still_works(self):
        write_status(self.status, "ready")
        self.with_socket_server(lambda c: (c.sendall(json.dumps({"answer": "hi"}).encode() + b"\n"), c.close()))
        self.assertEqual(va.vlm_request({"cmd": "query_image"}), {"answer": "hi"})


class RefineFallback(Flow):
    """The VLM goes away between the two passes of /zoom_on."""

    def test_refine_failure_finishes_the_zoom_on_the_first_box(self):
        orig = self.fake_vlm
        def vlm(req):
            if len(self.calls) >= 2:                              # the first pass (encode + detect) went through
                self.calls.append(req)
                raise va.ApiError(503, "the VLM server restarted", code="vlm_restarted")
            return orig(req)
        va.vlm_request = vlm
        r = va.op_zoom_on({"target": "box"})
        self.assertEqual(r["refine"]["status"], "failed")
        self.assertEqual(r["refine"]["code"], "vlm_restarted")
        self.assertNotIn("refine", r["overlays"])
        self.assertTrue(r["moved"])
        posts = self.posts()
        self.assertEqual(len(posts), 2)                          # wide window, then final
        tcx = (self.truth[0] + self.truth[2]) / 2
        self.assertAlmostEqual(posts[-1]["cx"], tcx + self.first_pass_error[0], delta=2)

    def test_first_pass_failure_does_not_move_the_view(self):
        def vlm(req):
            raise va.ApiError(503, "gone", code="vlm_restarted")
        va.vlm_request = vlm
        with self.assertRaises(va.ApiError):
            va.op_zoom_on({"target": "box"})
        self.assertEqual(self.posts(), [])


class HttpLoading(unittest.TestCase):
    def test_503_has_retry_after_header_and_code(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        saved = (va.VLM_STATUS_PATH, va.VLM_SOCKET)
        va.VLM_STATUS_PATH, va.VLM_SOCKET = os.path.join(tmp.name, "s.json"), os.path.join(tmp.name, "x.sock")
        self.addCleanup(lambda: (setattr(va, "VLM_STATUS_PATH", saved[0]), setattr(va, "VLM_SOCKET", saved[1])))
        write_status(va.VLM_STATUS_PATH, "loading", elapsed=40)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), va.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        import urllib.request, urllib.error
        r = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/vlm/query",
                                   data=b'{"question": "q"}', method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(r, timeout=5)
        e = cm.exception
        body = json.loads(e.read())
        self.assertEqual(e.code, 503)
        self.assertEqual(body["code"], "vlm_loading")
        self.assertEqual(int(e.headers["Retry-After"]), body["retry_after_s"])
        self.assertIn("retry in about", body["error"])
        # health still answers while loading
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/vlm/health", timeout=5) as h:
            self.assertEqual(json.loads(h.read())["vlm"]["state"], "loading")


if __name__ == "__main__":
    unittest.main()
