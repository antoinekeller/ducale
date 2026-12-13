"""`zoom on X` as a plan of six steps (ducale/tools/camera.py stages, ducale/zoom.py), against a fake camera API that answers
/vlm/encode, /vlm/detect and /view like the Jetson's, with an object at a known place. Also keeps ducale/zoom.py in step with the
vision API's own geometry."""
import importlib.util
import json
import os
import random
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from ducale import zoom as zm
from ducale.agent import Agent
from ducale.camera import Camera
from ducale.events import StepFailed, StepFinished, StepStarted
from ducale.executor import Executor
from ducale.link import DryRunLink
from ducale.safety import Limits

_spec = importlib.util.spec_from_file_location(
    "vision_api", os.path.join(HERE, "..", "platform", "jetson", "services", "vision-api", "vision-api.py"))
va = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(va)

TRUTH = (2400.0, 800.0, 2700.0, 950.0)          # the object, source pixels (300 x 150)


class Api(BaseHTTPRequestHandler):
    log = []                  # (path, body)
    fail = set()              # paths that answer 502
    sloppy = (120.0, -60.0)   # the first pass is off by this much
    hide = False              # nothing is there
    view = (1920.0, 1080.0, 1.0)   # (cx, cy, zoom) of what the video stream shows

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode() + b"\n"
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"zoom": 1.0, "transition_remaining_s": 0})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        Api.log.append((self.path, body))
        if self.path in Api.fail and self.path != "/vlm/detect":
            return self._send(502, {"error": "vlm gone"})
        if self.path == "/vlm/encode":
            n = sum(1 for p, _ in Api.log if p == "/vlm/encode")
            src = body["source"]
            cx, cy, z = Api.view if src == "view" else (1920.0, 1080.0, 1.0) if src == "full" else (src["cx"], src["cy"], src["zoom"])
            w, h = 3840 / z, 2160 / z
            Api.rects = getattr(Api, "rects", {})
            Api.rects[n] = (cx - w / 2, cy - h / 2, w, h)
            return self._send(200, {"image_id": n, "timings_s": {"encode": 1.8}})
        if self.path == "/vlm/detect":
            n = body["image_id"]
            if "detect2" in Api.fail and n == 2:
                return self._send(502, {"error": "vlm gone"})
            left, top, w, h = Api.rects[n]
            dx, dy = Api.sloppy if n == 1 else (0, 0)
            x0, y0, x1, y1 = TRUTH[0] + dx, TRUTH[1] + dy, TRUTH[2] + dx, TRUTH[3] + dy
            inside = not Api.hide and x1 > left and x0 < left + w and y1 > top and y0 < top + h
            boxes = [{"x0": round(x0), "y0": round(y0), "x1": round(x1), "y1": round(y1)}] if inside else []
            return self._send(200, {"target": "box", "found": len(boxes), "boxes": boxes, "timings_s": {"detect": 1.2}})
        if self.path == "/view":
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})


class Model:
    def translate(self, text):
        return "zoomon the box"


class ZoomPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Api)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.cam = Camera(f"http://127.0.0.1:{cls.srv.server_port}")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Api.log, Api.fail, Api.hide, Api.rects, Api.view = [], set(), False, {}, (1920.0, 1080.0, 1.0)

    def run_plan(self):
        link = DryRunLink()
        return list(Agent(Model(), link, Executor(link, self.cam), Limits()).handle("zoom on the box"))

    def views(self):
        return [b for p, b in Api.log if p == "/view"]

    def test_the_plan_has_three_steps_and_each_one_reports(self):
        events = self.run_plan()
        plan = next(e for e in events if type(e).__name__ == "Plan")
        self.assertEqual(plan.steps, ["grab and encode the current view", "detect 'the box' in it", "zoom the camera on 'the box'"])
        done = [e for e in events if isinstance(e, StepFinished)]
        self.assertEqual([e.index for e in done], [1, 2, 3])
        self.assertTrue(all(e.total == 3 for e in done))
        self.assertIn("encoded in 1.8 s", done[0].result)
        self.assertIn("found 1 'box'", done[1].result)
        self.assertIn("zoomed on 'box'", done[2].result)
        self.assertNotIn("curl", done[1].result)                  # a real run shows what happened, not the request (only a dry run shows the curl line)

    def test_one_encode_one_detect_one_move_and_no_second_pass(self):
        self.run_plan()
        self.assertEqual([p for p, _ in Api.log], ["/vlm/encode", "/vlm/detect", "/view"])
        encode, detect, view = (b for _, b in Api.log)
        self.assertEqual(encode["source"], "view")                         # what the stream shows, not the whole field of view
        self.assertEqual(detect["image_id"], 1)
        self.assertEqual(view["duration"], 2.0)

    def test_the_view_is_centred_on_the_first_detection_and_fits_it(self):
        self.run_plan()
        view = self.views()[0]
        tcx = (TRUTH[0] + TRUTH[2]) / 2 + Api.sloppy[0]                  # the first pass is what is used
        tcy = (TRUTH[1] + TRUTH[3]) / 2 + Api.sloppy[1]
        self.assertAlmostEqual(view["cx"], tcx, delta=2)
        self.assertAlmostEqual(view["cy"], tcy, delta=2)
        w = zm.SRC_W / view["zoom"]
        self.assertGreaterEqual(w, (TRUTH[2] - TRUTH[0]) * zm.PADDING * 0.99)       # the box, with its margin, fits the window

    def test_a_zoomed_stream_is_what_is_encoded_and_the_view_still_lands_on_the_object(self):
        Api.view = (2550.0, 875.0, 3.0)                                   # the stream is zoomed x3 and shows the object
        self.run_plan()
        self.assertEqual(Api.log[0][1]["source"], "view")
        view = self.views()[0]
        self.assertAlmostEqual(view["cx"], (TRUTH[0] + TRUTH[2]) / 2 + Api.sloppy[0], delta=2)     # boxes are in source pixels whatever was encoded
        self.assertAlmostEqual(view["cy"], (TRUTH[1] + TRUTH[3]) / 2 + Api.sloppy[1], delta=2)

    def test_an_object_outside_the_current_view_is_looked_for_in_the_whole_field_of_view_then_zoomed_on(self):
        Api.view = (600.0, 400.0, 3.0)                                    # the stream looks elsewhere
        events = self.run_plan()
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        changed = [e for e in events if type(e).__name__ == "PlanChanged"]
        self.assertEqual(len(changed), 1)
        self.assertEqual((changed[0].index, changed[0].steps), (2, ["look in the whole field of view", "detect 'the box' in the whole view"]))
        started = [e for e in events if isinstance(e, StepStarted)]
        self.assertEqual([e.index for e in started], [1, 2, 3, 4, 5])
        self.assertEqual([e.total for e in started], [3, 3, 5, 5, 5])      # the total grows when the steps are added
        self.assertEqual(started[4].text, "zoom the camera on 'the box'")
        done = [e for e in events if isinstance(e, StepFinished)]
        self.assertIn("looking in the whole field of view", done[1].result)
        self.assertEqual([b["source"] for p, b in Api.log if p == "/vlm/encode"], ["view", "full"])
        views = self.views()
        self.assertEqual(len(views), 1)                                   # one move: straight to the object, no zoom-out first
        self.assertAlmostEqual(views[0]["cx"], (TRUTH[0] + TRUTH[2]) / 2, delta=2)       # (the fake is exact on its second picture)

    def test_an_object_that_is_nowhere_is_reported_after_both_searches_and_the_view_does_not_move(self):
        Api.view = (600.0, 400.0, 3.0)
        Api.hide = True
        events = self.run_plan()
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertEqual(failed[0].index, 4)
        self.assertIn("in the current view or in the whole field of view", failed[0].error)
        self.assertEqual(self.views(), [])

    def test_an_object_in_the_current_view_keeps_the_plan_at_three_steps(self):
        Api.view = (2550.0, 875.0, 3.0)
        events = self.run_plan()
        self.assertFalse([e for e in events if type(e).__name__ == "PlanChanged"])
        self.assertEqual(len([e for e in events if isinstance(e, StepFinished)]), 3)

    def test_nothing_found_anywhere_stops_after_the_two_searches_and_never_moves_the_view(self):
        Api.hide = True
        events = self.run_plan()
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertEqual((failed[0].index, failed[0].error),
                         (4, "no 'box' found, in the current view or in the whole field of view: the view was not moved"))
        self.assertEqual(self.views(), [])
        self.assertEqual([e.index for e in events if isinstance(e, StepStarted)], [1, 2, 3, 4])

    def test_the_camera_being_down_fails_the_first_step_with_the_reason(self):
        link = DryRunLink()
        agent = Agent(Model(), link, Executor(link, Camera("http://127.0.0.1:9")), Limits())
        events = list(agent.handle("zoom on the box"))
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertEqual(failed[0].index, 1)
        self.assertIn("camera API unreachable", failed[0].error)

    def test_a_tool_without_stages_is_still_one_step(self):
        from ducale.registry import TOOLS
        self.assertEqual([n for n, t in TOOLS.items() if t.stages], ["zoom_on", "track", "localize", "orbit_object", "closer", "search"])


class SameGeometryAsTheVisionApi(unittest.TestCase):
    def test_view_and_pick_rules_match(self):
        rnd = random.Random(7)
        for _ in range(300):
            boxes = []
            for _ in range(rnd.randint(1, 4)):
                x0, y0 = rnd.uniform(0, 3500), rnd.uniform(0, 1900)
                boxes.append((x0, y0, x0 + rnd.uniform(1, 900), y0 + rnd.uniform(1, 600)))
            self.assertEqual(zm.enclosing(boxes), va.pick_box(boxes, "all"))
            self.assertEqual(zm.view_for_box(boxes[0], 1.6), va.view_for_box(boxes[0], 1.6))
        for name in ("SRC_W", "SRC_H", "ZOOM_MIN", "ZOOM_MAX"):
            self.assertEqual(getattr(zm, name), getattr(va, name), name)
        self.assertEqual(zm.PADDING, 1.6)                                 # the vision API's default padding


if __name__ == "__main__":
    unittest.main()
