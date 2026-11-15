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
from ducale.errors import CameraError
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
            cx, cy, z = (1920.0, 1080.0, 1.0) if src == "full" else (src["cx"], src["cy"], src["zoom"])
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
        Api.log, Api.fail, Api.hide, Api.rects = [], set(), False, {}

    def run_plan(self):
        link = DryRunLink()
        return list(Agent(Model(), link, Executor(link, self.cam), Limits()).handle("zoom on the box"))

    def views(self):
        return [b for p, b in Api.log if p == "/view"]

    def test_the_plan_has_six_steps_and_each_one_reports(self):
        events = self.run_plan()
        plan = next(e for e in events if type(e).__name__ == "Plan")
        self.assertEqual(plan.steps, ["grab and encode the camera image", "detect 'the box' in it", "move the camera to a wider view",
                                      "encode the closer view", "detect 'the box' again in the closer view",
                                      "zoom the camera on 'the box'"])
        done = [e for e in events if isinstance(e, StepFinished)]
        self.assertEqual([e.index for e in done], [1, 2, 3, 4, 5, 6])
        self.assertTrue(all(e.total == 6 for e in done))
        self.assertIn("encoded in 1.8 s", done[0].result)
        self.assertIn("found 1 'box'", done[1].result)
        self.assertIn("position refined", done[4].result)
        self.assertIn("zoomed on 'box'", done[5].result)
        self.assertIn("$ curl -X POST", done[1].result)

    def test_the_final_view_is_centred_on_the_true_object_not_the_sloppy_first_box(self):
        self.run_plan()
        coarse, final = self.views()
        tcx, tcy = (TRUTH[0] + TRUTH[2]) / 2, (TRUTH[1] + TRUTH[3]) / 2
        self.assertAlmostEqual(final["cx"], tcx, delta=2)
        self.assertAlmostEqual(final["cy"], tcy, delta=2)
        self.assertLess(coarse["zoom"], final["zoom"])                     # the first move goes to a wider window
        self.assertGreater(coarse["duration"], 1.8 + 1.2 + zm.REFINE_OVERHEAD)   # and outlasts the second pass
        self.assertEqual(final["duration"], 2.0)
        encodes = [b for p, b in Api.log if p == "/vlm/encode"]
        self.assertEqual(encodes[0]["source"], "full")
        self.assertEqual(set(encodes[1]["source"]), {"cx", "cy", "zoom"})    # the closer view is a window of the source
        self.assertEqual([b["image_id"] for p, b in Api.log if p == "/vlm/detect"], [1, 2])

    def test_nothing_found_stops_after_step_two_and_never_moves_the_view(self):
        Api.hide = True
        events = self.run_plan()
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertEqual((failed[0].index, failed[0].error), (2, "no 'box' found: the view was not moved"))
        self.assertEqual(self.views(), [])
        self.assertEqual([e.index for e in events if isinstance(e, StepStarted)], [1, 2])

    def test_a_vlm_failure_in_the_closer_view_keeps_the_first_box_and_still_zooms(self):
        Api.fail = {"detect2"}
        events = self.run_plan()
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        done = [e for e in events if isinstance(e, StepFinished)]
        self.assertIn("skipped, the first position is kept", done[4].result)
        tcx = (TRUTH[0] + TRUTH[2]) / 2
        self.assertAlmostEqual(self.views()[-1]["cx"], tcx + Api.sloppy[0], delta=2)

    def test_the_closer_view_failing_to_encode_also_keeps_the_first_box(self):
        orig = Api.do_POST

        def post(handler):
            if handler.path == "/vlm/encode" and any(p == "/vlm/encode" for p, _ in Api.log):
                handler.rfile.read(int(handler.headers.get("Content-Length") or 0))
                return handler._send(502, {"error": "vlm gone"})
            return orig(handler)
        Api.do_POST = post
        try:
            events = self.run_plan()
        finally:
            Api.do_POST = orig
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        done = [e for e in events if isinstance(e, StepFinished)]
        self.assertIn("skipped", done[3].result)
        self.assertEqual(done[4].result, "skipped")
        self.assertEqual(len(self.views()), 2)

    def test_the_camera_being_down_fails_the_first_step_with_the_reason(self):
        link = DryRunLink()
        agent = Agent(Model(), link, Executor(link, Camera("http://127.0.0.1:9")), Limits())
        events = list(agent.handle("zoom on the box"))
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertEqual(failed[0].index, 1)
        self.assertIn("camera API unreachable", failed[0].error)

    def test_a_tool_without_stages_is_still_one_step(self):
        from ducale.registry import TOOLS
        self.assertEqual([n for n, t in TOOLS.items() if t.stages], ["zoom_on"])


class SameGeometryAsTheVisionApi(unittest.TestCase):
    def test_view_pick_refine_and_timing_rules_match(self):
        rnd = random.Random(7)
        for _ in range(300):
            boxes = []
            for _ in range(rnd.randint(1, 4)):
                x0, y0 = rnd.uniform(0, 3500), rnd.uniform(0, 1900)
                boxes.append((x0, y0, x0 + rnd.uniform(1, 900), y0 + rnd.uniform(1, 600)))
            self.assertEqual(zm.enclosing(boxes), va.pick_box(boxes, "all"))
            box = boxes[0]
            self.assertEqual(zm.view_for_box(box, 1.6), va.view_for_box(box, 1.6))
            self.assertEqual(zm.wide_view_for_box(box),
                             va.view_for_box(box, max(1.6 * 1.8, va.REFINE_CONTEXT)))
            second = [(b[0] + rnd.uniform(-50, 50), b[1] + rnd.uniform(-50, 50), b[2], b[3]) for b in boxes]
            self.assertEqual(zm.refine_choice(box, second), va.refine_choice(box, second, "all"))
            t = {"encode": rnd.uniform(0.5, 4), "detect": rnd.uniform(0.2, 3)}
            self.assertEqual(zm.coarse_move_duration(t, 2.0), va.coarse_move_duration(t, 2.0))
        for name in ("SRC_W", "SRC_H", "ZOOM_MIN", "ZOOM_MAX", "REFINE_CONTEXT", "REFINE_OVERHEAD", "COARSE_MARGIN"):
            self.assertEqual(getattr(zm, name), getattr(va, name), name)


if __name__ == "__main__":
    unittest.main()
