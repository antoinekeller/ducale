"""Tracking (ducale/tracking.py, the `track` and `stop_track` tools): a fake camera API shows a textured object moving across a textured
scene; the plan encodes, detects (on the picture of the moment the request was sent, so the box is stale when the VLM answers), zooms,
then follows; the crop (POST /view) must go after the object."""
import io
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

try:
    import cv2
    import numpy as np
except ImportError:                      # pragma: no cover
    cv2 = None

from ducale import tracking as tr
from ducale.agent import Agent
from ducale.camera import Camera
from ducale.events import StepFailed, StepFinished
from ducale.executor import Executor
from ducale.link import DryRunLink
from ducale.safety import Limits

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
class Tracking(unittest.TestCase):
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
        Api.scene, Api.log, Api.encode_seconds, Api.only_full = Scene(), [], 1.0, False
        self.events = []
        link = DryRunLink()
        self.ex = Executor(link, self.cam)
        self.ex.on_track = self.events.append
        self.agent = Agent(Model(), link, self.ex, Limits())
        self.addCleanup(self.ex.stop_tracking, "test over")

    def run_line(self, line):
        return list(self.agent.handle(line))

    def views(self):
        return [(t, b) for t, p, b in Api.log if p == "/view"]

    def test_the_plan_has_three_steps_the_last_one_starts_following_and_zooms(self):
        events = self.run_line("track")
        plan = next(e for e in events if type(e).__name__ == "Plan")
        self.assertEqual(plan.steps, ["grab and encode the current view", "detect 'the square' in it", "start tracking 'the square' and zoom on it"])
        done = [e for e in events if isinstance(e, StepFinished)]
        self.assertEqual(len(done), 3)
        self.assertIn("found 1 'square'", done[1].result)
        self.assertIn("following 'square' with", done[2].result)
        self.assertIn("caught up on", done[2].result)
        self.assertIsNotNone(self.ex.tracking)
        self.assertEqual([e["kind"] for e in self.events], ["started"])

    def test_the_crop_goes_after_the_object_even_though_the_box_was_stale_when_the_vlm_answered(self):
        self.run_line("track")
        zoomed = self.views()[0][1]
        stale_x = (Api.seen_at[0] + OBJ / 2) * SCALE
        self.assertEqual(zoomed["duration"], 2.0)                          # the tracker's first move is the zoom (a slow animation)
        self.assertGreater(zoomed["zoom"], 1.0)
        self.assertGreater(zoomed["cx"], stale_x + 200)                    # on where the object is by now (caught up), not on where the VLM saw it
        time.sleep(3.0)                                                   # the object keeps moving at 360 source px per second
        now_x = (Api.scene.x() + OBJ / 2) * SCALE
        posts = self.views()
        last_t, last = posts[-1]
        self.assertGreater(len(posts), 3)                                 # the crop was steered again and again
        self.assertGreater(last["cx"], zoomed["cx"] + 600)                # it moved with the object, far from the stale box
        self.assertAlmostEqual(last["cx"], now_x, delta=500)              # and is near the object now (a lag of a second at most)
        self.assertTrue(all(b["zoom"] == zoomed["zoom"] for _, b in posts[1:]))      # the zoom does not change while following
        self.assertIsNotNone(self.ex.tracking)

    def test_catching_up_matters(self):
        """Without the catch-up the tracker would start on the stale box, where there is only background by now (the object moved 120 px
        during the 1 s encode, more than its own width)."""
        self.run_line("track")
        self.assertGreater(Api.scene.x() - Api.seen_at[0], OBJ)           # it really moved further than its width
        self.assertLess(self.ex.tracking.lost, tr.LOST_AFTER)             # (one miss in passing is not a loss; with a stale start every frame misses)

    def test_untrack_stops_following_and_the_crop_stops_moving(self):
        self.run_line("track")
        time.sleep(1.0)
        events = self.run_line("stop")
        done = [e for e in events if isinstance(e, StepFinished)]
        self.assertIn("stopped tracking 'square'", done[0].result)
        self.assertIsNone(self.ex.tracking)
        n = len(self.views())
        time.sleep(1.0)
        self.assertEqual(len(self.views()), n)                            # nothing moves the crop any more
        self.assertIn("stopped", [e["kind"] for e in self.events])
        again = self.run_line("stop")
        self.assertIn("was not tracking anything", [e for e in again if isinstance(e, StepFinished)][0].result)

    def test_another_camera_command_lets_go_of_the_object(self):
        self.run_line("track")
        self.assertIsNotNone(self.ex.tracking)
        self.run_line("zoom")
        self.assertIsNone(self.ex.tracking)
        self.assertIn("stopped", [e["kind"] for e in self.events])

    def test_an_object_that_disappears_is_reported_lost_and_the_tracker_ends(self):
        self.run_line("track")
        Api.scene.visible = False
        end = time.time() + 15
        while time.time() < end and "lost" not in [e["kind"] for e in self.events]:
            time.sleep(0.2)
        self.assertIn("lost", [e["kind"] for e in self.events])
        self.assertIsNone(self.ex.tracking)
        n = len(self.views())
        time.sleep(0.8)
        self.assertEqual(len(self.views()), n)                            # the camera stays where it is

    def test_an_object_outside_the_current_view_is_found_in_the_whole_view_and_followed(self):
        Api.only_full = True
        events = self.run_line("track")
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        self.assertEqual([e.steps for e in events if type(e).__name__ == "PlanChanged"],
                         [["look in the whole field of view", "detect 'the square' in the whole view"]])
        self.assertEqual([b["source"] for _, p, b in Api.log if p == "/vlm/encode"], ["view", "full"])
        done = [e for e in events if isinstance(e, StepFinished)]
        self.assertEqual(len(done), 5)
        self.assertIn("following 'square' with", done[4].result)
        time.sleep(1.5)
        self.assertGreater(len(self.views()), 3)                          # and the crop is steered after it
        self.assertGreater(self.views()[-1][1]["cx"], self.views()[0][1]["cx"])
        self.assertLess(self.ex.tracking.lost, tr.LOST_AFTER)

    def test_nothing_found_stops_the_plan_and_the_recorder(self):
        Api.scene.visible = False
        events = self.run_line("track")
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertEqual(failed[0].index, 4)                              # after the search in the current view and the one in the whole view
        self.assertIsNone(self.ex.recorder)
        self.assertEqual(self.views(), [])

    def test_the_camera_being_down_fails_the_first_step_and_leaves_nothing_running(self):
        link = DryRunLink()
        ex = Executor(link, Camera("http://127.0.0.1:9"))
        events = list(Agent(Model(), link, ex, Limits()).handle("track"))
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertEqual(failed[0].index, 1)
        self.assertIn("unreachable", failed[0].error)
        time.sleep(0.5)
        ex.stop_tracking("test over")

    def test_dry_run_shows_the_three_steps_and_runs_nothing(self):
        from ducale.camera import DryRunCamera
        link = DryRunLink()
        link.echo = False
        ex = Executor(link, DryRunCamera())
        events = list(Agent(Model(), link, ex, Limits()).handle("track"))
        done = [e for e in events if isinstance(e, StepFinished)]
        self.assertEqual(len(done), 3)
        self.assertIn("dry run, not sent", done[2].result)
        self.assertIsNone(ex.tracking)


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

    def test_the_recorder_stops_by_itself_keeps_a_window_and_is_rate_limited(self):
        class Cam:
            n = 0

            def snapshot(self):
                Cam.n += 1
                return b"x%d" % Cam.n
        rec = tr.Recorder(Cam(), window=0.4, ttl=0.9, min_period=0.05).start()
        time.sleep(1.4)
        self.assertFalse(rec.alive())                                     # nobody adopted it: it ended on its own
        self.assertLessEqual(Cam.n, 22)                                   # about 20 a second, not as fast as the camera API answers
        frames = rec.since(0)
        self.assertLessEqual(len(frames), 10)                             # the last 0.4 s only (frames are kept until the next one arrives)
        self.assertGreater(frames[0][1], time.time() - 1.4)               # old pictures were dropped
        self.assertEqual([f[0] for f in frames], list(range(frames[0][0], rec.seq + 1)))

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
