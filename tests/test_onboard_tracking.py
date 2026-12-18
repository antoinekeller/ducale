"""The tracker that runs inside the video service (ducale.onboard.tracker.OnboardTracker) and ducale's handles on it (RemoteFollower, RemoteRecorder)."""
import os
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import cv2
    import numpy as np
    import test_tracking as tt
except ImportError:                      # pragma: no cover
    cv2 = None

from ducale.devices import camera as cam_mod
from ducale.onboard import tracker as tr
from ducale.agent import Agent
from ducale.devices.camera import Camera
from ducale.errors import CameraError
from ducale.executor import Executor
from ducale.devices.link import DryRunLink
from ducale.safety import Limits


class Feeder:
    """The pipeline's tracker branch: pushes the scene's grey picture to the tracker at 20 a second, while the valve is open."""

    def __init__(self, tracker_ref, scene):
        self.tracker_ref, self.scene, self.valve, self._stop = tracker_ref, scene, False, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def open_valve(self, open_):
        self.valve = open_

    def _run(self):
        while not self._stop.wait(0.05):
            if self.valve and self.tracker_ref():
                img = cv2.imdecode(np.frombuffer(self.scene.jpeg(), np.uint8), cv2.IMREAD_GRAYSCALE)
                self.tracker_ref().push(img)

    def close(self):
        self._stop.set()


class InProcessCamera(Camera):
    """The camera API of the test scene, with /track answered by an OnboardTracker in this process (as the video service does)."""

    def __init__(self, base, tracker):
        super().__init__(base)
        self.tracker = tracker

    def track_prepare(self):
        return self.tracker.prepare()

    def track_start(self, target, box, age_s, zoom, view, zoom_s=None):
        return self.tracker.start(target, box, age_s, zoom, view, zoom_s)

    def track_stop(self, reason="stopped"):
        return {"target": self.tracker.stop(reason)}

    def track_status(self, since=0):
        return self.tracker.status(since)


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class Onboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), tt.Api)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        tt.Api.scene, tt.Api.log, tt.Api.encode_seconds, tt.Api.only_full = tt.Scene(), [], 1.0, False
        self.views = []                                              # what the tracker asked of the crop
        self.feeder = Feeder(lambda: self.tracker, tt.Api.scene)
        self.tracker = tr.OnboardTracker(self.feeder.open_valve, lambda cx, cy, z, d: self.views.append((cx, cy, z, d)))
        self.addCleanup(self.feeder.close)
        self.addCleanup(self.tracker.stop, "test over")
        self.events = []
        link = DryRunLink()
        self.ex = Executor(link, InProcessCamera(self.base, self.tracker))
        self.ex.on_track = self.events.append
        self.agent = Agent(tt.Model(), link, self.ex, Limits())
        self.addCleanup(self.ex.stop_tracking, "test over")

    def test_the_valve_is_open_only_while_a_tracking_is_prepared_or_running(self):
        self.assertFalse(self.feeder.valve)
        self.tracker.prepare()
        self.assertTrue(self.feeder.valve)
        self.tracker.stop()
        self.assertFalse(self.feeder.valve)

    def test_track_plan_runs_in_the_video_service_and_the_crop_follows_the_object(self):
        events = list(self.agent.handle("track"))
        done = [e for e in events if type(e).__name__ == "StepFinished"]
        self.assertEqual(len(done), 3)
        self.assertIn("on the camera's own frames", done[2].result)
        self.assertIn("caught up on", done[2].result)
        self.assertEqual([e["kind"] for e in self.events], ["started"])
        self.assertIsInstance(self.ex.tracking, cam_mod.RemoteFollower)
        self.assertEqual((self.views[0][2] > 1.0, self.views[0][3]), (True, 2.0))     # the tracker's first move is the zoom on the object, over 2 s
        n = len(self.views)
        time.sleep(2.0)
        self.assertGreater(len(self.views), n + 3)                  # the crop was steered again and again, from the service's own thread
        self.assertGreater(self.views[-1][0], self.views[0][0] + 400)
        st = self.tracker.status()
        self.assertTrue(st["active"])
        self.assertLess(st["lost"], tr.LOST_AFTER)

    def test_untrack_ends_it_and_closes_the_valve(self):
        list(self.agent.handle("track"))
        self.assertEqual(self.ex.stop_tracking("test"), "square")
        self.assertFalse(self.tracker.status()["active"])
        self.assertFalse(self.feeder.valve)
        self.assertEqual(self.events[-1]["kind"], "stopped")
        n = len(self.views)
        time.sleep(0.6)
        self.assertEqual(len(self.views), n)                        # nothing steers the crop any more

    def test_the_object_vanishing_is_reported_to_ducale(self):
        list(self.agent.handle("track"))
        tt.Api.scene.visible = False
        end = time.time() + 8
        while time.time() < end and not any(e["kind"] == "lost" for e in self.events):
            time.sleep(0.1)
        self.assertIn("lost", [e["kind"] for e in self.events])
        self.assertIsNone(self.ex.tracking)
        self.assertFalse(self.feeder.valve)

    def test_a_video_service_without_track_fails_the_plan_and_says_to_redeploy(self):
        class OldCamera(Camera):
            def track_prepare(self):
                raise CameraError("HTTP 404 from /track/prepare")
        ex = Executor(DryRunLink(), OldCamera(self.base))
        events = list(Agent(tt.Model(), ex.link, ex, Limits()).handle("track"))
        failed = [e for e in events if type(e).__name__ == "StepFailed"]
        self.assertEqual(failed[0].index, 1)
        self.assertIn("redeploy", failed[0].error)
        self.assertIsNone(ex.tracking)

    def test_another_camera_command_lets_go_of_the_object(self):
        list(self.agent.handle("track"))
        self.assertIsNotNone(self.ex.tracking)
        list(self.agent.handle("zoom"))
        self.assertIsNone(self.ex.tracking)
        self.assertIn("stopped", [e["kind"] for e in self.events])

    def test_an_object_outside_the_current_view_is_found_in_the_whole_view_and_followed(self):
        tt.Api.only_full = True
        events = list(self.agent.handle("track"))
        self.assertFalse([e for e in events if type(e).__name__ == "StepFailed"])
        self.assertEqual([e.steps for e in events if type(e).__name__ == "PlanChanged"],
                         [["look in the whole field of view", "detect 'the square' in the whole view"]])
        self.assertEqual([b["source"] for _, p, b in tt.Api.log if p == "/vlm/encode"], ["view", "full"])
        done = [e for e in events if type(e).__name__ == "StepFinished"]
        self.assertEqual(len(done), 5)
        self.assertIn("following 'square' with", done[4].result)
        time.sleep(1.5)
        self.assertGreater(len(self.views), 3)                      # and the crop is steered after it

    def test_nothing_found_stops_the_plan_and_the_valve(self):
        tt.Api.scene.visible = False
        events = list(self.agent.handle("track"))
        failed = [e for e in events if type(e).__name__ == "StepFailed"]
        self.assertEqual(failed[0].index, 4)                        # after the search in the current view and the one in the whole view
        self.assertIsNone(self.ex.recorder)
        self.assertFalse(self.feeder.valve)
        self.assertEqual(self.views, [])

    def test_the_camera_being_down_fails_the_first_step_and_leaves_nothing_running(self):
        link = DryRunLink()
        ex = Executor(link, Camera("http://127.0.0.1:9"))
        events = list(Agent(tt.Model(), link, ex, Limits()).handle("track"))
        failed = [e for e in events if type(e).__name__ == "StepFailed"]
        self.assertEqual(failed[0].index, 1)
        self.assertIn("unreachable", failed[0].error)
        self.assertIsNone(ex.tracking)

    def test_dry_run_shows_the_three_steps_and_runs_nothing(self):
        from ducale.devices.camera import DryRunCamera
        link = DryRunLink()
        link.echo = False
        ex = Executor(link, DryRunCamera())
        events = list(Agent(tt.Model(), link, ex, Limits()).handle("track"))
        done = [e for e in events if type(e).__name__ == "StepFinished"]
        self.assertEqual(len(done), 3)
        self.assertIn("dry run, not sent", done[2].result)
        self.assertIsNone(ex.tracking)

    def test_a_real_error_from_prepare_stops_the_plan_at_once(self):
        class NoCv(Camera):
            def track_prepare(self):
                raise CameraError("HTTP 503 from /track/prepare: no OpenCV")
        ex = Executor(DryRunLink(), NoCv(self.base))
        events = list(Agent(tt.Model(), ex.link, ex, Limits()).handle("track"))
        self.assertTrue(any(type(e).__name__ == "StepFailed" for e in events))
        self.assertIsNone(ex.tracking)


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class Ring(unittest.TestCase):
    def test_a_ring_keeps_a_window_and_times_out_when_nobody_takes_it(self):
        stopped = []
        t = [100.0]
        ring = tr.FrameRing(window=1.0, ttl=5.0, on_stop=lambda: stopped.append(1), clock=lambda: t[0])
        for i in range(30):
            t[0] += 0.1
            ring.push(i)
        self.assertLessEqual(len(ring.since(0)), 11)
        self.assertEqual([f[2] for f in ring.since(0)][-1], 29)
        t[0] += 6
        ring.tick()
        self.assertTrue(ring.stopped)
        self.assertEqual(stopped, [1])
        ring.stop()
        self.assertEqual(stopped, [1])                              # once

    def test_an_adopted_ring_stays_but_a_stalled_camera_ends_it(self):
        t = [0.0]
        ring = tr.FrameRing(ttl=5.0, clock=lambda: t[0])
        ring.adopted = True
        ring.push(1)
        t[0] += 10
        ring.tick()
        self.assertFalse(ring.stopped)
        self.assertFalse(ring.alive())
        self.assertIn("stopped giving", ring.error)

    def test_decode_takes_a_grey_picture_as_it_is(self):
        img = tr.decode(np.zeros((10, 20), np.uint8))
        self.assertEqual(img.shape, (10, 20, 3))


if __name__ == "__main__":
    unittest.main()
