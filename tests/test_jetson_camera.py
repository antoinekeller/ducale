"""The camera and the VLM on the real Jetson (opt-in): zoom levels, and the rule "find it and zoom on it; if it is not
there, nothing moves". No MAVLink and no flight, so it is safe with the drone on the bench. It moves the camera view and
puts it back afterwards (even when a check fails). See docs/testing.md.

    make test-jetson URL=http://192.168.55.1:8080
    DUCALE_JETSON_URL=http://192.168.55.1:8080 [DUCALE_ABSENT_TARGET="the zebra"] [DUCALE_PRESENT_TARGET="the chair"] \
        python3 -m unittest tests.test_jetson_camera -v

DUCALE_ABSENT_TARGET: something that is certainly not in the camera's view (default "the zebra"); if the VLM sees one anyway
the test fails for that reason. DUCALE_PRESENT_TARGET: something that is in view; without it that check is skipped.
"""
import math
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale.agent import Agent
from ducale.camera import Camera
from ducale.errors import CameraError
from ducale.events import StepFailed, StepFinished
from ducale.executor import Executor
from ducale.link import NoLink
from ducale.safety import Limits

URL = os.environ.get("DUCALE_JETSON_URL")
ABSENT = os.environ.get("DUCALE_ABSENT_TARGET", "the zebra")
PRESENT = os.environ.get("DUCALE_PRESENT_TARGET")


class Model:
    def translate(self, text):
        return {"zoom 4": "zoom 4", "zoom out": "zoom 1", "find the absent one": f"zoomon {ABSENT}",
                "find the present one": f"zoomon {PRESENT}"}[text]


@unittest.skipUnless(URL, "opt-in: connect the Jetson, then `make test-jetson URL=http://192.168.55.1:8080`")
class JetsonCamera(unittest.TestCase):
    def setUp(self):
        self.cam = Camera(URL)
        try:
            self.saved = self.cam.view()
        except CameraError as e:
            self.skipTest(f"the camera API is not reachable: {e}")
        link = NoLink()
        self.agent = Agent(Model(), link, Executor(link, self.cam), Limits())

    def tearDown(self):
        saved = getattr(self, "saved", None)
        if saved:
            self.cam.set_view(saved["cx"], saved["cy"], saved["zoom"])

    def run_line(self, line):
        return list(self.agent.handle(line))

    def need_vlm(self):
        h = self.cam.health()
        if h.get("vlm", {}).get("state") != "ready":
            self.skipTest(f"the VLM is not ready: {h.get('vlm')}")

    def test_zoom_levels_follow_the_request(self):
        self.assertIsInstance(self.run_line("zoom 4")[-1], StepFinished)
        self.assertAlmostEqual(self.cam.view()["zoom"], 4, delta=0.1)
        self.assertIsInstance(self.run_line("zoom out")[-1], StepFinished)
        self.assertAlmostEqual(self.cam.view()["zoom"], 1, delta=0.1)

    def test_a_target_that_is_not_there_leaves_the_view_alone(self):
        self.need_vlm()
        before = self.cam.view()
        last = self.run_line("find the absent one")[-1]
        self.assertIsInstance(last, StepFailed, f"{ABSENT!r} was found: pick a target that is not in view")
        self.assertIn("404", last.error)
        after = self.cam.view()
        self.assertAlmostEqual(after["cx"], before["cx"], delta=1)
        self.assertAlmostEqual(after["cy"], before["cy"], delta=1)
        self.assertAlmostEqual(after["zoom"], before["zoom"], delta=0.01)

    @unittest.skipUnless(PRESENT, "set DUCALE_PRESENT_TARGET to something in view, e.g. 'the chair'")
    def test_a_target_that_is_there_is_zoomed_on(self):
        self.need_vlm()
        self.cam.set_view(1920, 1080, 1)                     # start from the whole field of view
        before = self.cam.view()
        last = self.run_line("find the present one")[-1]
        self.assertIsInstance(last, StepFinished, getattr(last, "error", ""))
        after = self.cam.view()
        moved = math.hypot(after["cx"] - before["cx"], after["cy"] - before["cy"])
        self.assertTrue(after["zoom"] > before["zoom"] + 0.05 or moved > 20, f"the view did not move: {before} -> {after}")


if __name__ == "__main__":
    unittest.main()
