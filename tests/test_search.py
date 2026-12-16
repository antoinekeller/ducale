"""`search the person`: look in the whole field of view, turn right 90 degrees and look again (four views), turn the nose onto the object when it is found, turn back to the
starting heading when it never is. A fake camera sees the object only when the drone's heading is within 50 degrees of the object's bearing."""
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

try:
    import cv2
    import numpy as np
except ImportError:                      # pragma: no cover
    cv2 = None

from ducale import geolocate as g
from ducale.agent import Agent
from ducale.events import PlanChanged, StepFailed, StepFinished, Unsafe
from ducale.executor import Executor
from ducale.link import DryRunLink, State
from ducale.registry import TOOLS
from ducale.safety import Limits

MODEL = g.load_model()
K = MODEL["intrinsics"]["camera_matrix"]


def flying(heading):
    return State(lat=47.0, lon=8.0, alt_amsl=500.0, rel_alt=10.0, heading=heading, armed=True, airborne=True, gps_fix=3, sats=12,
                 battery_pct=90, home_lat=47.0, home_lon=8.0, mode="AUTO.HOLD")


class Model:
    def translate(self, _):
        return "search the person"


def pixel_at_azimuth(az_deg):
    """Where a point on the horizon, az degrees to the right of the nose, appears (cv2.fisheye for the lens, the mount for the tilt)."""
    d = np.array([math.cos(math.radians(az_deg)), math.sin(math.radians(az_deg)), 0.0])          # drone frame: forward, right, down
    cam = np.array(g.camera_to_body(MODEL["mount"])).T @ d
    D = np.array(MODEL["intrinsics"]["dist_coeffs"], np.float64).reshape(4, 1)
    px, _ = cv2.fisheye.projectPoints(cam.reshape(1, 1, 3), np.zeros(3), np.zeros(3), np.array(K), D)
    return float(px[0, 0, 0]), float(px[0, 0, 1])


class HeadingCamera:
    """Sees the object (at a fixed compass bearing) when it is within `half_fov` of the drone's heading; the box is where it would appear."""
    is_dry_run = False
    last_curl = "curl ..."

    def __init__(self, link, bearing, half_fov=50.0):
        self.link, self.bearing, self.half_fov, self.sources, self.looked_at = link, bearing, half_fov, [], []

    def encode(self, source="full"):
        self.sources.append(source)
        return {"image_id": len(self.sources), "timings_s": {"encode": 1.0}}

    def detect(self, target, image_id):
        self.looked_at.append(round(self.link.s.heading))
        rel = None if self.bearing is None else (self.bearing - self.link.s.heading + 180.0) % 360.0 - 180.0
        if rel is None or abs(rel) > self.half_fov:
            return {"target": target.replace("the ", ""), "found": 0, "boxes": []}
        u, v = pixel_at_azimuth(rel)
        return {"target": target.replace("the ", ""), "found": 1, "boxes": [{"x0": u - 60, "y0": v - 150, "x1": u + 60, "y1": v + 150}]}


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class Search(unittest.TestCase):
    def run_plan(self, bearing, heading=0.0, manual=False, confirm=None, **state):
        link = DryRunLink(flying(heading), echo=False)
        for k, v in state.items():
            setattr(link.s, k, v)
        cam = HeadingCamera(link, bearing)
        agent = Agent(Model(), link, Executor(link, cam), Limits())
        agent.manual, agent.confirm = manual, confirm
        return link, cam, list(agent.handle("x"))

    def turns(self, link):
        return [m for m in link.sent if "DO_REPOSITION" in m]

    def test_an_object_in_front_is_found_at_once_and_the_nose_is_turned_onto_it(self):
        link, cam, events = self.run_plan(bearing=10.0)
        self.assertFalse([e for e in events if isinstance(e, (StepFailed, Unsafe))])
        done = [e.result for e in events if isinstance(e, StepFinished)]
        self.assertEqual(len(done), 3)                                              # encode, detect, turn to face it
        self.assertIn("found 1 'person'", done[1])
        self.assertIn("view 1 of 4", done[1])
        self.assertIn("turning to face it", done[1])
        self.assertEqual([e.steps for e in events if isinstance(e, PlanChanged)], [["turn right 10° to face 'person'"]])
        self.assertEqual(len(self.turns(link)), 1)                                  # the only turn is the alignment
        self.assertAlmostEqual(link.s.heading, 10.0, delta=0.5)                     # the nose is on the object
        self.assertIn("facing 'person'", done[2])
        self.assertEqual(cam.sources, ["full"])                                     # the whole field of view, never the crop

    def test_an_object_behind_is_found_after_turning_right_and_the_nose_ends_on_it(self):
        link, cam, events = self.run_plan(bearing=200.0)                            # starts facing north; it is behind, a little to the left
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        self.assertEqual(cam.looked_at, [0, 90, 180])                               # looked at 0, then 90 and 180 degrees to the right
        self.assertEqual(len(self.turns(link)), 3)                                  # two turns to look, one to face it
        self.assertAlmostEqual(link.s.heading, 200.0, delta=0.5)                    # on the object's bearing, not just where it was seen
        done = [e.result for e in events if isinstance(e, StepFinished)]
        self.assertEqual(len(done), 9)                                              # encode, detect, (turn, encode, detect) twice, turn to face it
        self.assertIn("view 3 of 4", done[-2])
        self.assertRegex(done[-2], r"found 1 'person' 20° to the right of the nose, heading 180°")
        added = [e.steps for e in events if isinstance(e, PlanChanged)]
        self.assertEqual(added[0], ["turn right 90°", "grab and encode the whole field of view", "detect 'the person' in it"])
        self.assertEqual(added[-1], ["turn right 20° to face 'person'"])
        self.assertEqual(len(added), 3)

    def test_an_object_to_the_left_is_faced_by_turning_left(self):
        link, cam, events = self.run_plan(bearing=330.0, heading=359.0)             # 29 degrees to the left of the nose
        done = [e.result for e in events if isinstance(e, StepFinished)]
        self.assertIn("found 1 'person' 29° to the left of the nose", done[-2])
        self.assertEqual([e.steps for e in events if isinstance(e, PlanChanged)], [["turn left 29° to face 'person'"]])
        self.assertAlmostEqual(link.s.heading, 330.0, delta=0.5)

    def test_the_last_view_is_looked_at_before_giving_up_and_a_find_there_stops_it(self):
        link, cam, events = self.run_plan(bearing=270.0)
        self.assertEqual(cam.looked_at, [0, 90, 180, 270])
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        self.assertAlmostEqual(link.s.heading, 270.0, delta=0.5)                    # no turn back: it found it, and it was already facing it

    def test_never_found_it_turns_back_to_the_starting_heading_and_the_plan_stops(self):
        for start in (0.0, 120.0, 300.0):
            link, cam, events = self.run_plan(bearing=None, heading=start)
            self.assertEqual(cam.looked_at, [round((start + k * 90) % 360) for k in range(4)], start)
            failed = [e for e in events if isinstance(e, StepFailed)]
            self.assertEqual(len(failed), 1)
            self.assertIn("was not found in the whole circle", failed[0].error)
            self.assertIn("turned back to the starting heading", failed[0].error)
            self.assertAlmostEqual(link.s.heading, start, delta=0.5)                # where it started
            self.assertEqual(len(self.turns(link)), 4)                              # three turns to look, one to come back
            texts = [e.text for e in events if type(e).__name__ == "StepStarted"]
            self.assertEqual(texts[-1], "turn back to the starting heading")
            self.assertEqual(len(texts), 2 + 3 * 3 + 1)                             # 2 first, 3 x (turn, encode, detect), the turn back

    def test_the_drone_never_moves_from_its_place(self):
        link, cam, events = self.run_plan(bearing=None)
        self.assertEqual((link.s.lat, link.s.lon, link.s.alt_amsl), (47.0, 8.0, 500.0))
        for m in self.turns(link):
            self.assertIn("lat=47.0000000 lon=8.0000000 alt_amsl=500.00", m)       # every turn is a reposition on the spot

    def test_it_needs_a_flying_drone_asks_in_manual_mode_and_stops_a_tracking(self):
        link, cam, events = self.run_plan(bearing=10.0, airborne=False, rel_alt=0.0)
        self.assertEqual(type(events[-1]).__name__, "Unsafe")
        asked = []
        link, cam, events = self.run_plan(bearing=10.0, manual=True, confirm=lambda: asked.append(1) or False)
        self.assertEqual(asked, [1])
        self.assertEqual(cam.sources, [])                                           # declined: nothing happened
        t = TOOLS["search"]
        self.assertTrue(t.needs_vehicle and t.needs_camera and t.needs_airborne and t.needs_confirmation)
        from ducale.tools.camera import _search_run
        link = DryRunLink(flying(0.0), echo=False)
        ex = Executor(link, HeadingCamera(link, 10.0))
        stopped = []
        ex.stop_tracking = lambda reason="": stopped.append(reason)
        _search_run(ex, "the person")
        self.assertEqual(stopped, ["searching"])

    def test_the_azimuth_of_a_pixel_is_the_angle_to_the_right_of_the_nose(self):
        for az in (-40.0, -10.0, 0.0, 15.0, 45.0):
            self.assertAlmostEqual(g.azimuth_of(pixel_at_azimuth(az), MODEL), az, places=3)


if __name__ == "__main__":
    unittest.main()
