"""`closer the man` (closer): encode the view, find the object, compute its position, then fly half way to it (half the distance, half the height, facing it).
The camera model is stubbed (no OpenCV needed): the geometry of the pixel is tested in test_geolocate.py, here the decision and the flight."""
import math
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ducale import geolocate
from ducale.agent import Agent
from ducale.events import StepFailed, StepFinished, Unsafe
from ducale.executor import Executor
from ducale.geometry import ne_between, offset_latlon
from ducale.link import DryRunLink, State
from ducale.safety import Limits
from ducale.tools.flight import CLOSER_MIN_HEIGHT, CLOSER_MIN_STANDOFF, closer_target


class Camera:
    is_dry_run = False
    last_curl = ""

    def __init__(self, found=True):
        self.found = found

    def encode(self, source="full"):
        return {"image_id": 1, "timings_s": {"encode": 1.0}}

    def detect(self, target, image_id):
        boxes = [{"x0": 0, "y0": 0, "x1": 10, "y1": 10}] if self.found else []
        return {"target": target.replace("the ", ""), "found": len(boxes), "boxes": boxes}


class Model:
    def translate(self, _):
        return "closer the man"


class CloserTarget(unittest.TestCase):
    def test_half_the_distance_and_half_the_height(self):
        self.assertEqual(closer_target(30, 0, 20), (15.0, 0.0, 10.0, 30.0, 15.0))
        n, e, h, d, d2 = closer_target(40, 30, 40)
        self.assertEqual((n, e, h, d, d2), (20.0, 15.0, 20.0, 50.0, 25.0))

    def test_never_lower_than_the_minimum_height_and_never_up(self):
        self.assertEqual(closer_target(30, 0, 8)[2], CLOSER_MIN_HEIGHT)          # 8 m -> 4 would be lower than 5: 5
        self.assertEqual(closer_target(30, 0, 3)[2], 3)                          # already lower: keeps its height, does not climb
        self.assertEqual(closer_target(30, 0, 12)[2], 6)

    def test_never_nearer_than_the_standoff(self):
        self.assertEqual(closer_target(5, 0, 20)[4], CLOSER_MIN_STANDOFF)        # 5 m / 2 = 2.5: stops at 3 m
        self.assertEqual(closer_target(2, 0, 20)[:2], (0.0, 0.0))                # already nearer: no sideways move at all


class Closer(unittest.TestCase):
    def run_plan(self, north, east, height=20.0, found=True):
        s = State(lat=47.0, lon=8.0, alt_amsl=500.0 + height, rel_alt=height, heading=200.0, armed=True, airborne=True, gps_fix=3, sats=12,
                  home_lat=47.0, home_lon=8.0, mode="AUTO.HOLD")
        link = DryRunLink(s, echo=False)
        lat, lon = offset_latlon(47.0, 8.0, north, east)
        place = {"lat": lat, "lon": lon, "distance_m": math.hypot(north, east), "bearing_deg": 0.0, "azimuth_deg": 0.0, "depression_deg": 20.0,
                 "pixel": (0, 0), "sigma_m": 1.5}
        with mock.patch.object(geolocate, "load_model", lambda: {"mount": {"pitch_down_deg": 20}}), \
                mock.patch.object(geolocate, "locate", lambda *a, **k: dict(place)), mock.patch.object(geolocate, "describe", lambda *a, **k: "placed"):
            events = list(Agent(Model(), link, Executor(link, Camera(found)), Limits()).handle("x"))
        return link, events

    def test_the_drone_ends_half_way_at_half_the_height_facing_the_object(self):
        link, events = self.run_plan(30.0, 0.0)
        self.assertFalse([e for e in events if isinstance(e, (StepFailed, Unsafe))], events)
        s = link.state()
        n, e = ne_between(47.0, 8.0, s.lat, s.lon)
        self.assertAlmostEqual(n, 15.0, delta=0.05)
        self.assertAlmostEqual(e, 0.0, delta=0.05)
        self.assertAlmostEqual(s.rel_alt, 10.0, delta=0.01)
        self.assertAlmostEqual(s.heading % 360, 0.0, delta=0.1)                  # the object is due north
        last = [e.result for e in events if isinstance(e, StepFinished)][-1]
        self.assertIn("30 m -> 15 m away, 20 m -> 10 m up", last)

    def test_the_plan_names_the_five_steps_the_turn_comes_before_the_move(self):
        _, events = self.run_plan(30.0, 0.0)
        plan = next(e for e in events if type(e).__name__ == "Plan")
        self.assertEqual(plan.steps[-2:], ["turn to face 'the man'", "get closer to 'the man'"])
        self.assertEqual(len(plan.steps), 5)

    def test_the_drone_turns_on_the_spot_first_and_then_moves_with_the_nose_already_on_it(self):
        link, events = self.run_plan(0.0, 30.0)                                  # the object is due east, the drone faces 200 degrees
        repos = [m for m in link.sent if "REPOSITION" in m]
        self.assertEqual(len(repos), 2)
        self.assertIn("lat=47.0000000 lon=8.0000000", repos[0])                  # the first one turns on the spot ...
        self.assertIn("yaw=90.0deg", repos[0])                                   # ... to face east
        self.assertNotIn("lon=8.0000000", repos[1])                              # the second one moves
        self.assertIn("yaw=90.0deg", repos[1])                                   # and keeps it
        done = [e.result for e in events if isinstance(e, StepFinished)]
        self.assertIn("facing 'man'", done[-2])

    def test_a_low_drone_keeps_its_height(self):
        link, _ = self.run_plan(30.0, 0.0, height=4.0)
        self.assertAlmostEqual(link.state().rel_alt, 4.0, delta=0.01)

    def test_already_close_nothing_flies(self):
        link, events = self.run_plan(2.0, 0.0, height=4.0)
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertEqual(len(failed), 1)
        self.assertIn("already as close as allowed", failed[0].error)
        self.assertFalse([m for m in link.sent if "REPOSITION" in m])                 # the turn does not happen either

    def test_not_found_nothing_flies(self):
        link, events = self.run_plan(30.0, 0.0, found=False)
        self.assertTrue([e for e in events if isinstance(e, StepFailed)])
        self.assertFalse([m for m in link.sent if "REPOSITION" in m])

    def test_an_object_placed_beyond_100_m_is_not_flown_to_but_one_at_90_m_is(self):
        link, events = self.run_plan(150.0, 0.0)
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertIn("limit 100 m", failed[0].error)
        self.assertFalse([m for m in link.sent if "REPOSITION" in m])                 # and it does not turn toward it either
        link, events = self.run_plan(90.0, 0.0)
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        self.assertTrue([m for m in link.sent if "REPOSITION" in m])

    def test_a_position_that_is_absurdly_far_is_not_flown_to(self):
        link, events = self.run_plan(5000.0, 0.0)
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertIn("probably wrong", failed[0].error)
        self.assertFalse([m for m in link.sent if "REPOSITION" in m])


if __name__ == "__main__":
    unittest.main()
