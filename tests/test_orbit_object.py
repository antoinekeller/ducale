"""`circle the table` (orbit_object): encode the view, find the object, compute its GPS position, then orbit around it. A fake camera sees one object whose box
is drawn around a known ground point (through cv2.fisheye), and the dry-run link logs what is sent to the autopilot."""
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

try:
    import cv2  # noqa: F401
except ImportError:                      # pragma: no cover
    cv2 = None

from ducale.agent import Agent
from ducale.events import PlanChanged, StepFailed, StepFinished, StepStarted, Unsafe
from ducale.executor import Executor
from ducale.geometry import ne_between, offset_latlon
from ducale.link import DryRunLink, State
from ducale.registry import TOOLS
from ducale.safety import Limits

if cv2 is not None:
    from test_geolocate import FakeCamera, RoundTrip, pose


class Model:
    def translate(self, _):
        return "circle the person"


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class OrbitObject(unittest.TestCase):
    def run_plan(self, camera, manual=False, confirm=None, **state):
        s = State(lat=47.0, lon=8.0, alt_amsl=500.0, rel_alt=10.0, heading=30.0, armed=True, airborne=True, gps_fix=3, sats=12,
                  home_lat=47.0, home_lon=8.0, mode="AUTO.HOLD")
        for k, v in state.items():
            setattr(s, k, v)
        link = DryRunLink(s, echo=False)
        agent = Agent(Model(), link, Executor(link, camera), Limits())
        agent.manual, agent.confirm = manual, confirm
        return link, list(agent.handle("x"))

    def box_around(self, north, east, w=120, h=300):
        u, v = RoundTrip().project(north, east, pose(heading=30.0))
        return (u - w / 2, v - h, u + w / 2, v)

    def orbit_messages(self, link):
        return [m for m in link.sent if "DO_ORBIT" in m]

    def centre(self, message):
        """(lat, lon) of a logged DO_ORBIT message."""
        def value(key):
            return float(message.split(f"{key}=")[1].split()[0])
        return value("lat"), value("lon")

    def test_the_plan_is_encode_detect_compute_then_orbit_around_the_position_found(self):
        link, events = self.run_plan(FakeCamera([self.box_around(18.0, -2.5)]))
        self.assertFalse([e for e in events if isinstance(e, (StepFailed, Unsafe))], events)
        plan = next(e for e in events if type(e).__name__ == "Plan")
        self.assertEqual(plan.steps, ["grab and encode the current view", "detect 'the person' in it", "compute where 'the person' is on the ground",
                                      "orbit around 'the person'"])
        results = [e.result for e in events if isinstance(e, StepFinished)]
        self.assertEqual(len(results), 4)
        self.assertIn("'person':", results[2])                                   # the localize step says where it is
        self.assertTrue(results[3].startswith("orbit around"), results[3])       # (dry run: the lap is not flown)
        lat, lon = offset_latlon(47.0, 8.0, 18.0, -2.5)
        (m,) = self.orbit_messages(link)
        c_lat, c_lon = self.centre(m)                                             # the orbit's centre is the point that was computed
        self.assertAlmostEqual(c_lat, lat, delta=2e-6)                             # (20 cm)
        self.assertAlmostEqual(c_lon, lon, delta=3e-6)

    def test_the_radius_is_the_drones_distance_from_the_object_and_the_altitude_is_kept(self):
        link, events = self.run_plan(FakeCamera([self.box_around(18.0, -2.5)]))
        (m,) = self.orbit_messages(link)
        self.assertIn(f"radius={math.hypot(18.0, 2.5):.1f}", m)
        self.assertIn("alt_amsl=500.00", m)
        self.assertIn("DO_SET_MODE custom main=AUTO sub=LOITER", link.sent[-1])  # one lap, then it holds

    def test_with_several_matches_it_orbits_the_nearest(self):
        link, events = self.run_plan(FakeCamera([self.box_around(40.0, 5.0), self.box_around(15.0, -1.0)]))
        lat, lon = offset_latlon(47.0, 8.0, 15.0, -1.0)
        (m,) = self.orbit_messages(link)
        self.assertAlmostEqual(self.centre(m)[0], lat, delta=2e-6)
        text = [e.result for e in events if isinstance(e, StepFinished)][2]
        self.assertIn("nearest 'person'", text)

    def test_an_object_outside_the_view_is_found_in_the_whole_view_and_orbited_all_the_same(self):
        link, events = self.run_plan(FakeCamera([self.box_around(18.0, -2.5)], outside_view=True))
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        self.assertEqual([e.steps for e in events if isinstance(e, PlanChanged)],
                         [["look in the whole field of view", "detect 'the person' in the whole view"]])
        self.assertEqual([e.index for e in events if isinstance(e, StepStarted)], [1, 2, 3, 4, 5, 6])
        self.assertEqual(len(self.orbit_messages(link)), 1)

    def test_nothing_found_or_not_placeable_means_nothing_flies(self):
        link, events = self.run_plan(FakeCamera([]))
        self.assertEqual([e.index for e in events if isinstance(e, StepFailed)], [4])      # after both searches
        self.assertEqual(self.orbit_messages(link), [])
        link, events = self.run_plan(FakeCamera([(1800, 0, 1900, 40)]))                    # the top of the picture: above the horizon
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertTrue(failed and "horizon" in failed[0].error, failed)
        self.assertEqual(self.orbit_messages(link), [])
        link, events = self.run_plan(FakeCamera([self.box_around(18.0, -2.5)]), lat=float("nan"), lon=float("nan"))
        self.assertTrue([e for e in events if isinstance(e, StepFailed)])
        self.assertEqual(self.orbit_messages(link), [])

    def test_an_absurdly_far_position_is_refused_before_the_orbit(self):
        from ducale.tools import flight
        old = flight.MAX_ORBIT_RADIUS
        flight.MAX_ORBIT_RADIUS = 10.0                                                     # the object is 18 m away
        try:
            link, events = self.run_plan(FakeCamera([self.box_around(18.0, -2.5)]))
        finally:
            flight.MAX_ORBIT_RADIUS = old
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertTrue(failed and "probably wrong" in failed[0].error, failed)
        self.assertEqual(self.orbit_messages(link), [])

    def test_it_is_refused_on_the_ground_and_asks_in_manual_mode(self):
        link, events = self.run_plan(FakeCamera([self.box_around(18.0, -2.5)]), airborne=False, rel_alt=0.0, armed=False)
        self.assertEqual(type(events[-1]).__name__, "Unsafe")
        asked = []
        link, events = self.run_plan(FakeCamera([self.box_around(18.0, -2.5)]), manual=True, confirm=lambda: asked.append(1) or False)
        self.assertEqual(asked, [1])                                                       # it flies: manual mode asks first
        self.assertEqual(self.orbit_messages(link), [])
        t = TOOLS["orbit_object"]
        self.assertTrue(t.needs_camera and t.needs_vehicle and t.needs_gps and t.needs_airborne and t.needs_confirmation)

    def test_a_tracking_in_progress_is_not_stopped_by_it(self):
        from ducale.tools.camera import _orbit_object_run
        link = DryRunLink(State(lat=47.0, lon=8.0, alt_amsl=500.0, rel_alt=10.0, heading=30.0, armed=True, airborne=True, gps_fix=3,
                                home_lat=47.0, home_lon=8.0, mode="AUTO.HOLD"), echo=False)
        ex = Executor(link, FakeCamera([self.box_around(18.0, -2.5)]))
        stopped = []
        ex.stop_tracking = lambda reason="": stopped.append(reason)
        _orbit_object_run(ex, "the person")
        self.assertEqual(stopped, [])


if __name__ == "__main__":
    unittest.main()
