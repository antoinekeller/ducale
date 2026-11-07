"""A scripted mission through the whole pipeline (sentence -> compact command -> safety gate -> executor -> link), with the
vehicle's real state checked after every step: directions in the body frame, altitude, heading, landing.

It always runs on the simulated link (DryRunLink), which tests the script itself. With DUCALE_SIM=1 it also runs against
a PX4 SITL (Gazebo) that you started yourself; see docs/testing.md. That flies the simulated vehicle, so it is opt-in,
and it refuses to start when the vehicle is already armed or flying. Flight and telemetry only: no camera.

    make test-sim                                  # DUCALE_SIM=1, connection udpin:0.0.0.0:14540
    DUCALE_SIM_CONN=udpin:0.0.0.0:14540 DUCALE_SIM=1 python3 -m unittest tests.test_mission -v
"""
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale.agent import Agent
from ducale.events import Plan, StepFailed, StepFinished, Unsafe
from ducale.executor import Executor
from ducale.geometry import angle_diff, body_to_ne, ne_between
from ducale.link import DryRunLink, LinkError, MavLink
from ducale.safety import Limits

# (what the user says, what the model answers). The checks below are written per command.
MISSION = [
    ("take off to 10 meters", "takeoff 10"),
    ("go forward by 10m", "mv 10 0 0"),
    ("turn right 90 degrees", "rot 90"),
    ("forward 5 m, which is now east", "mv 5 0 0"),
    ("3 m to the right and 2 m up", "mv 0 3 2"),
    ("climb to 15 m", "alt 15"),
    ("face north", "face 0"),
    ("what is my altitude", "q altitude"),
    ("where am I", "q gps"),
    ("battery", "q battery"),
    ("land", "land"),
]


class Model:
    def translate(self, text):
        return dict(MISSION)[text]


class Mission:
    """The mission and its checks; subclasses provide the link and the tolerances."""
    horizontal_tol = 0.05      # metres
    altitude_tol = 0.05
    heading_tol = 1.0          # degrees

    def make_link(self):
        raise NotImplementedError

    def run_mission(self, link):
        agent = Agent(Model(), link, Executor(link, None), Limits())
        for sentence, compact in MISSION:
            before = link.state()
            events = list(agent.handle(sentence))
            self.assertFalse([e for e in events if isinstance(e, (Unsafe, StepFailed))], (sentence, events))
            self.assertTrue([e for e in events if isinstance(e, Plan)] and
                            [e for e in events if isinstance(e, StepFinished)], (sentence, events))
            self.check(compact, before, link.state(), events[-1].result)

    def check(self, compact, before, after, result):
        verb, *words = compact.split()
        nums = [float(w) for w in words] if verb != "q" else []
        dn, de = ne_between(before.lat, before.lon, after.lat, after.lon)
        if verb == "takeoff":
            self.assertTrue(after.armed and after.airborne)
            self.assertAlmostEqual(after.rel_alt, nums[0], delta=self.altitude_tol + 0.5)
        elif verb == "mv":
            wn, we = body_to_ne(nums[0], nums[1], before.heading)
            self.assertAlmostEqual(dn, wn, delta=self.horizontal_tol, msg=f"{compact}: north")
            self.assertAlmostEqual(de, we, delta=self.horizontal_tol, msg=f"{compact}: east")
            self.assertAlmostEqual(after.rel_alt, before.rel_alt + nums[2], delta=self.altitude_tol)
        elif verb in ("rot", "face"):
            want = (before.heading + nums[0]) % 360 if verb == "rot" else nums[0] % 360
            self.assertLessEqual(angle_diff(after.heading, want), self.heading_tol,
                                 f"{compact}: heading {after.heading:.1f}, wanted {want:.1f}")
            self.assertLessEqual((dn ** 2 + de ** 2) ** 0.5, self.horizontal_tol + 0.5)     # turning in place
        elif verb == "alt":
            self.assertAlmostEqual(after.rel_alt, nums[0], delta=self.altitude_tol + 0.5)
            self.assertLessEqual((dn ** 2 + de ** 2) ** 0.5, self.horizontal_tol + 0.5)
        elif verb == "q":
            self.assertTrue(result and "\n" not in result, f"{compact}: {result!r}")
            self.assertIn({"gps": "GPS", "altitude": "above home", "battery": "battery"}[words[0]], result)
        elif verb == "land":
            self.assertFalse(after.armed)
            self.assertLess(after.rel_alt, 0.5)


class DryRunMission(Mission, unittest.TestCase):
    """The simulated vehicle teleports, so everything is exact."""

    def test_the_whole_mission(self):
        self.run_mission(DryRunLink(echo=False))


@unittest.skipUnless(os.environ.get("DUCALE_SIM") == "1", "opt-in: start PX4 SITL + Gazebo, then run `make test-sim`")
class SitlMission(Mission, unittest.TestCase):
    """PX4 SITL: the real MAVLink code against the real autopilot software, Gazebo physics."""
    horizontal_tol = 1.5       # the executor accepts a point 0.8 m from the target; allow for two such errors
    altitude_tol = 0.7
    heading_tol = 5.0

    def setUp(self):
        conn = os.environ.get("DUCALE_SIM_CONN", "udpin:0.0.0.0:14540")
        try:
            self.link = MavLink(conn, timeout=30)
        except LinkError as e:
            self.skipTest(f"no PX4 on {conn}: {e}")
        st = self.link.state()
        if st.armed or st.airborne:
            self.skipTest("the vehicle is already armed or flying: refusing to send it commands "
                          "(is this the simulator you meant?)")
        if st.gps_fix < 3:
            self.skipTest(f"no 3D GPS fix yet (fix type {st.gps_fix}); wait for the simulator to finish starting")

    def tearDown(self):
        link = getattr(self, "link", None)
        if link is not None:
            try:
                if link.state().airborne:         # a failed mission must not leave the simulated drone hovering
                    link.land()
            except LinkError:
                pass

    def test_the_whole_mission(self):
        self.run_mission(self.link)


if __name__ == "__main__":
    unittest.main()
