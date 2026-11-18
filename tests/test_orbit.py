"""The orbit tool (ducale/tools/flight.py, link.orbit): `orbit LAT LON` circles a GPS position at the current altitude with a radius equal to the drone's
own distance from it, so that it is on the circle at once; the MAVLink message is the DO_ORBIT that was tried on PX4 SITL."""
import math
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale import link as L
from ducale.agent import Agent
from ducale.events import StepFailed, StepFinished, Unsafe
from ducale.executor import Executor
from ducale.geometry import ne_between, offset_latlon
from ducale.language import decode, encode, validate_calls
from ducale.link import DryRunLink, State
from ducale.registry import TOOLS
from ducale.safety import Limits, check_plan
from ducale.tools import flight

HOME = (47.397742, 8.545594)


def flying(**kw):
    s = State(lat=HOME[0], lon=HOME[1], alt_amsl=498.0, rel_alt=10.0, armed=True, airborne=True, gps_fix=3, sats=12, battery_pct=90,
              home_lat=HOME[0], home_lon=HOME[1], mode="AUTO.HOLD")
    for k, v in kw.items():
        setattr(s, k, v)
    return s


class Model:
    def __init__(self, text):
        self.text = text

    def translate(self, _):
        return self.text


def plan(text, state=None):
    link = DryRunLink(state or flying(), echo=False)
    return link, list(Agent(Model(text), link, Executor(link), Limits()).handle("x"))


class Maths(unittest.TestCase):
    def test_the_radius_is_the_distance_with_a_floor_and_the_speed_follows_it(self):
        self.assertEqual(flight.orbit_radius_speed(40.0), (40.0, 5.0))                 # the default: 5 m/s
        self.assertEqual(flight.orbit_radius_speed(500.0), (500.0, 5.0))
        r, v = flight.orbit_radius_speed(1.0)                       # over the centre: out to the floor radius, which is too small for 5 m/s
        self.assertEqual(r, flight.MIN_ORBIT_RADIUS)
        self.assertAlmostEqual(v, 3.0)                              # sqrt(3 x 3): 3 m/s2 sideways at most
        self.assertEqual(flight.orbit_radius_speed(0.0)[0], flight.MIN_ORBIT_RADIUS)
        for radius in (3.0, 5.0, 8.0, 8.4, 20.0, 100.0):            # whatever the circle, the sideways acceleration stays within 3 m/s2
            _, speed = flight.orbit_radius_speed(radius)
            self.assertLessEqual(speed ** 2 / radius, flight.ORBIT_MAX_ACCEL + 1e-9, radius)
        self.assertEqual(flight.orbit_radius_speed(8.4)[1], 5.0)    # 5 m/s from a radius of about 8.3 m up

    def test_the_compact_form_keeps_six_decimals_and_the_example_round_trips(self):
        call = {"fn": "orbit", "args": {"lat": 37.411670, "lon": -121.998513}}
        self.assertEqual(encode([call]), "orbit 37.41167 -121.998513")
        self.assertEqual(decode("orbit 37.41167 -121.998513")["calls"], [call])
        self.assertEqual(validate_calls({"calls": [call]}), [])
        for bad in ("orbit 37.4", "orbit 1 2 3", "orbit"):
            with self.assertRaises(ValueError, msg=bad):                           # a malformed call is rejected, never half understood
                decode(bad)


class Gate(unittest.TestCase):
    def check(self, lat, lon, **state):
        return check_plan([{"fn": "orbit", "args": {"lat": lat, "lon": lon}}], flying(**state), Limits())

    def test_a_flying_drone_may_orbit_a_position_nearby(self):
        lat, lon = offset_latlon(*HOME, 30.0, 40.0)
        self.assertEqual(self.check(lat, lon), [])

    def test_it_must_be_flying_with_a_gps_fix_and_the_coordinates_must_exist(self):
        lat, lon = offset_latlon(*HOME, 30.0, 40.0)
        self.assertTrue(any("not flying" in p for p in self.check(lat, lon, airborne=False)))
        self.assertTrue(self.check(lat, lon, gps_fix=2))
        self.assertTrue(any("invalid coordinates" in p for p in self.check(95.0, 10.0)))
        self.assertTrue(any("invalid coordinates" in p for p in self.check(10.0, 190.0)))

    def test_a_centre_kilometres_away_is_refused_as_a_probable_typo(self):
        lat, lon = offset_latlon(*HOME, 3000.0, 0.0)
        problems = self.check(lat, lon)
        self.assertTrue(problems and "check the coordinates" in problems[0], problems)

    def test_the_distance_is_from_where_the_plan_leaves_the_drone(self):
        far = offset_latlon(*HOME, 1400.0, 0.0)
        calls = [{"fn": "move_relative", "args": {"forward_m": 1000.0, "right_m": 0.0, "up_m": 0.0}}, {"fn": "orbit", "args": {"lat": far[0], "lon": far[1]}}]
        st = flying(heading=0.0)
        self.assertEqual(check_plan(calls, st, Limits()), [])       # after the move the centre is only 400 m away
        self.assertTrue(check_plan(calls[1:], st, Limits()))        # from where it is now it is 1400 m


class Mavlink(unittest.TestCase):
    def test_the_message_is_do_orbit_as_command_int_with_the_radius_speed_and_the_centre(self):
        sent = []
        mav = mock.Mock()
        mav.command_int_send.side_effect = lambda *a: sent.append(a)
        fake = mock.Mock()
        fake.m.mav = mav
        fake.sys, fake.comp, fake._lock, fake.acks = 1, 1, __import__("threading").Lock(), {}
        fake._check_ack = mock.Mock()
        L.MavLink.orbit(fake, 37.411670, -121.998513, 40.6, 12.0, 2.0)
        (sysid, comp, frame, command, current, auto, p1, p2, p3, p4, x, y, z), = sent
        self.assertEqual((frame, command), (0, 34))                                # MAV_FRAME_GLOBAL, MAV_CMD_DO_ORBIT
        self.assertEqual((p1, p2, p3), (12.0, 2.0, 0))                             # radius (positive: clockwise), speed, yaw behaviour: nose to the centre
        self.assertTrue(math.isnan(p4))
        self.assertEqual((x, y), (374116700, -1219985130))                         # degrees x 1e7: no precision lost
        self.assertEqual(z, 40.6)
        fake._check_ack.assert_called_once_with(34, "orbit", True)

    def test_the_orbit_sub_mode_has_a_name(self):
        hb = mock.Mock(base_mode=128, custom_mode=(1 << 24) | (3 << 16))
        fake = mock.Mock()
        fake.msgs = {"GLOBAL_POSITION_INT": mock.Mock(lat=int(47.4e7), lon=int(8.5e7), alt=500000, relative_alt=10000, hdg=0, vz=0), "HEARTBEAT": hb}
        fake.takeoff_alt, fake._home_req = 2.5, 1e18
        s = L.MavLink.state(fake)
        self.assertEqual(s.mode, "POSCTL.ORBIT")


class InAPlan(unittest.TestCase):
    def test_it_orbits_from_where_it_is_with_the_distance_as_radius_at_the_same_altitude(self):
        lat, lon = offset_latlon(*HOME, 30.0, 40.0)                                # 50 m from the drone
        link, events = plan(f"orbit {lat:.6f} {lon:.6f}")
        self.assertFalse([e for e in events if isinstance(e, (StepFailed, Unsafe))], events)
        text = [e for e in events if isinstance(e, StepFinished)][-1].result
        self.assertIn("radius 50 m", text)
        self.assertIn("5.0 m/s clockwise", text)
        self.assertIn("10 m up", text)
        self.assertIn("`hover`", text)
        entry = [m for m in link.sent if "DO_ORBIT" in m][0]
        self.assertIn("radius=50.0", entry)
        self.assertIn("speed=5.00", entry)
        self.assertIn("alt_amsl=498.00", entry)                                    # the same altitude
        n, e = ne_between(lat, lon, link.s.lat, link.s.lon)
        self.assertAlmostEqual(math.hypot(n, e), 50.0, delta=0.5)                  # it did not have to move: it was on the circle
        self.assertEqual(link.s.mode, "POSCTL.ORBIT")

    def test_over_the_centre_it_flies_out_to_the_minimum_radius(self):
        link, events = plan(f"orbit {HOME[0]:.6f} {HOME[1]:.6f}")
        text = [e for e in events if isinstance(e, StepFinished)][-1].result
        self.assertIn("radius 3 m", text)
        self.assertIn("the drone was 0 m from it", text)
        n, e = ne_between(*HOME, link.s.lat, link.s.lon)
        self.assertAlmostEqual(math.hypot(n, e), 3.0, delta=0.1)

    def test_hover_ends_it_and_a_plan_can_orbit_after_taking_off(self):
        lat, lon = offset_latlon(*HOME, 20.0, 0.0)
        link = DryRunLink(State(lat=HOME[0], lon=HOME[1], alt_amsl=488.0, rel_alt=0.0, armed=False, airborne=False, gps_fix=3, sats=12, battery_pct=90,
                                home_lat=HOME[0], home_lon=HOME[1], mode="AUTO.READY"), echo=False)
        agent = Agent(Model(f"takeoff;orbit {lat:.6f} {lon:.6f};hover"), link, Executor(link), Limits())
        events = list(agent.handle("x"))
        self.assertFalse([e for e in events if isinstance(e, (StepFailed, Unsafe))], events)
        self.assertEqual(len([e for e in events if isinstance(e, StepFinished)]), 3)
        self.assertEqual(link.s.mode, "AUTO.HOLD")                                  # hover replaced the orbit

    def test_on_the_ground_it_is_refused_by_the_gate(self):
        lat, lon = offset_latlon(*HOME, 20.0, 0.0)
        link, events = plan(f"orbit {lat:.6f} {lon:.6f}", flying(airborne=False, armed=False, rel_alt=0.0))
        self.assertEqual(type(events[-1]).__name__, "Unsafe")

    def test_the_tool_is_a_flight_tool_that_manual_mode_asks_about(self):
        t = TOOLS["orbit"]
        self.assertTrue(t.needs_vehicle and t.needs_gps and t.needs_airborne and t.needs_confirmation)


if __name__ == "__main__":
    unittest.main()
