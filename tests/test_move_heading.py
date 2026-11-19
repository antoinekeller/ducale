"""Relative moves are translations: the heading is held (the yaw is sent with the reposition), so 'go right 20 m' does not turn the drone to face right."""
import math
import os
import sys
import threading
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale import link as L
from ducale.agent import Agent
from ducale.events import StepFailed
from ducale.executor import Executor
from ducale.link import DryRunLink, State
from ducale.safety import Limits
from ducale.tools import flight

HOME = (47.397742, 8.545594)


def flying(heading):
    return State(lat=HOME[0], lon=HOME[1], alt_amsl=498.0, rel_alt=10.0, heading=heading, armed=True, airborne=True, gps_fix=3, sats=12,
                 battery_pct=90, home_lat=HOME[0], home_lon=HOME[1], mode="AUTO.HOLD")


class Model:
    def __init__(self, text):
        self.text = text

    def translate(self, _):
        return self.text


def run(text, heading):
    link = DryRunLink(flying(heading), echo=False)
    events = list(Agent(Model(text), link, Executor(link), Limits()).handle("x"))
    assert not [e for e in events if isinstance(e, StepFailed)], events
    return link


def yaws(link):
    return [m for m in link.sent if "DO_REPOSITION" in m]


class HeadingIsHeld(unittest.TestCase):
    def test_yaw_is_in_minus_pi_to_pi_from_north(self):
        self.assertAlmostEqual(flight.hold_yaw(0), 0.0)
        self.assertAlmostEqual(flight.hold_yaw(90), math.pi / 2)
        self.assertAlmostEqual(flight.hold_yaw(180), math.pi)
        self.assertAlmostEqual(flight.hold_yaw(270), -math.pi / 2)                       # PX4 wants -pi..pi
        self.assertAlmostEqual(flight.hold_yaw(350), math.radians(-10))

    def test_every_direction_keeps_the_heading_and_the_position_moves_the_right_way(self):
        for heading in (0.0, 90.0, 200.0, 315.0):
            for text, dn_de in (("mv 20 0 0", (1, 0)), ("mv -20 0 0", (-1, 0)), ("mv 0 20 0", (0, 1)), ("mv 0 -20 0", (0, -1)), ("mv 10 10 0", (1, 1))):
                link = run(text, heading)
                self.assertEqual(len(yaws(link)), 1)
                shown = float(yaws(link)[0].split("yaw=")[1].split("deg")[0])
                self.assertAlmostEqual(shown % 360, heading % 360, delta=0.1, msg=(heading, text))       # the yaw sent is the heading it has
                self.assertAlmostEqual(link.s.heading, heading, delta=0.1)                              # and the heading after the move is the same

    def test_it_is_a_translation_in_the_body_frame_whatever_the_heading(self):
        link = run("mv 0 20 0", 90.0)                                                     # facing east, right is south
        from ducale.geometry import ne_between
        n, e = ne_between(*HOME, link.s.lat, link.s.lon)
        self.assertAlmostEqual(n, -20.0, delta=0.05)
        self.assertAlmostEqual(e, 0.0, delta=0.05)

    def test_a_chain_of_moves_keeps_the_heading_at_each_step(self):
        link = run("mv 20 0 0;mv 0 20 0;mv -20 0 0;mv 0 -20 0", 33.0)
        sent = yaws(link)
        self.assertEqual(len(sent), 4)
        for m in sent:
            self.assertAlmostEqual(float(m.split("yaw=")[1].split("deg")[0]) % 360, 33.0, delta=0.1)

    def test_a_climb_or_a_descent_holds_the_heading_too(self):
        link = run("alt 30", 120.0)
        self.assertAlmostEqual(float(yaws(link)[0].split("yaw=")[1].split("deg")[0]) % 360, 120.0, delta=0.1)

    def test_going_to_a_gps_position_is_left_to_the_autopilot(self):
        link = run("goto 47.3980 8.5457 -", 120.0)
        self.assertIn("yaw=keep", yaws(link)[0])                                          # not a relative move: PX4 decides where the nose points

    def test_the_mavlink_message_carries_the_yaw_as_param4_in_radians(self):
        sent = []
        mav = mock.Mock()
        mav.command_int_send.side_effect = lambda *a: sent.append(a)
        fake = mock.Mock()
        fake.m.mav = mav
        fake.sys, fake.comp, fake._lock, fake.acks = 1, 1, threading.Lock(), {}
        fake._check_ack = mock.Mock()
        L.MavLink.reposition(fake, 47.4, 8.5, 500.0, flight.hold_yaw(200.0), 3.0)
        (sysid, comp, frame, command, current, auto, p1, p2, p3, p4, x, y, z), = sent
        self.assertEqual(command, 192)                                                    # MAV_CMD_DO_REPOSITION
        self.assertFalse(math.isnan(p4))                                                  # NaN would let PX4 turn the nose toward the target
        self.assertAlmostEqual(p4, math.radians(-160.0))


if __name__ == "__main__":
    unittest.main()
