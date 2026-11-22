"""MavLink (ducale/link.py) against a scripted fake of pymavlink's connection: a vehicle without a position estimate still connects (its position is unknown),
and a failed connection attempt leaves nothing running."""
import math
import os
import sys
import threading
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale import link as L
from ducale.errors import LinkError


def msg(kind, sysid=1, **fields):
    return SimpleNamespace(get_type=lambda: kind, get_srcSystem=lambda: sysid, get_srcComponent=lambda: 1, **fields)


def heartbeat(autopilot=12, vtype=2, sysid=1):
    return msg("HEARTBEAT", sysid=sysid, autopilot=autopilot, type=vtype, base_mode=0, custom_mode=(3 << 24) | (4 << 16))     # AUTO / HOLD, disarmed


class FakeConn:
    """Gives scripted messages one per recv_match call, then None; counts what is sent and whether it was closed."""

    def __init__(self, script):
        self.script, self.closed, self.heartbeats = deque(script), False, 0
        self.mav = mock.Mock()
        self.mav.heartbeat_send.side_effect = lambda *a: setattr(self, "heartbeats", self.heartbeats + 1)

    def recv_match(self, type=None, blocking=False, timeout=None):
        while self.script:
            m = self.script.popleft()
            if type is None or m.get_type() == type:
                return m
        time.sleep(0.01)
        return None

    def close(self):
        self.closed = True


def quick():
    """The fake autopilot never acknowledges anything: do not wait 3 s for each acknowledgement and for the parameter."""
    return (mock.patch.object(L.MavLink, "_wait_ack", return_value=0), mock.patch.object(L.MavLink, "get_param", return_value=None))


def connect(script, **kw):
    fake = FakeConn(script)
    ack, param = quick()
    with mock.patch("pymavlink.mavutil.mavlink_connection", return_value=fake), ack, param:
        L.MavLink.HEARTBEAT_PERIOD = 0.05
        try:
            return L.MavLink("tcp:test:5760", timeout=0.5, settle=0.3, **kw), fake
        finally:
            L.MavLink.HEARTBEAT_PERIOD = 1.0


class WithoutAPosition(unittest.TestCase):
    TELEMETRY = [msg("ATTITUDE", roll=0.0, pitch=0.0, yaw=math.radians(100)), msg("SYS_STATUS", battery_remaining=87, voltage_battery=16200),
                 msg("GPS_RAW_INT", fix_type=1, satellites_visible=3), msg("VFR_HUD", groundspeed=0.0)]

    def test_a_px4_with_no_global_position_is_connected_with_an_unknown_position(self):
        link, fake = connect([heartbeat()] + self.TELEMETRY)
        try:
            self.assertTrue(link.no_position)
            s = link.state()
            self.assertTrue(math.isnan(s.lat) and math.isnan(s.lon))              # unknown, not zero
            self.assertAlmostEqual(s.heading, 100.0, delta=0.01)                  # the attitude is there
            self.assertEqual((s.battery_pct, s.gps_fix, s.sats, s.mode, s.armed), (87, 1, 3, "AUTO.HOLD", False))
        finally:
            link.close()

    def test_the_gate_refuses_flight_while_it_has_no_fix_but_not_telemetry_questions(self):
        from ducale.safety import Limits, check_plan
        link, fake = connect([heartbeat()] + self.TELEMETRY)
        try:
            st = link.state()
            takeoff = check_plan([{"fn": "takeoff", "args": {"alt_m": None}}], st, Limits())
            self.assertTrue(takeoff and "no 3D GPS fix" in takeoff[0], takeoff)
            self.assertEqual(check_plan([{"fn": "query", "args": {"what": "battery"}}], st, Limits()), [])
        finally:
            link.close()

    def test_the_position_appears_by_itself_when_the_vehicle_gets_one(self):
        link, fake = connect([heartbeat()] + self.TELEMETRY)
        try:
            fake.script.append(msg("GLOBAL_POSITION_INT", lat=int(47.4e7), lon=int(8.5e7), alt=500000, relative_alt=2500, hdg=65535, vz=0))
            time.sleep(0.05)
            s = link.state()
            self.assertAlmostEqual(s.lat, 47.4, places=5)
            self.assertAlmostEqual(s.rel_alt, 2.5, places=3)
        finally:
            link.close()

    def test_with_a_position_nothing_changes(self):
        link, fake = connect([heartbeat(), msg("GLOBAL_POSITION_INT", lat=int(47.4e7), lon=int(8.5e7), alt=500000, relative_alt=10000, hdg=9000, vz=0)] + self.TELEMETRY)
        try:
            self.assertFalse(link.no_position)
            self.assertAlmostEqual(link.state().lat, 47.4, places=5)
        finally:
            link.close()


class ConnectIsQuick(unittest.TestCase):
    """Without a fix no position is coming: connect does not wait out `settle` for it (it took 10 s, then 3 s more for a parameter)."""
    NOFIX = WithoutAPosition.TELEMETRY
    POS = msg("GLOBAL_POSITION_INT", lat=int(47.4e7), lon=int(8.5e7), alt=500000, relative_alt=10000, hdg=9000, vz=0)

    def timed(self, script, settle):
        fake = FakeConn(script)
        ack, param = quick()
        with mock.patch("pymavlink.mavutil.mavlink_connection", return_value=fake), ack, param:
            L.MavLink.HEARTBEAT_PERIOD = 0.05
            try:
                t0 = time.time()
                link = L.MavLink("tcp:test:5760", timeout=0.5, settle=settle)
                return link, fake, time.time() - t0
            finally:
                L.MavLink.HEARTBEAT_PERIOD = 1.0

    def test_no_fix_returns_after_about_half_a_second_not_the_whole_settle_time(self):
        link, fake, dt = self.timed([heartbeat()] + self.NOFIX, settle=5.0)
        link.close()
        self.assertLess(dt, 1.5)
        self.assertTrue(link.no_position)

    def test_a_3d_fix_waits_for_the_position_that_is_coming(self):
        gps = msg("GPS_RAW_INT", fix_type=3, satellites_visible=9)
        script = [heartbeat(), msg("SYS_STATUS", battery_remaining=87, voltage_battery=16200), gps]
        link, fake, dt = self.timed(script + [msg("VFR_HUD", groundspeed=0.0)], settle=0.6)
        link.close()
        self.assertGreaterEqual(dt, 0.55)                 # waited for the position until `settle`
        self.assertTrue(link.no_position)

    def test_the_takeoff_altitude_answer_is_picked_up_later_without_blocking(self):
        link, fake, dt = self.timed([heartbeat()] + self.NOFIX, settle=5.0)
        try:
            self.assertEqual(link.takeoff_alt, 2.5)
            link.params["MIS_TAKEOFF_ALT"] = 7.0
            link.state()
            self.assertEqual(link.takeoff_alt, 7.0)
        finally:
            link.close()


class AFailedAttemptLeavesNothingRunning(unittest.TestCase):
    def wait_quiet(self, fake, seconds=1.0):
        """True if the fake stops receiving heartbeats within `seconds`."""
        end = time.time() + seconds
        last = -1
        while time.time() < end:
            now = fake.heartbeats
            if now == last:
                return True
            last = now
            time.sleep(0.2)
        return False

    def test_no_px4_heartbeat_closes_the_socket(self):
        fake = FakeConn([heartbeat(autopilot=3)])                                      # an ArduPilot, a GCS...: not PX4
        with mock.patch("pymavlink.mavutil.mavlink_connection", return_value=fake):
            with self.assertRaises(LinkError):
                L.MavLink("tcp:test:5760", timeout=0.3)
        self.assertTrue(fake.closed)
        self.assertEqual(fake.heartbeats, 0)

    def test_a_failure_after_the_heartbeat_closes_the_socket_and_stops_the_heartbeat_thread(self):
        fake = FakeConn([heartbeat()])
        L.MavLink.HEARTBEAT_PERIOD = 0.05
        ack, param = quick()
        try:
            with mock.patch("pymavlink.mavutil.mavlink_connection", return_value=fake), ack, param, \
                    mock.patch.object(L.MavLink, "_request", side_effect=RuntimeError("socket gone")):
                with self.assertRaises(RuntimeError):
                    L.MavLink("tcp:test:5760", timeout=0.5, settle=0.2)
            self.assertTrue(fake.closed)                                                # (it used to stay open: one more connection at every retry)
            self.assertTrue(self.wait_quiet(fake), "the heartbeat thread of the failed attempt is still sending")
        finally:
            L.MavLink.HEARTBEAT_PERIOD = 1.0

    def test_repeated_attempts_do_not_pile_up_threads(self):
        before = threading.active_count()
        for _ in range(6):
            fake = FakeConn([heartbeat()])
            L.MavLink.HEARTBEAT_PERIOD = 0.02
            ack, param = quick()
            try:
                with mock.patch("pymavlink.mavutil.mavlink_connection", return_value=fake), ack, param, \
                        mock.patch.object(L.MavLink, "_request", side_effect=RuntimeError("socket gone")):
                    with self.assertRaises(RuntimeError):
                        L.MavLink("tcp:test:5760", timeout=0.3, settle=0.1)
            finally:
                L.MavLink.HEARTBEAT_PERIOD = 1.0
        time.sleep(0.4)
        self.assertLessEqual(threading.active_count(), before + 1)


if __name__ == "__main__":
    unittest.main()
