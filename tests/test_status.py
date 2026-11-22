"""The flight mode and the status in words (ducale/status.py), from what PX4 reports, and where they sit in the status bar."""
import os
import sys
import time
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ducale import status
from ducale.link import State


def st(**kw):
    return State(**kw)


class Words(unittest.TestCase):
    def test_modes_use_qgroundcontrols_words(self):
        for mode, word in (("MANUAL", "Manual"), ("ALTCTL", "Altitude"), ("POSCTL", "Position"), ("STABILIZED", "Stabilized"), ("ACRO", "Acro"),
                           ("OFFBOARD", "Offboard"), ("POSCTL.ORBIT", "Orbit"), ("AUTO.HOLD", "Hold"), ("AUTO.MISSION", "Mission"), ("AUTO.RTL", "Return"),
                           ("AUTO.LAND", "Land"), ("AUTO.TAKEOFF", "Takeoff"), ("AUTO.FOLLOW", "Follow")):
            self.assertEqual(status.mode_label(mode), word, mode)
        self.assertEqual(status.mode_label("MODE9"), "MODE9")                         # unknown: shown as it is
        self.assertEqual(status.mode_label("UNKNOWN"), "Unknown")

    def test_a_disarmed_vehicle_is_ready_to_fly_only_when_it_says_standby(self):
        self.assertEqual(status.status_label(st(armed=False, mav_state=3)), "Ready to fly")
        for state in (0, 1, 2):                                                       # uninitialised (pre-arm checks fail), booting, calibrating
            self.assertEqual(status.status_label(st(armed=False, mav_state=state)), "Not ready", state)
        self.assertEqual(status.status_label(st(armed=False)), "Disarmed")            # the autopilot does not report it: no claim

    def test_an_armed_vehicle_is_armed_taking_off_flying_landing_or_in_failsafe(self):
        self.assertEqual(status.status_label(st(armed=True, mav_state=4, landed_state=1)), "Armed")
        self.assertEqual(status.status_label(st(armed=True, mav_state=4, landed_state=3)), "Taking off")
        self.assertEqual(status.status_label(st(armed=True, mav_state=4, landed_state=2)), "Flying")
        self.assertEqual(status.status_label(st(armed=True, mav_state=4, landed_state=4)), "Landing")
        self.assertEqual(status.status_label(st(armed=True, mav_state=5, landed_state=2)), "Failsafe")
        self.assertEqual(status.status_label(st(armed=True, mav_state=6, landed_state=2)), "Failsafe")
        self.assertEqual(status.status_label(st(armed=True, airborne=True)), "Flying")        # no landed state reported: airborne decides
        self.assertEqual(status.status_label(st(armed=True)), "Armed")

    def test_the_label_joins_them_and_leaves_out_a_ready_mode_that_adds_nothing(self):
        self.assertEqual(status.label(st(mode="POSCTL", armed=False, mav_state=3)), "Position · Ready to fly")
        self.assertEqual(status.label(st(mode="AUTO.HOLD", armed=True, mav_state=4, landed_state=2)), "Hold · Flying")
        self.assertEqual(status.label(st(mode="POSCTL.ORBIT", armed=True, mav_state=4, landed_state=2)), "Orbit · Flying")
        self.assertEqual(status.label(st(mode="STABILIZED", armed=False, mav_state=0)), "Stabilized · Not ready")
        self.assertEqual(status.label(st(mode="AUTO.READY", armed=False, mav_state=3)), "Ready to fly")


class FromTheVehicle(unittest.TestCase):
    def test_the_link_reports_the_system_status_and_the_landed_state(self):
        from test_link_connect import FakeConn, heartbeat, msg, quick
        from ducale import link as L
        hb = heartbeat()
        hb.system_status, hb.base_mode = 4, 128                                       # active, armed
        script = [hb, msg("EXTENDED_SYS_STATE", landed_state=2, vtol_state=0), msg("ATTITUDE", roll=0.0, pitch=0.0, yaw=0.0),
                  msg("GLOBAL_POSITION_INT", lat=int(47.4e7), lon=int(8.5e7), alt=500000, relative_alt=10000, hdg=0, vz=0)]
        fake = FakeConn(script)
        ack, param = quick()
        with mock.patch("pymavlink.mavutil.mavlink_connection", return_value=fake), ack, param:
            L.MavLink.HEARTBEAT_PERIOD = 0.05
            try:
                link = L.MavLink("tcp:test:5760", timeout=0.5, settle=0.3)
            finally:
                L.MavLink.HEARTBEAT_PERIOD = 1.0
        try:
            s = link.state()
            self.assertEqual((s.armed, s.mav_state, s.landed_state, s.mode), (True, 4, 2, "AUTO.HOLD"))
            self.assertEqual(status.label(s), "Hold · Flying")
        finally:
            link.close()


try:
    from textual.widgets import Static
    from test_tui import make_app, submit
except ImportError:                      # pragma: no cover
    make_app = None


@unittest.skipIf(make_app is None, "textual not installed")
class InTheBar(unittest.IsolatedAsyncioTestCase):
    async def bar(self, app):
        return str(app.query_one("#status", Static).render())

    async def test_the_mode_and_status_sit_right_after_the_battery_and_follow_the_vehicle(self):
        app, link = make_app()
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            self.assertIn("battery 100% 16.2 V │ Ready to fly │ GPS", await self.bar(app))
            await submit(app, pilot, "take off")
            await pilot.pause(0.6)
            bar = await self.bar(app)
            self.assertIn("battery 100% 16.2 V │ Hold · Flying │ GPS", bar)
            self.assertNotIn("ARMED", bar)                                           # the old prefix and the raw mode name are gone
            self.assertNotIn("AUTO.", bar)

    async def test_a_vehicle_that_is_not_ready_says_so(self):
        app, link = make_app()
        link.s.mav_state, link.s.mode = 0, "STABILIZED"
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            self.assertIn("battery 100% 16.2 V │ Stabilized · Not ready │ GPS", await self.bar(app))


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(make_app is None, "textual not installed")
class TheVlmOnlyWhenItIsNotWorking(unittest.IsolatedAsyncioTestCase):
    async def test_the_vlm_is_named_when_it_is_loading_or_down_and_silent_when_ready(self):
        app, link = make_app()
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.5)
            for state, shown in (("ready", False), ("dry-run", False), ("loading", True), ("failed", True), ("camera unreachable", True)):
                app.info["vlm"] = state
                bar = app._status_text()
                self.assertEqual(f"VLM {state}" in bar, shown, (state, bar))
            self.assertNotIn("hdg", bar)
