"""Tests for platform/jetson/services/clock-sync/clock-sync.py (stdlib only, no Jetson, no pymavlink)."""
import importlib.util
import os
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "clock_sync", os.path.join(HERE, "..", "platform", "jetson", "services", "clock-sync", "clock-sync.py"))
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

NOW = 1796000000.0                       # a real time (2026): what the Jetson thinks it is, unless a test says otherwise
PX4 = (1, 1)


def msg(kind, src=PX4, **fields):
    return types.SimpleNamespace(get_type=lambda: kind, get_srcSystem=lambda: src[0], get_srcComponent=lambda: src[1], **fields)


def heartbeat(src=PX4, autopilot=12, mtype=2):
    return msg("HEARTBEAT", src, autopilot=autopilot, type=mtype)


def fix(n=3, src=PX4):
    return msg("GPS_RAW_INT", src, fix_type=n)


def sys_time(unix, src=PX4):
    return msg("SYSTEM_TIME", src, time_unix_usec=int(unix * 1e6))


class Rig:
    """A Watcher with a fake clock, a fake network state and recorders for what it did."""

    def __init__(self, ntp=False, **kw):
        self.t, self.set_to, self.restarts = NOW, [], 0
        self.w = cs.Watcher(set_clock=self.set_to.append, restart=self.bump, ntp=lambda: ntp, now=lambda: self.t, **kw)

    def bump(self):
        self.restarts += 1

    def ready(self):
        self.w.feed(heartbeat())
        self.w.feed(fix())
        return self


class Decisions(unittest.TestCase):
    def test_a_clock_40_minutes_slow_is_stepped_and_the_logger_restarted(self):
        r = Rig().ready()
        res = r.w.feed(sys_time(NOW + 2394))
        self.assertEqual(res[0], "set+logger")
        self.assertAlmostEqual(res[1], 2394)
        self.assertEqual(r.set_to, [NOW + 2394])
        self.assertEqual(r.restarts, 1)

    def test_a_clock_that_is_fast_is_stepped_back(self):
        r = Rig().ready()
        self.assertEqual(r.w.feed(sys_time(NOW - 600))[0], "set+logger")
        self.assertEqual(r.set_to, [NOW - 600])

    def test_a_small_step_does_not_restart_the_logger(self):
        r = Rig().ready()
        self.assertEqual(r.w.feed(sys_time(NOW + 10))[0], "set")
        self.assertEqual(r.restarts, 0)

    def test_within_the_threshold_nothing_is_done(self):
        r = Rig().ready()
        self.assertEqual(r.w.feed(sys_time(NOW + 2))[0], "ok")
        self.assertEqual(r.set_to, [])

    def test_when_the_network_set_the_clock_nothing_is_done(self):
        r = Rig(ntp=True).ready()
        self.assertEqual(r.w.feed(sys_time(NOW + 2394)), ("ntp", 0.0))
        self.assertEqual(r.set_to, [])


class Trust(unittest.TestCase):
    def test_an_uptime_clock_is_not_a_time(self):
        r = Rig().ready()
        self.assertIsNone(r.w.feed(sys_time(65.9)))
        self.assertEqual(r.set_to, [])

    def test_no_3d_fix_no_time(self):
        r = Rig()
        r.w.feed(heartbeat())
        r.w.feed(fix(2))
        self.assertIsNone(r.w.feed(sys_time(NOW + 2394)))
        self.assertEqual(r.set_to, [])

    def test_nothing_before_the_autopilot_heartbeat(self):
        r = Rig()
        r.w.feed(fix())
        self.assertIsNone(r.w.feed(sys_time(NOW + 2394)))

    def test_a_ground_station_is_not_the_autopilot(self):
        r = Rig()
        r.w.feed(heartbeat(src=(255, 190), autopilot=8, mtype=6))
        r.w.feed(fix(src=(255, 190)))
        self.assertIsNone(r.w.feed(sys_time(NOW + 2394, src=(255, 190))))

    def test_another_component_is_ignored(self):
        r = Rig().ready()
        self.assertIsNone(r.w.feed(sys_time(NOW + 2394, src=(1, 100))))
        self.assertEqual(r.set_to, [])


class Rechecking(unittest.TestCase):
    def test_the_next_time_message_is_ignored_until_the_recheck_delay_has_passed(self):
        r = Rig(recheck=600).ready()
        self.assertEqual(r.w.feed(sys_time(NOW + 100))[0], "set+logger")
        r.t += 30
        self.assertIsNone(r.w.feed(sys_time(NOW + 130 + 500)))     # would be a step, but too soon
        r.t += 600
        self.assertEqual(r.w.feed(sys_time(r.t + 20))[0], "set")   # drifted 20 s since: corrected, no logger restart
        self.assertEqual(r.restarts, 1)


class Helpers(unittest.TestCase):
    def test_ntp_state_is_read_from_timedatectl(self):
        run = lambda out: (lambda *a, **k: types.SimpleNamespace(stdout=out))     # noqa: E731
        self.assertTrue(cs.ntp_synchronised(run("yes\n")))
        self.assertFalse(cs.ntp_synchronised(run("no\n")))

    def test_a_missing_timedatectl_means_not_synchronised(self):
        def boom(*a, **k):
            raise FileNotFoundError("timedatectl")
        self.assertFalse(cs.ntp_synchronised(boom))

    def test_the_description(self):
        self.assertEqual(cs.describe(2394), "39 min 54 s slow")
        self.assertEqual(cs.describe(-30), "30 s fast")


class Unit(unittest.TestCase):
    def test_root_can_import_pymavlink(self):
        """The service runs as root, pymavlink is installed for nano: the unit must point root at nano's site-packages
        (without it the service crash-looped on the Jetson: ModuleNotFoundError)."""
        with open(os.path.join(HERE, "..", "platform", "jetson", "services", "clock-sync", "clock-sync.service")) as f:
            unit = f.read()
        self.assertIn("Environment=PYTHONPATH=/home/nano/.local/lib/python3.10/site-packages", unit)


if __name__ == "__main__":
    unittest.main()
