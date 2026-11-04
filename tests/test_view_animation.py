"""Tests for the View animation in services/video-streaming/video-rtsp.py.

Needs PyGObject + GStreamer to import the module (skipped otherwise); no camera.
"""
import importlib.util
import math
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import gi
    _real_require = gi.require_version
    gi.require_version = lambda ns, v: None if ns == "GstRtspServer" else _real_require(ns, v)
    import gi.repository
    gi.repository.GstRtspServer = types.SimpleNamespace(
        RTSPMediaFactory=object, RTSPSuspendMode=None, RTSPServer=object)
    os.environ["VIEW_API_PORT"] = "0"
    spec = importlib.util.spec_from_file_location(
        "video_rtsp", os.path.join(HERE, "..", "services", "video-streaming", "video-rtsp.py"))
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)
except Exception as e:                      # pragma: no cover
    vr = None
    _why = str(e)


def smoothstep(u):
    return u * u * (3 - 2 * u)


@unittest.skipIf(vr is None, "PyGObject/GStreamer not available")
class Animation(unittest.TestCase):
    def new(self):
        v = vr.View()
        v.at(0.0)
        return v

    def go(self, v, t, cx, cy, zoom, dur):
        v.set_target(cx, cy, zoom, dur)
        return v.at(t)

    def test_from_rest_is_smoothstep(self):
        v = self.new()
        self.go(v, 0.0, 1920, 1080, 1.0, 2.0)
        z0, z1 = math.log(3.0), math.log(1.0)
        for t in (0.25, 0.5, 1.0, 1.5, 1.9):
            _, _, z = v.at(t)
            self.assertAlmostEqual(math.log(z), z0 + (z1 - z0) * smoothstep(t / 2.0), places=9)

    def test_ends_exactly_at_rest(self):
        v = self.new()
        self.go(v, 0.0, 3000, 500, 5.0, 2.0)
        cx, cy, z = v.at(2.0)
        self.assertAlmostEqual(z, 5.0, places=9)
        self.assertAlmostEqual(cx, 3000, places=6)
        self.assertEqual(v._velocity(2.0), (0.0, 0.0, 0.0))
        self.assertEqual(v.at(10.0), (cx, cy, z))

    def speed(self, v, t, dt=0.02):
        a, b = v.at(t - dt), v.at(t + dt)      # evaluation only; no pending left
        return abs(math.log(b[2]) - math.log(a[2])) / (2 * dt)

    def test_retarget_mid_motion_keeps_speed(self):
        """The bug: a second target set during the first move used to start from
        rest (speed drops to 0, then ramps up again)."""
        v = self.new()
        self.go(v, 0.0, 1850, 1160, 4.5, 4.3)          # first move, long
        before = self.speed(v, 2.38)
        self.go(v, 2.4, 1850, 1160, 6.0, 2.0)          # retarget while moving
        after = self.speed(v, 2.42)
        self.assertGreater(before, 0.1)
        self.assertGreater(after, 0.85 * before)       # no stop
        speeds = [self.speed(v, 2.4 + 0.1 * k) for k in range(1, 19)]
        self.assertGreater(min(speeds[:12]), 0.5 * before)   # never close to stopping
        self.assertAlmostEqual(v.at(4.4)[2], 6.0, places=6)  # and arrives

    def test_retarget_after_finish_starts_from_rest(self):
        v = self.new()
        self.go(v, 0.0, 1920, 1080, 4.0, 1.0)
        v.at(1.5)                                       # finished
        self.go(v, 3.0, 1920, 1080, 6.0, 2.0)
        self.assertLess(self.speed(v, 3.01, 0.005), 0.05)

    def test_zoom_never_leaves_range(self):
        v = self.new()
        self.go(v, 0.0, 1920, 1080, 6.0, 0.4)          # fast approach to the limit
        self.go(v, 0.2, 1920, 1080, 6.0, 0.4)          # retarget at speed: would overshoot
        for k in range(0, 40):
            z = v.at(0.2 + 0.02 * k)[2]
            self.assertTrue(1.0 - 1e-9 <= z <= 6.0 + 1e-9, z)

    def test_instant_and_snap(self):
        v = self.new()
        self.assertEqual(self.go(v, 1.0, 1000, 600, 2.0, 0.0)[2], 2.0)
        self.go(v, 1.1, 1920, 1080, 6.0, 3.0)
        v.at(2.0)
        v.snap()
        self.assertEqual(v._velocity(2.5), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(v.at(5.0)[2], 6.0)

    def test_centre_follows_too(self):
        v = self.new()
        self.go(v, 0.0, 1000, 500, 3.0, 2.0)
        cx, cy, _ = v.at(1.0)
        self.assertAlmostEqual(cx, (1920 + 1000) / 2, delta=1)   # halfway at u=0.5
        self.assertAlmostEqual(cy, (1080 + 500) / 2, delta=1)


if __name__ == "__main__":
    unittest.main()
