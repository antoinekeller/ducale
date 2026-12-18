"""`look up / center / down`: the camera crop moves to the top, the middle or the bottom of the frame at the same zoom (ducale/geo/zoom.py look_view,
ducale/tools/camera.py), and agrees with what the video API can reach (platform/jetson/services/video-streaming/video-rtsp.py)."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from ducale.geo import zoom as zm
from ducale.devices.camera import DryRunCamera
from ducale.errors import ExecError
from ducale.commands import decode, encode, validate_calls
from ducale.tools.camera import _look_run


class FakeExecutor:
    def __init__(self, camera):
        self.camera, self.stopped = camera, []

    def require_camera(self):
        return self.camera

    def stop_tracking(self, reason):
        self.stopped.append(reason)


class Geometry(unittest.TestCase):
    def test_up_center_down_at_the_same_zoom_and_horizontal_position(self):
        up = zm.look_view((1000.0, 1080.0, 2.0), "up")
        self.assertEqual(up, (1000.0, 540.0, 2.0))                       # half the window height from the top edge: the crop touches it
        self.assertEqual(zm.look_view((1000.0, 300.0, 2.0), "center"), (1000.0, 1080.0, 2.0))
        self.assertEqual(zm.look_view((1000.0, 1080.0, 2.0), "down"), (1000.0, 1620.0, 2.0))

    def test_at_x1_there_is_nothing_to_move(self):
        for where in ("up", "center", "down"):
            self.assertEqual(zm.look_view((1920.0, 1080.0, 1.0), where)[1], 1080.0)

    def test_the_window_stays_inside_the_frame(self):
        for z in (1.0, 1.5, 3.0, 6.0):
            for where in ("up", "down"):
                _, cy, _ = zm.look_view((1920.0, 1080.0, z), where)
                half_h = zm.SRC_H / z / 2
                self.assertGreaterEqual(cy - half_h, -1e-9)
                self.assertLessEqual(cy + half_h, zm.SRC_H + 1e-9)

    def test_the_video_api_reaches_the_same_view(self):
        from _loader import load_video_rtsp
        vr = load_video_rtsp()
        if vr is None:
            self.skipTest("PyGObject/GStreamer not available")
        for z in (2.0, 3.0, 5.0):
            for where in ("up", "center", "down"):
                want = zm.look_view((1920.0, 1080.0, z), where)
                v = vr.View()
                v.at(0.0)
                v.set_target(*want, 0.0)
                got = v.at(1.0)
                for a, b in zip(want, got):
                    self.assertAlmostEqual(a, b, places=6, msg=(z, where))


class Tool(unittest.TestCase):
    def camera(self, zoom, cy=1080.0):
        cam = DryRunCamera()
        cam.zoom, cam.cy = zoom, cy
        return cam

    def test_the_crop_moves_and_the_zoom_stays(self):
        cam = self.camera(3.0)
        ex = FakeExecutor(cam)
        out = _look_run(ex, "up")
        self.assertIn("dry run", out)
        self.assertEqual((cam.zoom, cam.cx, cam.cy), (3.0, 1920.0, 360.0))      # the top edge at x3
        _look_run(ex, "down")
        self.assertEqual(cam.cy, 1800.0)
        _look_run(ex, "center")
        self.assertEqual((cam.zoom, cam.cy), (3.0, 1080.0))
        self.assertEqual(ex.stopped, ["another camera command"] * 3)             # a tracking in progress is let go

    def test_already_there_says_so_and_sends_nothing(self):
        cam = self.camera(3.0, cy=360.0)
        out = _look_run(FakeExecutor(cam), "up")
        self.assertIn("already looking up", out)
        self.assertEqual(cam.last_curl, "")

    def test_at_x1_it_says_to_zoom_in_first(self):
        out = _look_run(FakeExecutor(self.camera(1.0)), "down")
        self.assertIn("zoom in first", out)

    def test_no_camera_is_a_clear_error(self):
        class NoCamera(FakeExecutor):
            def require_camera(self):
                raise ExecError("no camera API configured")
        with self.assertRaises(ExecError):
            _look_run(NoCamera(None), "up")


class Language(unittest.TestCase):
    def test_the_compact_form_round_trips(self):
        for where in ("up", "center", "down"):
            call = {"fn": "look", "args": {"direction": where}}
            self.assertEqual(validate_calls({"calls": [call]}), [])
            self.assertEqual(encode([call]), f"look {where}")
            self.assertEqual(decode(f"look {where}")["calls"], [call])

    def test_a_wrong_direction_is_refused(self):
        self.assertTrue(validate_calls({"calls": [{"fn": "look", "args": {"direction": "left"}}]}))


if __name__ == "__main__":
    unittest.main()
