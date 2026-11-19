"""ducale/geolocate.py: from a pixel to a latitude and longitude on a flat ground. Hand-computed cases check the signs (tilt, pitch, roll, heading),
a round trip through an independent forward projection (cv2.fisheye) checks the chain, and the camera model file is kept equal to the calibration."""
import json
import math
import os
import random
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale import geolocate as g
from ducale.geometry import ne_between
from ducale.link import State

try:
    import cv2
    import numpy as np
except ImportError:                      # pragma: no cover
    cv2 = None

MODEL = g.load_model()
K = MODEL["intrinsics"]["camera_matrix"]
CX, CY = K[0][2], K[1][2]


def pose(**kw):
    base = dict(lat=47.0, lon=8.0, rel_alt=10.0, heading=0.0, roll=0.0, pitch=0.0)
    base.update(kw)
    return State(**base)


class Signs(unittest.TestCase):
    def test_the_principal_point_of_a_camera_tilted_20_degrees_hits_the_ground_at_height_over_tan_20(self):
        r = g.locate((CX, CY), pose(), MODEL)
        self.assertAlmostEqual(r["distance_m"], 10 / math.tan(math.radians(20)), places=6)
        self.assertAlmostEqual(r["depression_deg"], 20.0, places=6)
        self.assertAlmostEqual(r["bearing_deg"], 0.0, places=6)
        self.assertAlmostEqual(r["east_m"], 0.0, places=6)
        self.assertAlmostEqual(r["range_m"], 10 / math.sin(math.radians(20)), places=6)

    def test_the_point_lands_where_the_nose_points(self):
        for heading, expect in ((0, "N"), (90, "E"), (180, "S"), (270, "W")):
            r = g.locate((CX, CY), pose(heading=heading), MODEL)
            self.assertEqual(g.compass(r["bearing_deg"]), expect, heading)
            self.assertAlmostEqual(r["bearing_deg"], heading, places=6)

    def test_a_pixel_to_the_right_is_to_the_right_of_the_nose_and_lower_is_closer(self):
        right = g.locate((CX + 600, CY), pose(), MODEL)
        left = g.locate((CX - 600, CY), pose(), MODEL)
        self.assertGreater(right["east_m"], 0)
        self.assertLess(left["east_m"], 0)
        self.assertAlmostEqual(right["east_m"], -left["east_m"], places=6)          # symmetric
        low = g.locate((CX, CY + 400), pose(), MODEL)
        high = g.locate((CX, CY - 400), pose(), MODEL)
        self.assertLess(low["distance_m"], g.locate((CX, CY), pose(), MODEL)["distance_m"])
        self.assertGreater(high["distance_m"], g.locate((CX, CY), pose(), MODEL)["distance_m"])
        east = g.locate((CX + 600, CY), pose(heading=90), MODEL)                    # facing east, right of the nose is south
        self.assertLess(east["north_m"], 0)

    def test_nose_up_looks_farther_and_roll_right_makes_a_down_looking_camera_look_left(self):
        flat = g.locate((CX, CY), pose(), MODEL)["distance_m"]
        up = g.locate((CX, CY), pose(pitch=5), MODEL)
        self.assertAlmostEqual(up["depression_deg"], 15.0, places=6)
        self.assertGreater(up["distance_m"], flat)
        self.assertAlmostEqual(g.locate((CX, CY), pose(pitch=-5), MODEL)["depression_deg"], 25.0, places=6)
        rolled = g.locate((CX, CY), pose(roll=10), MODEL)       # right wing down (clockwise seen from behind): the belly, and the camera
        self.assertLess(rolled["east_m"], -1.0)                  # that looks down from it, swing to the LEFT, as the pilot's feet do
        self.assertAlmostEqual(g.locate((CX, CY), pose(roll=-10), MODEL)["east_m"], -rolled["east_m"], places=6)

    def test_the_mount_offsets_move_the_view_the_same_way(self):
        import copy
        m = copy.deepcopy(MODEL)
        m["mount"].update(pitch_down_deg=45.0)
        self.assertAlmostEqual(g.locate((CX, CY), pose(), m)["distance_m"], 10.0, places=6)         # 45 degrees: as far as it is high
        m["mount"].update(pitch_down_deg=20.0, yaw_deg=10.0)
        self.assertAlmostEqual(g.locate((CX, CY), pose(), m)["bearing_deg"], 10.0, delta=0.5)       # to the right of the nose
        m["mount"].update(yaw_deg=0.0, roll_deg=10.0)             # a roll about the optical axis turns the picture: the centre stays, the rest moves
        self.assertAlmostEqual(g.locate((CX, CY), pose(), m)["east_m"], 0.0, places=6)
        self.assertNotAlmostEqual(g.locate((CX + 800, CY), pose(), m)["east_m"], g.locate((CX + 800, CY), pose(), MODEL)["east_m"], delta=0.5)

    def test_the_latitude_and_longitude_are_the_drones_plus_the_offset(self):
        r = g.locate((CX, CY), pose(heading=90, lat=48.5, lon=2.3), MODEL)
        n, e = ne_between(48.5, 2.3, r["lat"], r["lon"])
        self.assertAlmostEqual(n, 0.0, delta=1e-3)
        self.assertAlmostEqual(e, r["distance_m"], delta=1e-3)

    def test_the_azimuth_is_relative_to_the_nose_and_the_bearing_is_the_heading_plus_it(self):
        for heading in (0.0, 15.9, 200.0, 350.0):
            for dx in (-700, 0, 650):
                r = g.locate((CX + dx, CY), pose(heading=heading), MODEL)
                self.assertAlmostEqual(((heading + r["azimuth_deg"]) % 360.0), r["bearing_deg"] % 360.0, places=6)
                if dx:
                    self.assertEqual(r["azimuth_deg"] > 0, dx > 0)                    # to the right of the image = to the right of the nose
                else:
                    self.assertAlmostEqual(r["azimuth_deg"], 0.0, places=6)
                self.assertEqual(r["pixel"], (CX + dx, CY))

    def test_the_uncertainty_grows_toward_the_horizon(self):
        near = g.locate((CX, CY + 500), pose(), MODEL)
        far = g.locate((CX, CY - 300), pose(), MODEL)
        self.assertGreater(far["sigma_m"], near["sigma_m"])
        self.assertGreater(near["sigma_m"], g.SIGMA_GNSS_M)


class Refusals(unittest.TestCase):
    def test_nothing_to_say_on_the_ground_above_the_horizon_or_without_gps(self):
        with self.assertRaisesRegex(ValueError, "too low"):
            g.locate((CX, CY), pose(rel_alt=0.2), MODEL)
        with self.assertRaisesRegex(ValueError, "above the horizon"):
            g.locate((CX, 0), pose(), MODEL)                                        # the top of the image looks above the horizon at 20 degrees
        with self.assertRaisesRegex(ValueError, "no GPS"):
            g.locate((CX, CY), pose(lat=float("nan")), MODEL)


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class RoundTrip(unittest.TestCase):
    def project(self, north, east, p):
        """The pixel where a ground point (north, east of the drone) appears: the chain run backwards, the lens by cv2.fisheye."""
        v_ned = (north, east, p.rel_alt)                                           # from the camera to the ground point (down is positive)
        r_nb = np.array(g.body_to_ned(p.roll, p.pitch, p.heading))
        r_bc = np.array(g.camera_to_body(MODEL["mount"]))
        cam = r_bc.T @ (r_nb.T @ np.array(v_ned))
        assert cam[2] > 0
        Kn = np.array(K)
        D = np.array(MODEL["intrinsics"]["dist_coeffs"], np.float64).reshape(4, 1)
        px, _ = cv2.fisheye.projectPoints(cam.reshape(1, 1, 3), np.zeros(3), np.zeros(3), Kn, D)
        return float(px[0, 0, 0]), float(px[0, 0, 1])

    def test_a_ground_point_seen_by_the_camera_is_found_again_from_its_pixel(self):
        rnd = random.Random(4)
        n_ok = 0
        for _ in range(400):
            p = pose(rel_alt=rnd.uniform(2, 40), heading=rnd.uniform(0, 360), roll=rnd.uniform(-15, 15), pitch=rnd.uniform(-15, 15))
            north, east = rnd.uniform(-60, 60), rnd.uniform(-60, 60)
            try:
                u, v = self.project(north, east, p)
            except AssertionError:
                continue                                                           # behind the camera
            if not (0 <= u < 3840 and 0 <= v < 2160):
                continue                                                           # outside the picture
            try:
                r = g.locate((u, v), p, MODEL)
            except ValueError:
                continue                                                           # too near the horizon to place
            self.assertAlmostEqual(r["north_m"], north, delta=1e-4)
            self.assertAlmostEqual(r["east_m"], east, delta=1e-4)
            n_ok += 1
        self.assertGreater(n_ok, 40)                                               # the loop really tested something

    def test_the_lens_inverse_matches_opencvs(self):
        rnd = random.Random(5)
        D = np.array(MODEL["intrinsics"]["dist_coeffs"], np.float64).reshape(4, 1)
        for _ in range(200):
            u, v = rnd.uniform(0, 3840), rnd.uniform(0, 2160)
            x, y, z = g.pixel_to_camera_ray(u, v, MODEL)
            und = cv2.fisheye.undistortPoints(np.array([[[u, v]]], np.float64), np.array(K), D).reshape(2)
            self.assertAlmostEqual(x / z, und[0], places=7)
            self.assertAlmostEqual(y / z, und[1], places=7)
            self.assertAlmostEqual(x * x + y * y + z * z, 1.0, places=9)


class ModelFile(unittest.TestCase):
    def test_the_intrinsics_are_the_calibrations_and_the_mount_is_20_degrees_down(self):
        with open(os.path.join(ROOT, "tools", "calibration", "intrinsics_3840x2160.json")) as f:
            cal = json.load(f)
        self.assertEqual(MODEL["intrinsics"]["camera_matrix"], cal["camera_matrix"])
        self.assertEqual(MODEL["intrinsics"]["dist_coeffs"], cal["dist_coeffs"])
        self.assertEqual(MODEL["intrinsics"]["image_size"], [3840, 2160])
        self.assertEqual(MODEL["mount"]["pitch_down_deg"], 20.0)

    def test_describe_is_one_readable_line(self):
        r = g.locate((CX, CY), pose(), MODEL)
        line = g.describe(r, "the person")
        self.assertRegex(line, r"^the person: 47\.0002\d+, 8\.000000  \(27\.5 m away, bearing 000° N, ±\d\.\d m\)$")


class FakeCamera:
    """A camera API that sees one object whose box in the picture is given (source pixels)."""
    is_dry_run = False
    last_curl = "curl ..."

    def __init__(self, boxes, outside_view=False):
        self.boxes, self.outside_view, self.sources, self.views = boxes, outside_view, [], []

    def encode(self, source="full"):
        self.sources.append(source)
        return {"image_id": len(self.sources), "timings_s": {"encode": 1.0}}

    def detect(self, target, image_id):
        found = [] if (self.outside_view and self.sources[-1] == "view") else self.boxes
        return {"target": target.replace("the ", ""), "found": len(found),
                "boxes": [dict(zip(("x0", "y0", "x1", "y1"), b)) for b in found]}

    def set_view(self, *a):
        self.views.append(a)
        return {}

    def settle(self):
        pass


class Model:
    def translate(self, text):
        return "localize the person"


@unittest.skipIf(cv2 is None, "opencv-python not installed")
class Tool(unittest.TestCase):
    """`localize the person` end to end: a ground point is projected to a pixel (cv2.fisheye), the box is drawn around it, the plan finds it again."""

    def run_plan(self, camera, **state):
        from ducale.agent import Agent
        from ducale.executor import Executor
        from ducale.link import DryRunLink
        from ducale.safety import Limits
        s = State(lat=47.0, lon=8.0, alt_amsl=500.0, rel_alt=10.0, heading=30.0, armed=True, airborne=True, gps_fix=3, sats=12,
                  home_lat=47.0, home_lon=8.0, mode="AUTO.HOLD")
        for k, v in state.items():
            setattr(s, k, v)
        link = DryRunLink(s, echo=False)
        return list(Agent(Model(), link, Executor(link, camera), Limits()).handle("x"))

    def box_around(self, north, east, p, w=120, h=300):
        rt = RoundTrip()
        u, v = rt.project(north, east, p)
        return (u - w / 2, v - h, u + w / 2, v)                                    # the feet at the bottom middle

    def test_the_person_is_placed_where_the_ground_point_was(self):
        from ducale.events import StepFailed, StepFinished
        p = pose(heading=30.0)
        box = self.box_around(18.0, -2.5, p)
        events = self.run_plan(FakeCamera([box]))
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        plan = next(e for e in events if type(e).__name__ == "Plan")
        self.assertEqual(plan.steps, ["grab and encode the current view", "detect 'the person' in it", "compute where 'the person' is on the ground"])
        last = [e for e in events if isinstance(e, StepFinished)][-1].result
        lat, lon = g.offset_latlon(47.0, 8.0, 18.0, -2.5)
        self.assertIn(f"{lat:.6f}, {lon:.6f}", last)                                # to the micro-degree: 11 cm
        self.assertIn("'person':", last)
        self.assertIn("flat ground at the height of home, drone 10.0 m up, camera tilted down 20°", last)
        self.assertRegex(last, r"looks \d+° to the (right|left) of the nose and \d+° below the horizon; drone heading 30°, roll \+0\.0°, pitch \+0\.0°")

    def test_the_object_point_can_be_the_middle_of_the_box_instead_of_its_feet(self):
        import json
        from unittest import mock
        from ducale.events import StepFinished
        p = pose(heading=30.0)
        box = self.box_around(18.0, -2.5, p)                                        # 300 px tall: the middle is 150 px above the feet
        feet = [e for e in self.run_plan(FakeCamera([box])) if isinstance(e, StepFinished)][-1].result
        model = json.loads(json.dumps(MODEL))
        model["object_point"] = "center"
        with mock.patch.object(g, "load_model", return_value=model):
            middle = [e for e in self.run_plan(FakeCamera([box])) if isinstance(e, StepFinished)][-1].result
        import re
        d = lambda t: float(re.search(r"\(([\d.]+) m away", t).group(1))
        self.assertAlmostEqual(d(feet), math.hypot(18.0, 2.5), delta=0.1)
        self.assertGreater(d(middle), d(feet) + 0.5)                                # the ray through the middle of the body lands farther

    def test_the_nearest_of_several_is_first_and_the_camera_never_moves(self):
        from ducale.events import StepFinished
        p = pose(heading=30.0)
        cam = FakeCamera([self.box_around(40.0, 5.0, p), self.box_around(15.0, -1.0, p)])
        events = self.run_plan(cam)
        last = [l.strip() for l in [e for e in events if isinstance(e, StepFinished)][-1].result.splitlines()]
        self.assertTrue(last[0].startswith("nearest 'person':"))
        n1, e1 = g.offset_latlon(47.0, 8.0, 15.0, -1.0)
        self.assertIn(f"{n1:.6f}, {e1:.6f}", last[0])
        self.assertTrue(last[1].startswith("2: "))
        self.assertEqual(cam.views, [])

    def test_not_in_the_view_it_looks_in_the_whole_field_of_view(self):
        from ducale.events import StepFailed
        p = pose(heading=30.0)
        cam = FakeCamera([self.box_around(18.0, -2.5, p)], outside_view=True)
        events = self.run_plan(cam)
        self.assertFalse([e for e in events if isinstance(e, StepFailed)])
        self.assertEqual(cam.sources, ["view", "full"])
        self.assertEqual(len([e for e in events if type(e).__name__ == "StepFinished"]), 5)

    def test_a_drone_on_the_ground_or_a_flying_one_without_gps_is_told_why(self):
        from ducale.events import StepFailed, Unsafe
        p = pose(heading=30.0)
        box = self.box_around(18.0, -2.5, p)
        events = self.run_plan(FakeCamera([box]), airborne=False, rel_alt=0.0)
        self.assertEqual([type(e).__name__ for e in events][-1], "Unsafe")            # the gate: not flying
        events = self.run_plan(FakeCamera([box]), lat=float("nan"), lon=float("nan"))
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertTrue(failed and "no GPS" in failed[0].error)

    def test_the_top_of_the_picture_is_above_the_horizon_and_refused(self):
        from ducale.events import StepFailed
        events = self.run_plan(FakeCamera([(1800, 0, 1900, 40)]))                   # the feet at pixel y = 40: above the horizon at 20 degrees down
        failed = [e for e in events if isinstance(e, StepFailed)]
        self.assertTrue(failed and "horizon" in failed[0].error)

    def test_it_needs_the_drone_connected_but_does_not_stop_a_tracking(self):
        from ducale.registry import TOOLS
        self.assertTrue(TOOLS["localize"].needs_vehicle)
        self.assertTrue(TOOLS["localize"].needs_camera)
        self.assertTrue(TOOLS["localize"].needs_airborne)
        from ducale.executor import Executor
        from ducale.link import DryRunLink
        stopped = []
        link = DryRunLink(State(lat=47.0, lon=8.0, rel_alt=10.0, airborne=True, armed=True, home_lat=47.0, home_lon=8.0), echo=False)
        ex = Executor(link, FakeCamera([self.box_around(18.0, -2.5, pose())]))
        ex.stop_tracking = lambda reason="": stopped.append(reason)
        from ducale.tools.camera import _localize_run
        _localize_run(ex, "the person")
        self.assertEqual(stopped, [])


if __name__ == "__main__":
    unittest.main()
