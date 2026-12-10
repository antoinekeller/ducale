"""scripts/imu_pose_guide.py: the tilt of a calibration side, from the numbers of the real QGC calibration of 2026-12-10."""
import importlib.util
import os
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("imu_pose_guide", os.path.join(HERE, "..", "scripts", "imu_pose_guide.py"))
pg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pg)


def hold(v, n=14, noise=0.01):
    return np.array(v) + np.random.default_rng(1).normal(0, noise, (n, 3))


class PoseGuide(unittest.TestCase):
    def test_a_clean_side_is_ok(self):
        side, tilt, still, _ = pg.pose_report(hold([9.634, -0.571, -0.276]))
        self.assertEqual(side, "x+")
        self.assertLess(tilt, pg.TILT_OK)
        self.assertTrue(still)

    def test_the_tilted_sides_of_the_qgc_calibration_are_caught(self):
        for v, side in (([-9.275, 0.569, -3.199], "x-"), ([-0.664, -9.426, -3.365], "y-"), ([9.443, -1.198, -3.077], "x+"), ([0.594, 9.304, -2.791], "y+")):
            s, tilt, _, off = pg.pose_report(hold(v))
            self.assertEqual(s, side)
            self.assertGreater(tilt, 15)               # 17-20 degrees in the real log
            self.assertIn("tilted", pg.line((s, tilt, True, off)))

    def test_down_and_up(self):
        self.assertEqual(pg.pose_report(hold([0.237, 0.218, -10.245]))[0], "z-")
        self.assertEqual(pg.pose_report(hold([0.132, 1.251, 9.574]))[0], "z+")

    def test_moving_is_not_still(self):
        wobble = np.random.default_rng(2).normal(0, 1.0, (14, 3)) + [0, 0, -9.8]
        self.assertFalse(pg.pose_report(wobble)[2])


if __name__ == "__main__":
    unittest.main()
