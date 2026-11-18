"""tools/calibration/checkerboard.py: the board it draws is one OpenCV accepts, pixel-exact, with a white margin."""
import importlib.util
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import cv2
    import numpy as np
    spec = importlib.util.spec_from_file_location("checkerboard", os.path.join(HERE, "..", "tools", "calibration", "checkerboard.py"))
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)
except ImportError:                      # pragma: no cover
    cb = None


@unittest.skipIf(cb is None, "opencv-python not installed")
class Checkerboard(unittest.TestCase):
    def test_opencv_finds_every_inner_corner_and_the_geometry_is_exact(self):
        img, (x0, y0) = cb.make_board(9, 6, 120, 1920, 1080)
        self.assertEqual(img.shape, (1080, 1920))
        ok, corners = cv2.findChessboardCorners(img, (9, 6))
        self.assertTrue(ok)
        self.assertEqual(len(corners), 54)
        self.assertEqual((x0, y0), (360, 120))
        c = corners.reshape(9 * 6, 2)                      # corners are one square apart, whatever the scale
        self.assertAlmostEqual(float(np.median(np.diff(c[:9, 0]))), 120.0, delta=0.5)
        self.assertEqual(set(np.unique(img)), {0, 255})    # no grey: nothing was scaled or smoothed
        self.assertTrue((img[:y0] == 255).all() and (img[:, :x0] == 255).all())    # the margin is white

    def test_a_board_that_does_not_fit_is_refused(self):
        with self.assertRaises(SystemExit):
            cb.make_board(9, 6, 160, 1920, 1080)

    def test_default_square_is_the_largest_that_fits_with_a_margin(self):
        out = os.path.join(os.environ.get("TMPDIR", "/tmp"), "cb_test.png")
        cb.main(["--screen", "1920x1080", "--screen-mm", "520x290", "--out", out])
        import json
        meta = json.load(open(os.path.splitext(out)[0] + ".json"))
        self.assertEqual((meta["square_px"], meta["square_mm_nominal"]), (120, 32.5))
        os.remove(out)
        os.remove(os.path.splitext(out)[0] + ".json")


if __name__ == "__main__":
    unittest.main()
