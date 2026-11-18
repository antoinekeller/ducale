"""tools/calibration/calibrate.py on views simulated with a known camera: the intrinsics come back, and the model chosen is the small one that is enough."""
import importlib.util
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import cv2
    import numpy as np
    spec = importlib.util.spec_from_file_location("calibrate", os.path.join(HERE, "..", "tools", "calibration", "calibrate.py"))
    cal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cal)
except ImportError:                      # pragma: no cover
    cal = None

SIZE = (3840, 2160)
K_TRUE = np.array([[1430.0, 0, 1845.0], [0, 1430.0, 1030.0], [0, 0, 1]]) if cal else None


def simulate(dist, n=36, noise=0.25, seed=3):
    """n views of a 9x6 board seen by K_TRUE with `dist` (OpenCV order), corners perturbed by `noise` pixels."""
    rng = np.random.default_rng(seed)
    obj = cal.board_points(9, 6).astype(np.float64)
    objs, imgs = [], []
    while len(imgs) < n:
        rv = rng.normal(0, 0.35, 3)
        tv = np.array([rng.uniform(-6, 2), rng.uniform(-4, 1), rng.uniform(14, 30)])
        p, _ = cv2.projectPoints(obj - [4, 2.5, 0], rv, tv, K_TRUE, np.array(dist, np.float64))
        p = p.reshape(-1, 2)
        if p[:, 0].min() > 20 and p[:, 0].max() < SIZE[0] - 20 and p[:, 1].min() > 20 and p[:, 1].max() < SIZE[1] - 20:
            objs.append(obj)
            imgs.append(p + rng.normal(0, noise, p.shape))
    return np.array(objs), np.array(imgs)


@unittest.skipIf(cal is None, "opencv-python not installed")
class Calibrate(unittest.TestCase):
    def test_a_lens_with_k1_and_k2_is_recovered_and_the_two_parameter_model_is_enough(self):
        obj, img = simulate([-0.25, 0.12, 0, 0, 0])
        f = cal.fit("k1,k2", obj, img, SIZE)
        self.assertAlmostEqual(float(f.K[0, 0]), 1430.0, delta=5)
        self.assertAlmostEqual(float(f.K[0, 2]), 1845.0, delta=5)
        self.assertAlmostEqual(float(f.dist[0]), -0.25, delta=0.01)
        self.assertLess(f.rms, 0.4)                                     # the noise was 0.25 px per axis
        results = {}
        for name in ("k1", "k1,k2", "k1,k2,k3", "k1,k2,p1,p2"):
            results[name] = {"cv_rms": cal.cross_validate(name, obj, img, SIZE), "n_params": cal.n_params(name)}
        self.assertLess(results["k1,k2"]["cv_rms"], results["k1"]["cv_rms"] * 0.8)        # k1 alone is not enough
        self.assertIn(cal.choose(results), ("k1,k2",))                  # the extra terms buy nothing: stay small

    def test_a_pure_k1_lens_is_judged_a_k1_lens(self):
        obj, img = simulate([-0.15, 0, 0, 0, 0])
        results = {n: {"cv_rms": cal.cross_validate(n, obj, img, SIZE), "n_params": cal.n_params(n)} for n in ("k1", "k1,k2", "k1,k2,k3")}
        self.assertEqual(cal.choose(results), "k1")

    def test_outliers_are_dropped_and_slow_frames_are_kept(self):
        obj, img = simulate([-0.20, 0.05, 0, 0, 0], n=24)
        img[5] += np.random.default_rng(9).normal(0, 8.0, img[5].shape)     # one badly detected view (a shift of every corner would only move the pose)
        kept, limit = cal.reject_outliers("k1,k2,k3", obj, img, SIZE)
        self.assertNotIn(5, list(kept))
        self.assertGreaterEqual(len(kept), 22)
        names = [f"f_{i:04d}.jpg" for i in range(6)]                      # consecutive frames, the board slides 2 px per frame, then jumps
        base = img[0]
        corners = np.array([base + [s, 0] for s in (0, 2, 4, 6, 60, 120)])
        speed = cal.board_speed(names, corners)
        self.assertTrue(np.isnan(speed[0]) and np.isnan(speed[-1]))
        self.assertAlmostEqual(float(speed[1]), 1.0, places=3)             # mean |shift| over x and y: 2 px in x is 1 px
        self.assertGreater(float(speed[4]), 20)
        self.assertEqual(list(cal.slow_and_distinct(corners, speed, 6.0, 0.5)), [1, 2])

    def test_scaling_the_camera_matrix_keeps_the_half_pixel(self):
        K = cal.scale_intrinsics(K_TRUE, 1 / 3)
        self.assertAlmostEqual(float(K[0, 0]), 1430 / 3, places=6)
        self.assertAlmostEqual(float(K[0, 2]), (1845.5) / 3 - 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
