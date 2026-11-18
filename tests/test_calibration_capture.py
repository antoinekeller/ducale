"""tools/calibration/capture.py: poses, the 'is it new' rule, and the capture loop on a recorded sequence of the checkerboard."""
import importlib.util
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import cv2
    import numpy as np

    def load(name):
        spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "..", "tools", "calibration", f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    cap, board = load("capture"), load("checkerboard")
except ImportError:                      # pragma: no cover
    cap = None

W, H = 1920, 1080


def shot(img, cx, cy, scale, tilt_h=0.0, tilt_v=0.0):
    """The board image seen at a place, a size and a tilt: a perspective warp of the whole picture."""
    w, h = W * scale, H * scale
    top, bottom = w * (1 - tilt_h / 2), w * (1 + tilt_h / 2)       # tilt_h > 0: the top edge is farther, so shorter
    left, right = h * (1 - tilt_v / 2), h * (1 + tilt_v / 2)
    dst = np.float32([[cx - top / 2, cy - left / 2], [cx + top / 2, cy - right / 2],
                      [cx + bottom / 2, cy + right / 2], [cx - bottom / 2, cy + left / 2]])
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (W, H), borderValue=255)


@unittest.skipIf(cap is None, "opencv-python not installed")
class Capture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.img, _ = board.make_board(9, 6, 120, W, H)

    def tearDown(self):
        self.tmp.cleanup()

    def sequence(self, frames):
        d = os.path.join(self.tmp.name, "seq")
        os.makedirs(d, exist_ok=True)
        for i, f in enumerate(frames):
            cv2.imwrite(os.path.join(d, f"f_{i:04d}.png"), f)
        return os.path.join(d, "f_%04d.png")

    def go(self, frames, **kw):
        out = os.path.join(self.tmp.name, "out")
        saved, size, seen = cap.run(cap.File(self.sequence(frames)), out, 9, 6, detect_scale=1.0, pause=0.0, log=lambda *a: None, **kw)
        return saved, size, seen, sorted(os.listdir(out))

    def test_a_held_pose_is_saved_once_and_new_poses_are_saved_again(self):
        a = shot(self.img, 960, 540, 0.9)
        b = shot(self.img, 700, 400, 0.6, tilt_h=0.3)
        frames = [a] * 5 + [b] * 5 + [a] * 5                              # the third pose is a repeat of the first
        saved, size, seen, files = self.go(frames)
        self.assertEqual((len(saved), files), (2, ["frame_0001.jpg", "frame_0002.jpg"]))
        self.assertEqual(size, (W, H))
        self.assertEqual(cv2.imread(os.path.join(self.tmp.name, "out", files[0])).shape[:2], (H, W))

    def test_a_moving_board_is_not_saved(self):
        frames = [shot(self.img, 700 + 25 * i, 540, 0.8) for i in range(12)]    # 25 px per frame: blurred in real life
        saved, *_ = self.go(frames)
        self.assertEqual(len(saved), 0)

    def test_frames_without_the_board_are_skipped_and_the_count_stops_the_run(self):
        empty = np.full((H, W), 255, np.uint8)
        poses = [shot(self.img, 600 + 150 * i, 450 + 60 * i, 0.7 + 0.04 * i, tilt_h=0.12 * i) for i in range(5)]
        frames = [empty] * 3
        for p in poses:
            frames += [p] * 4 + [empty]
        saved, _, _, files = self.go(frames, count=3)
        self.assertEqual(len(files), 3)

    def test_signature_is_the_same_whichever_way_the_detector_orders_the_corners(self):
        ok, c = cv2.findChessboardCorners(self.img, (9, 6))
        c = c.reshape(-1, 2)
        s1 = cap.signature(c, 9, 6, (W, H))
        s2 = cap.signature(c[::-1].copy(), 9, 6, (W, H))
        for x, y in zip(s1, s2):
            self.assertAlmostEqual(x, y, places=6)
        self.assertAlmostEqual(s1[0], 0.5, delta=0.02)
        self.assertAlmostEqual(s1[3], 0.0, delta=0.01)                    # faces the camera: no tilt

    def test_is_new_and_advice(self):
        a = (0.5, 0.5, 0.5, 0.0, 0.0)
        self.assertFalse(cap.is_new((0.52, 0.5, 0.51, 0.01, 0.0), [a]))
        self.assertTrue(cap.is_new((0.7, 0.5, 0.5, 0.0, 0.0), [a]))         # moved sideways
        self.assertTrue(cap.is_new((0.5, 0.5, 0.7, 0.0, 0.0), [a]))         # nearer
        self.assertTrue(cap.is_new((0.5, 0.5, 0.5, 0.2, 0.0), [a]))         # tilted
        self.assertIn("show the board", cap.advice([]))
        tip = cap.advice([a])
        self.assertIn("put the board at", tip)
        self.assertIn("tilt it left and right", tip)
        self.assertIn("vary the distance", tip)

    def test_autofocus_warning(self):
        self.assertTrue(cap.autofocus_on("focus_automatic_continuous 0x009a090c (bool) : default=1 value=1"))
        self.assertFalse(cap.autofocus_on("focus_automatic_continuous 0x009a090c (bool) : default=1 value=0\nbrightness 0x98 : value=1"))


if __name__ == "__main__":
    unittest.main()
