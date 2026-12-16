"""tools/tracker_replay/replay.py on a synthetic recording: a bright square that moves across a noisy picture."""
import importlib.util
import os
import shutil
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


def load_tool():
    spec = importlib.util.spec_from_file_location("replay", os.path.join(HERE, "..", "tools", "tracker_replay", "replay.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@unittest.skipIf(cv2 is None, "OpenCV not installed")
class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = load_tool()
        cls.dir = tempfile.mkdtemp()
        cls.path = os.path.join(cls.dir, "s.mp4")
        rng = np.random.default_rng(1)
        base = rng.integers(60, 120, (540, 960), dtype=np.uint8)
        out = cv2.VideoWriter(cls.path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (960, 540))
        for k in range(60):
            img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
            x = 200 + 6 * k                                               # a 60 x 60 square, 6 px a picture to the right
            img[300:360, x:x + 60] = 230
            img[310:350:8, x:x + 60] = 40                                 # some texture
            out.write(img)
        out.release()
        cls.t0 = 1000.0
        with open(os.path.join(cls.dir, "s.events.jsonl"), "w") as f:     # what the recorder writes
            f.write('{"kind": "first_frame", "t_frame": %s, "t": %s}\n' % (cls.t0, cls.t0))
            f.write('{"kind": "track_start", "target": "square", "box": [800, 1200, 1040, 1440], "age_s": 0.0, "t": %s}\n' % cls.t0)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_the_start_comes_from_the_recordings_track_start_and_the_pictures_are_the_trackers_grey_960(self):
        events = self.tool.rec.read_events(self.path)
        t_ref, box, target = self.tool.start_time(events)
        self.assertEqual((t_ref, target), (1000.0, "square"))
        frames, _ = self.tool.load(self.path, t_ref - 1, t_ref + 100)
        self.assertEqual(len(frames), 60)
        self.assertEqual(frames[0][1].shape, (540, 960))
        self.assertEqual(self.tool.start_of(frames, t_ref), 0)
        self.assertAlmostEqual(frames[40][0] - frames[0][0], 2.0, delta=0.1)       # 20 pictures a second

    def test_a_colour_1280_by_720_recording_is_reduced_to_960_by_540_grey_and_only_the_window_is_kept(self):
        path = os.path.join(self.dir, "big.mp4")
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (1280, 720))
        for k in range(40):
            out.write(np.full((720, 1280, 3), (k * 5, 100, 200), np.uint8))
        out.release()
        with open(os.path.join(self.dir, "big.events.jsonl"), "w") as f:
            f.write('{"kind": "first_frame", "t_frame": 50.0, "t": 50.0}\n')
        frames, _ = self.tool.load(path, 50.5, 51.0)
        self.assertEqual(frames[0][1].shape, (540, 960))
        self.assertEqual(frames[0][1].ndim, 2)
        self.assertTrue(all(50.45 <= t <= 51.05 for t, _ in frames), [t for t, _ in frames])
        self.assertLess(len(frames), 14)

    def test_without_a_track_start_a_box_is_needed_and_at_counts_from_the_first_picture(self):
        with self.assertRaises(ValueError):
            self.tool.start_time([{"kind": "first_frame", "t_frame": 10.0}])
        t_ref, box, _ = self.tool.start_time([{"kind": "first_frame", "t_frame": 10.0}], box=[1, 2, 3, 4], at=1.0)
        self.assertEqual((t_ref, box), (11.0, [1.0, 2.0, 3.0, 4.0]))

    def test_a_tracker_follows_the_square_and_the_table_is_filled(self):
        frames, events = self.tool.load(self.path)
        t_ref, box, _ = self.tool.start_time(events)
        first = self.tool.start_of(frames, t_ref)
        name = next((n for n in ("kcf", "csrt") if self.tool.tk.make_tracker(n)[0] == n), None)      # MIL misses this plain synthetic square now and then
        if name is None:
            self.skipTest("this OpenCV has neither KCF nor CSRT")
        r = self.tool.replay(frames, first, box, name)
        self.assertIsNone(r["lost_at"])
        found = [c for c in r["centres"] if c is not None]
        self.assertGreater(len(found), 50)
        c = found[-1]                                                    # square at x = 200 + 6 * 59 = 554 .. 614 -> centre 584 (picture), x4 = 2336
        self.assertLess(abs(c[1] - 4 * 584), 4 * 25)
        row = self.tool.compare(r, r)
        self.assertGreater(row["fps"], 0)
        self.assertIn(name.upper(), self.tool.table([row]))

    def test_a_file_that_is_not_a_video_is_refused_clearly(self):
        bad = os.path.join(self.dir, "bad.mp4")
        with open(bad, "wb") as f:
            f.write(b"not a video")
        frames_or_error = None
        try:
            frames_or_error = self.tool.load(bad)[0]
        except ValueError:
            return
        self.assertEqual(frames_or_error, [])                              # some OpenCV builds open it and read nothing

    def test_an_unavailable_tracker_is_said_not_silently_swapped(self):
        frames, events = self.tool.load(self.path)
        t_ref, box, _ = self.tool.start_time(events)
        with self.assertRaises(RuntimeError):
            self.tool.replay(frames, 0, box, "nosuchtracker")


if __name__ == "__main__":
    unittest.main()
