"""The recording of the tracker's pictures (ducale/onboard/recording.py): the guards and the events (with a fake writer), and a real MP4 when GStreamer's x264 is there."""
import os
import shutil
import tempfile
import time
import unittest

from ducale.onboard import recording as rc


class FakeWriter:
    """Stands in for Mp4Writer: keeps what it was given."""
    made = []

    def __init__(self, path, fail=None, gate=None):
        self.path, self.pictures, self.fail, self.gate, self.closed, self.t0 = path, [], fail, gate, False, None
        FakeWriter.made.append(self)
        with open(path, "wb") as f:
            f.write(b"mp4")

    def write(self, picture, t):
        while self.gate is not None and not self.gate:
            time.sleep(0.01)
        if self.fail:
            raise ValueError(self.fail)
        self.pictures.append((t, picture))
        first, self.t0 = (t if self.t0 is None else None), (self.t0 or t)
        return first

    def close(self):
        self.closed = True


class Recorder(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.stops = []

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def make(self, **kw):
        kw.setdefault("disk_free", lambda: 10e9)
        kw.setdefault("make_writer", FakeWriter)
        FakeWriter.made.clear()
        return rc.FrameRecorder(self.dir, on_stop=lambda: self.stops.append(1), **kw)

    def wait(self, cond, s=3.0):
        end = time.time() + s
        while time.time() < end and not cond():
            time.sleep(0.01)
        return cond()

    def test_pictures_go_to_the_writer_with_their_times_and_the_events_are_logged(self):
        r = self.make()
        r.start("a")
        r.event("track_start", box=[1, 2, 3, 4])
        for i in range(5):
            r.push(bytes([i]) * 10, 100.0 + i)
        self.assertTrue(self.wait(lambda: r.frames == 5))
        summary = r.stop()
        w = FakeWriter.made[0]
        self.assertEqual((summary["frames"], w.closed, w.path.endswith("a.mp4")), (5, True, True))
        self.assertEqual([t for t, _ in w.pictures], [100.0 + i for i in range(5)])
        events = rc.read_events(w.path)
        by = {e["kind"]: e for e in events}
        self.assertEqual(sorted(by), ["first_frame", "recording", "track_start"])
        self.assertEqual(by["first_frame"]["t_frame"], 100.0)       # the MP4's zero, to turn a picture's time in the file into the clock
        self.assertEqual(by["track_start"]["box"], [1, 2, 3, 4])
        self.assertEqual(self.stops, [1])

    def test_a_second_start_is_refused_and_stop_twice_is_harmless(self):
        r = self.make()
        r.start("a")
        with self.assertRaises(RuntimeError):
            r.start("b")
        self.assertIsNotNone(r.stop())
        self.assertIsNone(r.stop())

    def test_the_name_is_made_safe_and_a_clash_does_not_overwrite(self):
        r = self.make()
        r.start("../../etc/x y")
        name = r.name
        self.assertNotIn("/", name)
        r.stop()
        r.start(name)
        self.assertNotEqual(r.name, name)
        r.stop()

    def test_it_refuses_to_start_on_a_full_disk(self):
        r = self.make(disk_free=lambda: 100e6)
        with self.assertRaises(RuntimeError):
            r.start()

    def test_it_stops_by_itself_when_the_disk_fills_up(self):
        free = [10e9]
        r = self.make(disk_free=lambda: free[0])
        r.start("d")
        free[0] = 10e6
        r.push(b"x", 1.0)
        self.assertTrue(self.wait(lambda: not r.active, 4))
        self.assertIn("disk", r.status()["reason"])
        self.assertEqual(self.stops, [1])

    def test_it_stops_at_the_maximum_length(self):
        now = [1000.0]
        r = self.make(max_s=60, clock=lambda: now[0])
        r.start("m")
        now[0] += 61
        r.push(b"x", now[0])
        self.assertTrue(self.wait(lambda: not r.active, 4))
        self.assertIn("maximum", r.status()["reason"])

    def test_a_full_queue_drops_pictures_and_counts_them(self):
        gate = []
        r = self.make(make_writer=lambda path: FakeWriter(path, gate=gate), queue=2)
        r.start("q")
        for i in range(10):
            r.push(b"x", float(i))
        self.assertGreaterEqual(r.dropped, 7)
        gate.append(1)
        r.stop()

    def test_an_encoding_error_ends_the_recording_with_the_reason(self):
        r = self.make(make_writer=lambda path: FakeWriter(path, fail="boom"))
        r.start("e")
        r.push(b"x", 1.0)
        self.assertTrue(self.wait(lambda: not r.active))
        self.assertIn("boom", r.status()["reason"])
        self.assertEqual(self.stops, [1])

    def test_a_writer_that_cannot_start_leaves_nothing_recording(self):
        def broken(path):
            raise RuntimeError("could not start the MP4 encoder")
        r = self.make(make_writer=broken)
        with self.assertRaises(RuntimeError):
            r.start("x")
        self.assertFalse(r.active)
        r.start_ok = None
        r.make_writer = FakeWriter
        r.start("y")                                                 # and a later start works
        r.stop()

    def test_files_lists_the_recordings_newest_first(self):
        r = self.make()
        for n in ("2026-01-01_00-00-00", "2026-01-02_00-00-00"):
            r.start(n)
            r.stop()
        self.assertEqual([f["name"] for f in r.files()], ["2026-01-02_00-00-00", "2026-01-01_00-00-00"])


def have_x264():
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        return all(Gst.ElementFactory.find(n) for n in ("appsrc", "videoconvert", "x264enc", "mp4mux", "filesink", "qtdemux", "appsink"))
    except Exception:
        return False


@unittest.skipUnless(have_x264(), "GStreamer with x264enc and mp4mux is not installed")
class RealMp4(unittest.TestCase):
    def test_the_mp4_has_every_picture_at_its_time_and_a_gap_stays_a_gap(self):
        import gi
        from gi.repository import Gst
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        r = rc.FrameRecorder(d, lambda path: rc.Mp4Writer(path, 320, 180), disk_free=lambda: 10e9)
        r.start("v")
        times = [500.0 + k / 20 + (1.0 if k >= 15 else 0.0) for k in range(30)]        # a one second gap after 15 pictures
        for k, t in enumerate(times):
            r.push(bytes([k * 8]) * (320 * 180 * 3 // 2), t)         # I420: the default format
        end = time.time() + 5
        while r.frames < 30 and time.time() < end:
            time.sleep(0.02)
        self.assertEqual(r.stop()["frames"], 30)
        path = os.path.join(d, "v.mp4")
        self.assertGreater(os.path.getsize(path), 1000)
        pipe = Gst.parse_launch(f"filesrc location={path} ! qtdemux ! appsink name=out sync=false max-buffers=100")
        out = pipe.get_by_name("out")
        pipe.set_state(Gst.State.PLAYING)
        pts = []
        while True:
            sample = out.emit("try-pull-sample", 3 * Gst.SECOND)
            if sample is None:
                break
            pts.append(sample.get_buffer().pts / Gst.SECOND)
        pipe.set_state(Gst.State.NULL)
        self.assertEqual(len(pts), 30)
        self.assertAlmostEqual(pts[-1] - pts[0], times[-1] - times[0], delta=0.06)
        self.assertGreater(pts[15] - pts[14], 1.0)
        first = [e for e in rc.read_events(path) if e["kind"] == "first_frame"][0]
        self.assertEqual(first["t_frame"], 500.0)

    def probe_frames(self, path):
        """Frames an independent decoder (ffprobe) counts in the file: gst's own demuxer reads its own muxer's output, ffmpeg's is what players and OpenCV use."""
        import shutil as sh
        import subprocess
        if sh.which("ffprobe") is None:
            self.skipTest("ffprobe is not installed")
        out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
                              "-of", "csv=p=0", path], capture_output=True, text=True)
        return int(out.stdout.strip() or 0), out.stderr

    def test_every_picture_decodes_with_ffmpeg_not_one_a_second(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        r = rc.FrameRecorder(d, lambda path: rc.Mp4Writer(path, 320, 180), disk_free=lambda: 10e9, queue=100)
        r.start("f")
        for k in range(60):                                                 # three seconds at 20 a second: fragmented muxing once gave 3 pictures
            r.push(bytes([k * 4]) * (320 * 180 * 3 // 2), 100.0 + k / 20)
        end = time.time() + 5
        while r.frames < 60 and time.time() < end:
            time.sleep(0.02)
        r.stop()
        n, err = self.probe_frames(os.path.join(d, "f.mp4"))
        self.assertEqual((n, err), (60, ""))

    def test_a_killed_recorder_leaves_a_file_that_still_plays(self):
        import signal
        import subprocess
        import sys
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        code = ("import sys, time\nsys.path.insert(0, " + repr(root) + ")\nfrom ducale.onboard import recording as rc\n"
                "r = rc.FrameRecorder(" + repr(d) + ", lambda p: rc.Mp4Writer(p, 320, 180), disk_free=lambda: 10e9)\nr.start('k')\n"
                "while True:\n    r.push(bytes([int(time.time() * 20) % 256]) * (320 * 180 * 3 // 2), time.time())\n    time.sleep(0.05)\n")
        proc = subprocess.Popen([sys.executable, "-c", code])
        time.sleep(3.5)
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        n, err = self.probe_frames(os.path.join(d, "k.mp4"))
        self.assertGreaterEqual(n, 30, err)                                 # killed at 3.5 s: at least the first 1.5 s are there (the index is rewritten every second)

    def test_a_picture_of_the_wrong_size_is_refused(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        w = rc.Mp4Writer(os.path.join(d, "x.mp4"), 320, 180)
        try:
            with self.assertRaises(ValueError):
                w.write(b"too short", 1.0)
        finally:
            w.close()


if __name__ == "__main__":
    unittest.main()
