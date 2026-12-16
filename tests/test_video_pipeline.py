import os
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "platform/jetson/services/video-streaming/video-rtsp.py")


def load():
    """build_pipeline() taken from the source text: the module itself needs PyGObject and a camera stack, the function does not."""
    src = open(SRC).read()
    queue = src[src.index("DECODE_QUEUE ="):src.index("\n", src.index("DECODE_QUEUE ="))]
    func = src[src.index("def build_pipeline"):src.index("PIPELINE = build_pipeline()")]
    track = src[src.index("TRACK_W, TRACK_H ="):src.index("\n", src.index("TRACK_W, TRACK_H ="))]
    rec = src[src.index("REC_W, REC_H ="):src.index("\n", src.index("REC_W, REC_H ="))]
    ns = {"os": os, "SRC_W": 3840, "SRC_H": 2160}
    exec(queue + "\n" + track + "\n" + rec + "\n" + func, ns)
    return types.SimpleNamespace(pipeline=ns["build_pipeline"](), source=src)


vr = load()


class NoRcWheel(unittest.TestCase):
    """2026-12-13: the RC wheel (S1) added a vertical offset to every view, so 'zoom on the soccer goal' showed the sky above the goal
    (the detection is made on a wheel-free snapshot). It is removed: the view is exactly what the API asked for."""

    def test_the_wheel_and_its_gimbal_reader_are_gone(self):
        src = vr.source.lower()
        for word in ("gimbal", "wheel", "rc_channels", "offset_y"):
            self.assertNotIn(word, src)

    def test_the_window_is_centred_on_the_requested_point(self):
        src = vr.source
        block = src[src.index("def compute_rect"):src.index("def _apply_rect")]
        ns = {"SRC_W": 3840, "SRC_H": 2160, "OUT_W": 1280, "OUT_H": 720,
              "_clamp": lambda v, lo, hi: max(lo, min(hi, v)), "_even": lambda v: int(round(v / 2.0)) * 2}
        exec(block, ns)
        self.assertEqual(ns["compute_rect"](2655, 578, 6), (2336, 398, 640, 360))     # the soccer goal (y 552-604) is inside


class DefaultView(unittest.TestCase):
    def test_the_camera_boots_and_resets_at_zoom_x2_unless_overridden(self):
        src = vr.source
        self.assertIn('os.environ.get("VIEW_ZOOM_DEFAULT", "2")', src)
        ns = {"os": os, "SRC_W": 3840, "SRC_H": 2160, "ZOOM_MIN": 1.0, "ZOOM_MAX": 6.0}
        block = src[src.index("DEFAULT_ZOOM ="):src.index("def _even")]
        exec(block, ns)
        self.assertEqual(ns["DEFAULT_VIEW"], (1920.0, 1080.0, 2.0))
        os.environ["VIEW_ZOOM_DEFAULT"] = "9"
        try:
            exec(block, ns)
        finally:
            del os.environ["VIEW_ZOOM_DEFAULT"]
        self.assertEqual(ns["DEFAULT_VIEW"][2], 6.0)                       # clamped to the range


class VideoPipeline(unittest.TestCase):
    """2026-12-09: copying a 4K frame out of NVMM into system memory for a software videocrop broke the stream (garbage / solid green,
    'NvBufSurfaceCopy: buffer size mismatch'). Decode and both crops stay on the hardware; a 1280x720 picture is all that reaches system memory."""

    def test_the_mjpeg_is_decoded_on_the_jetson_jpeg_engine_never_by_the_cpu(self):
        self.assertIn("! jpegparse ! nvv4l2decoder mjpeg=1", vr.pipeline)
        for cpu_decoder in ("jpegdec", "avdec_mjpeg", "nvjpegdec"):
            self.assertNotIn(cpu_decoder, vr.pipeline)

    def test_no_software_crop_or_scale_touches_a_4k_frame(self):
        for element in ("videocrop", "videoscale"):
            self.assertNotIn(element, vr.pipeline)

    def test_both_crops_are_nvvidconv_with_fixed_1280x720_output(self):
        for name in ("vcrop", "snapcrop"):
            i = vr.pipeline.index(f"nvvidconv name={name}")
            stage = vr.pipeline[i:vr.pipeline.index("! videoconvert", i)]
            self.assertIn("video/x-raw,format=I420,width=1280,height=720", stage)

    def test_the_snapshot_valve_comes_before_its_crop_so_a_closed_valve_costs_nothing(self):
        self.assertLess(vr.pipeline.index("valve name=snapvalve"), vr.pipeline.index("nvvidconv name=snapcrop"))

    def test_the_elements_the_service_binds_to_are_there(self):
        for name in ("name=vcrop", "name=snapvalve", "name=snapcrop", "name=snapsink", "name=pay0", "name=raw"):
            self.assertIn(name, vr.pipeline)

    def test_the_encoder_and_the_outputs_are_what_they_were(self):
        self.assertIn("x264enc tune=zerolatency bitrate=10000 speed-preset=ultrafast", vr.pipeline)     # no hardware encoder on the Orin Nano
        self.assertIn("rtph264pay name=pay0", vr.pipeline)
        self.assertNotIn("latest.jpg", vr.pipeline)                               # the 1 fps picture was only the VLM warm-up's input: a fixed picture now
        self.assertNotIn("tee name=t", vr.pipeline)                                # one output left: no tee

    def test_both_crop_probes_write_absolute_coordinates(self):
        """nvvidconv takes left/top/right/bottom as absolute pixels (videocrop took margins)."""
        self.assertNotIn("SRC_W - w - left", vr.source)
        self.assertNotIn("SRC_H - h - top", vr.source)
        self.assertEqual(vr.source.count('set_property("right", left + w)'), 2)       # the streamed view and the snapshot
        self.assertEqual(vr.source.count('set_property("bottom", top + h)'), 2)

    def test_the_scaler_switch_is_gone(self):
        for old in ("VIEW_SCALER", "video-scaler.conf", "SCALER ="):
            self.assertNotIn(old, vr.source)


if __name__ == "__main__":
    unittest.main()
