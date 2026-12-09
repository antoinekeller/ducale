import os
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "platform/jetson/services/video-streaming/video-rtsp.py")


def load():
    """build_pipeline() taken from the source text: the module itself needs PyGObject and a camera stack, the function does not."""
    src = open(SRC).read()
    queue = src[src.index("DECODE_QUEUE ="):src.index("\n", src.index("DECODE_QUEUE ="))]
    func = src[src.index("def build_pipeline"):src.index("PIPELINE = build_pipeline")]
    ns = {}
    exec(queue + "\n" + func, ns)
    return types.SimpleNamespace(build_pipeline=ns["build_pipeline"], source=src)


vr = load()


def main_branch(p):
    return p[p.index("raw. ! queue max-size-buffers=2"):p.index("t. ! queue max-size-buffers=4")]


class VideoPipeline(unittest.TestCase):
    def test_the_mjpeg_is_decoded_on_the_jetson_jpeg_engine_never_by_the_cpu(self):
        for scaler in ("sw", "nv"):
            p = vr.build_pipeline(scaler)
            self.assertIn("! jpegparse ! nvv4l2decoder mjpeg=1", p)
            self.assertNotIn("jpegdec", p)
            self.assertNotIn("avdec_mjpeg", p)

    def test_the_hardware_crop_reads_the_decoder_frames_without_a_copy(self):
        main = main_branch(vr.build_pipeline("nv"))
        self.assertEqual(main.count("nvvidconv"), 1)                  # only the crop itself: it reads NVMM, writes 1280x720 I420
        self.assertIn("nvvidconv name=vcrop", main)

    def test_the_software_crop_gets_frames_copied_to_system_memory_first(self):
        main = main_branch(vr.build_pipeline("sw"))
        self.assertLess(main.index("nvvidconv"), main.index("videocrop name=vcrop"))
        self.assertIn("video/x-raw,format=I420 ! videocrop name=vcrop", " ".join(main.split()))

    def test_the_snapshot_branch_copies_only_after_the_valve(self):
        """Closed, the valve drops the frames before any copy: the 4K copy to system memory is paid for the one frame a snapshot takes."""
        for scaler in ("sw", "nv"):
            snap = vr.build_pipeline(scaler)
            snap = snap[snap.index("valve name=snapvalve"):]
            self.assertLess(snap.index("nvvidconv"), snap.index("videocrop name=snapcrop"))

    def test_every_variant_keeps_the_elements_the_service_binds_to(self):
        for scaler in ("sw", "nv"):
            p = vr.build_pipeline(scaler)
            for name in ("name=vcrop", "name=snapvalve", "name=snapcrop", "name=snapsink", "name=pay0", "name=raw", "name=t "):
                self.assertIn(name, p, f"{name} missing for scaler={scaler}")

    def test_the_encoder_and_the_outputs_are_what_they_were(self):
        for scaler in ("sw", "nv"):
            p = vr.build_pipeline(scaler)
            self.assertIn("x264enc tune=zerolatency bitrate=10000 speed-preset=ultrafast", p)     # no hardware encoder on the Orin Nano
            self.assertIn("rtph264pay name=pay0", p)
            self.assertIn("multifilesink location=/tmp/latest.jpg", p)

    def test_the_service_uses_the_function_and_there_is_no_decoder_switch_left(self):
        self.assertIn("PIPELINE = build_pipeline(SCALER)", vr.source)
        self.assertNotIn("VIEW_DECODER", vr.source)


if __name__ == "__main__":
    unittest.main()
