"""Tests for platform/jetson/services/vlm/vlm_api.py with a fake model (needs Pillow, no GPU)."""
import importlib.util
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from PIL import Image
    spec = importlib.util.spec_from_file_location(
        "vlm_api", os.path.join(HERE, "..", "platform", "jetson", "services", "vlm", "vlm_api.py"))
    vlm_api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vlm_api)
except ImportError:                                  # pragma: no cover
    vlm_api = None


class FakeModel:
    def __init__(self):
        self.encodes = 0
        self.queries = []

    def encode_image(self, img):
        self.encodes += 1
        return ("embeds", self.encodes, img.size)

    def query(self, embeds, question):
        self.queries.append((embeds, question))
        return {"answer": f"answer#{embeds[1]}"}

    def detect(self, embeds, question):
        return {"objects": [{"x_min": .1, "y_min": .2, "x_max": .3, "y_max": .4}]}

    def point(self, embeds, question):
        return {"points": [{"x": .5, "y": .25}]}


@unittest.skipIf(vlm_api is None, "Pillow not available")
class Api(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "a.jpg")
        Image.new("RGB", (64, 36), (10, 20, 30)).save(self.path)
        self.model = FakeModel()
        self.slot = [None, None]
        self.drawn = []
        self.api = vlm_api.VlmApi(
            self.model,
            slot_get=lambda: tuple(self.slot),
            slot_set=lambda e, i: self.slot.__setitem__(slice(None), [e, i]),
            draw_boxes=lambda *a: self.drawn.append(("boxes",) + a[1:]),
            draw_points=lambda *a: self.drawn.append(("points",) + a[1:]))

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, cmd, **kw):
        return self.api.handle({"cmd": cmd, **kw})

    def test_one_shot_does_not_cache(self):
        r = self.call("query_image", path=self.path, question="what?")
        self.assertEqual(r["answer"], "answer#1")
        self.assertIsNone(r["image_id"])
        self.assertIsNone(self.slot[0])                    # nothing cached
        self.assertEqual(self.api.image_id, 0)
        self.assertEqual(self.model.queries[0][1], "what?. Answer in a single short sentence.")

    def test_brief_false_keeps_question(self):
        self.call("query_image", path=self.path, question="describe it", brief=False)
        self.assertEqual(self.model.queries[0][1], "describe it")

    def test_encode_then_reuse_skips_encoding(self):
        e = self.call("encode_image", path=self.path)
        self.assertEqual(e["image_id"], 1)
        self.assertEqual(e["size"], [64, 36])
        self.assertEqual(self.model.encodes, 1)
        for i in range(3):
            r = self.call("query_image", image_id=1, question="q")
            self.assertEqual(r["answer"], "answer#1")
            self.assertEqual(r["image_id"], 1)
            self.assertEqual(r["timings"]["encode"], 0.0)
        d = self.call("detect_image", image_id=1, question="x", out="/tmp/o.png")
        p = self.call("points_image", image_id=1, question="x", out="/tmp/p.png")
        self.assertEqual(self.model.encodes, 1)            # never encoded again
        self.assertEqual(d["objects"][0]["x_max"], .3)
        self.assertEqual(p["points"][0]["y"], .25)
        self.assertEqual([x[0] for x in self.drawn], ["boxes", "points"])

    def test_new_encode_expires_old_id(self):
        self.call("encode_image", path=self.path)
        e2 = self.call("encode_image", path=self.path)
        self.assertEqual(e2["image_id"], 2)
        r = self.call("query_image", image_id=1, question="q")
        self.assertEqual(r["code"], "image_expired")
        self.assertIn("error", r)
        self.assertEqual(self.call("query_image", image_id=2, question="q")["answer"], "answer#2")

    def test_console_encode_expires_ids(self):
        e = self.call("encode_image", path=self.path)
        self.api.invalidate()                              # what the console 'encode' does
        r = self.call("detect_image", image_id=e["image_id"], question="x")
        self.assertEqual(r["code"], "image_expired")

    def test_id_without_cached_image(self):
        r = self.call("query_image", image_id=0, question="q")
        self.assertEqual(r["code"], "image_expired")
        self.assertIn("none", r["error"])

    def test_one_shot_leaves_cache_alone(self):
        self.call("encode_image", path=self.path)
        self.call("detect_image", path=self.path, question="x")   # one-shot
        self.assertEqual(self.api.image_id, 1)
        self.assertEqual(self.call("query_image", image_id=1, question="q")["answer"], "answer#1")

    def test_errors_are_returned_not_raised(self):
        self.assertIn("error", self.call("query_image", path="/nonexistent.jpg", question="q"))
        r = self.call("query_image", path=self.path)           # missing question
        self.assertIn("missing field", r["error"])
        self.assertIn("error", self.call("no_such_command"))

    def test_commands_list(self):
        for c in vlm_api.VlmApi.COMMANDS:
            self.assertTrue(callable(getattr(self.api, c)))


if __name__ == "__main__":
    unittest.main()
