"""Tests for the `vlm` console (platform/jetson/services/vlm/vlm), a client of the HTTP API."""
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
_path = os.path.join(HERE, "..", "platform", "jetson", "services", "vlm", "vlm")
_loader = importlib.machinery.SourceFileLoader("vlm_console", _path)
_spec = importlib.util.spec_from_loader("vlm_console", _loader)
console = importlib.util.module_from_spec(_spec)
_loader.exec_module(console)


class FakeApi(BaseHTTPRequestHandler):
    requests = []          # (method, path, body)
    replies = {}           # path -> (status, dict) or list of them (consumed in order)

    def log_message(self, *a):
        pass

    def _handle(self, method):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else None
        FakeApi.requests.append((method, self.path, body))
        rep = FakeApi.replies.get(self.path, (404, {"error": "not found"}))
        if isinstance(rep, list):
            rep = rep.pop(0) if len(rep) > 1 else rep[0]
        status, obj = rep
        data = json.dumps(obj).encode() + b"\n"
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")


REGION = {"left": 0, "top": 0, "width": 3840, "height": 2160}
BOX = {"x0": 1721, "y0": 1081, "x1": 1992, "y1": 1252}


class Console(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        console.API = self.base
        console.SESSION.image_id = None
        FakeApi.requests.clear()
        FakeApi.replies = {}

    def run_cmd(self, line):
        import shlex
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            console.execute_command(shlex.split(line), raw_line=line)
        return out.getvalue()

    def last(self):
        return FakeApi.requests[-1]

    def test_encode_then_questions_reuse_the_image(self):
        FakeApi.replies["/vlm/encode"] = (200, {"image_id": 7, "region": REGION})
        FakeApi.replies["/vlm/query"] = (200, {"answer": "a pair of shoes"})
        out = self.run_cmd("encode view")
        self.assertIn("image 7 encoded", out)
        self.assertEqual(FakeApi.requests[0][2], {"source": "view"})
        out = self.run_cmd("what is on the floor?")
        self.assertIn("a pair of shoes", out)
        method, path, body = self.last()
        self.assertEqual(body, {"question": "what is on the floor?", "image_id": 7})  # no new snapshot

    def test_without_encode_each_call_uses_a_fresh_full_snapshot(self):
        FakeApi.replies["/vlm/query"] = (200, {"answer": "a room"})
        self.run_cmd("query what is this")
        self.assertEqual(self.last()[2], {"question": "what is this", "source": "full"})

    def test_encode_sources(self):
        FakeApi.replies["/vlm/encode"] = (200, {"image_id": 1, "region": REGION})
        self.run_cmd("encode")
        self.assertEqual(FakeApi.requests[-1][2], {"source": "full"})
        self.run_cmd("encode 1000,500,3")
        self.assertEqual(FakeApi.requests[-1][2], {"source": {"cx": 1000.0, "cy": 500.0, "zoom": 3.0}})
        n = len(FakeApi.requests)
        out = self.run_cmd("encode somewhere")
        self.assertIn("source must be", out)
        self.assertEqual(len(FakeApi.requests), n)                # nothing sent

    def test_expired_image_tells_you_to_encode_again(self):
        console.SESSION.image_id = 3
        FakeApi.replies["/vlm/detect"] = (410, {"error": "image_id 3 expired", "code": "image_expired"})
        out = self.run_cmd("detect shoes")
        self.assertIn("expired", out)
        self.assertIn("run `encode` again", out)
        self.assertIsNone(console.SESSION.image_id)               # forgotten, next call is one-shot

    def test_loading_error_is_readable(self):
        FakeApi.replies["/vlm/query"] = (503, {
            "error": "VLM is loading the model (38 s so far, usually ~100 s in total): retry in about 62 s",
            "code": "vlm_loading", "retry_after_s": 62})
        out = self.run_cmd("hello?")
        self.assertIn("VLM is loading the model", out)
        self.assertIn("retry in about 62 s", out)
        self.assertNotIn("Traceback", out)

    def test_api_unreachable(self):
        console.API = "http://127.0.0.1:9"
        out = self.run_cmd("status")
        self.assertIn("cannot reach http://127.0.0.1:9", out)
        self.assertIn("❌", out)

    def test_detect_lists_boxes_and_overlay(self):
        FakeApi.replies["/vlm/detect"] = (200, {
            "target": "shoes", "found": 1, "boxes": [BOX],
            "overlay": "http://192.168.55.1:8080/vlm/overlay/detect.png"})
        out = self.run_cmd("detect the shoes")
        self.assertIn("Found 1 shoes", out)
        self.assertIn("http://192.168.55.1:8080/vlm/overlay/detect.png", out)
        self.assertIn("0: (1721,1081)-(1992,1252)  271x171px", out)
        self.assertEqual(self.last()[2]["target"], "the shoes")   # the server strips the article

    def test_detect_nothing_has_no_overlay_link(self):
        FakeApi.replies["/vlm/detect"] = (200, {"target": "unicorn", "found": 0, "boxes": [],
                                                "overlay": "http://x/vlm/overlay/detect.png"})
        out = self.run_cmd("detect unicorn")
        self.assertIn("Found 0 unicorn", out)
        self.assertNotIn("See", out)

    def test_points(self):
        FakeApi.replies["/vlm/points"] = (200, {"target": "shoes", "found": 2,
                                                "points": [{"x": 10, "y": 20}, {"x": 30, "y": 40}],
                                                "overlay": "http://x/vlm/overlay/points.png"})
        out = self.run_cmd("points shoes")
        self.assertIn("0: (10,20)", out)
        self.assertIn("1: (30,40)", out)

    def test_usage_messages_send_nothing(self):
        for line in ("detect", "points", "zoom", "zoom --all"):
            self.assertIn("Usage", self.run_cmd(line), line)
        self.assertIn("unknown option", self.run_cmd("zoom --fast shoes"))
        self.assertEqual(FakeApi.requests, [])

    def test_zoom_options_and_summary(self):
        FakeApi.replies["/zoom_on"] = (200, {
            "target": "shoes", "found": 2, "refine": {"status": "refined"},
            "view": {"cx": 1849.9, "cy": 1161.0, "zoom": 6.0}})
        out = self.run_cmd("zoom --all --no-refine the shoes")
        self.assertEqual(self.last()[2], {"target": "the shoes", "pick": "all", "refine": False})
        self.assertIn("zooming on shoes (x6 at 1850,1161; found 2, refine: refined)", out)
        self.run_cmd("zoom the shoes")
        self.assertEqual(self.last()[2], {"target": "the shoes"})

    def test_zoom_not_found(self):
        FakeApi.replies["/zoom_on"] = (404, {"error": "no 'unicorn' found", "moved": False})
        self.assertIn("no 'unicorn' found", self.run_cmd("zoom unicorn"))

    def test_reset_and_status(self):
        FakeApi.replies["/view/reset"] = (200, {"zoom": 3.0})
        self.assertIn("default view", self.run_cmd("reset"))
        FakeApi.replies["/vlm/health"] = (200, {"vlm": {"state": "loading", "elapsed_s": 38},
                                                "video_api": True, "cached_image_id": None, "ok": False})
        out = self.run_cmd("status")
        self.assertIn("VLM: loading (38 s so far)", out)
        self.assertIn("NOT ready", out)

    def test_busy_message(self):
        FakeApi.replies["/vlm/query"] = (429, {"error": "busy: another request is running"})
        self.assertIn("busy", self.run_cmd("anything"))

    def test_garbage_reply_does_not_crash(self):
        FakeApi.replies["/vlm/query"] = (502, {"error": "VLM: boom"})
        self.assertIn("boom", self.run_cmd("q?"))

    def test_help_lists_the_commands(self):
        out = self.run_cmd("help")
        for word in ("encode", "detect", "points", "zoom", "reset", "status"):
            self.assertIn(word, out)

    def test_repl_survives_blank_lines_and_ends_on_eof(self):
        inputs = iter(["", "help", EOFError])
        def fake_input(prompt=""):
            v = next(inputs)
            if v is EOFError:
                raise EOFError
            return v
        import builtins
        real = builtins.input
        builtins.input = fake_input
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                console.run_repl()
        finally:
            builtins.input = real
        self.assertIn("Exiting.", out.getvalue())
        self.assertIn("encode", out.getvalue())


if __name__ == "__main__":
    unittest.main()
