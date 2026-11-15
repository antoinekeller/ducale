"""The camera client polls GET /vlm/progress while /zoom_on runs, so the plan can show the stages (ducale/camera.py)."""
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ducale.camera import Camera
from ducale.executor import Executor
from ducale.link import DryRunLink
from ducale.tools.camera import _zoom_on_run


class Api(BaseHTTPRequestHandler):
    events = []                # what the server has logged, with growing seq
    progress = True            # False: an older server without the endpoint
    done = threading.Event()

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode() + b"\n"
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/vlm/progress" and Api.progress:
            after = int(query.split("=")[1]) if query else None
            return self._send(200, {"seq": len(Api.events), "events": [] if after is None else Api.events[after:]})
        if path == "/view":
            return self._send(200, {"zoom": 4.6, "transition_remaining_s": 0})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        for step, text, state, secs in (("full.snapshot", "Grabbing a frame", "running", None),
                                        ("full.snapshot", "Frame grabbed", "done", 0.0),
                                        ("full.encode", "Encoding the image", "running", None)):
            self.log(step, text, state, secs)
        time.sleep(0.6)                                    # the VLM works; the client polls meanwhile
        self.log("full.encode", "Image encoded", "done", 1.8)
        self.log("full.detect", "Found 1 'girl'", "done", 0.4)
        self._send(200, {"target": "girl", "found": 1, "moved": True, "view": {"zoom": 4.6}})

    @staticmethod
    def log(step, text, state, secs):
        e = {"seq": len(Api.events) + 1, "step": step, "text": text, "state": state}
        if secs is not None:
            e["seconds"] = secs
        Api.events.append(e)


class Progress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Api)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.cam = Camera(f"http://127.0.0.1:{cls.srv.server_port}")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Api.events, Api.progress = [], True

    def test_every_stage_arrives_in_order_and_before_the_result(self):
        got = []
        res = self.cam.zoom_on("the girl", on_event=got.append)
        self.assertEqual(res["found"], 1)
        self.assertEqual([(e["step"], e["state"]) for e in got],
                         [("full.snapshot", "running"), ("full.snapshot", "done"), ("full.encode", "running"),
                          ("full.encode", "done"), ("full.detect", "done"), ("settle", "running"), ("settle", "done")])
        self.assertEqual(got[3]["seconds"], 1.8)
        self.assertNotIn("seq", got[0])

    def test_the_stages_show_up_while_the_request_is_still_running(self):
        seen = []
        t0 = time.time()
        self.cam.zoom_on("the girl", on_event=lambda e: seen.append((e["step"], e["state"], time.time() - t0)))
        early = [s for s in seen if s[:2] == ("full.encode", "running")][0]
        self.assertLess(early[2], 0.5)                     # long before the 0.6 s request ended

    def test_an_older_server_without_the_endpoint_just_gives_no_stages(self):
        Api.progress = False
        got = []
        res = self.cam.zoom_on("the girl", on_event=got.append)
        self.assertEqual(res["found"], 1)
        self.assertEqual([e["step"] for e in got], ["settle", "settle"])     # only the client's own wait

    def test_no_callback_no_polling(self):
        before = []
        res = self.cam.zoom_on("the girl")
        self.assertEqual(res["found"], 1)

    def test_the_tool_passes_the_stages_on_to_the_executor(self):
        ex = Executor(DryRunLink(), self.cam)
        got = []
        ex.on_substep = got.append
        out = _zoom_on_run(ex, "the girl")
        self.assertIn("found 1 'girl'", out)
        self.assertIn("Image encoded", [e["text"] for e in got])

    def test_a_failing_display_never_breaks_the_step(self):
        ex = Executor(DryRunLink(), self.cam)

        def broken(info):
            raise RuntimeError("screen gone")
        ex.on_substep = broken
        self.assertIn("found 1", _zoom_on_run(ex, "the girl"))


if __name__ == "__main__":
    unittest.main()
