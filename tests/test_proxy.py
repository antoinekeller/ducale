"""The video service's front door: /vlm/* is forwarded to the
vision service; everything else is served locally."""
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _loader import load_video_rtsp  # noqa: E402

vr = load_video_rtsp()


class Upstream(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def _reply(self, code, ctype, data):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        Upstream.seen.append(("GET", self.path, None, self.headers.get("Host")))
        if self.path.startswith("/vlm/picture/"):                    # any binary answer: the proxy relays what the service sends
            return self._reply(200, "image/png", b"\x89PNG\x00\x01binary")
        self._reply(200, "application/json", b'{"ok": true}\n')

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Upstream.seen.append(("POST", self.path, body, self.headers.get("Host")))
        if self.path == "/vlm/detect" and b"unicorn" in body:
            return self._reply(404, "application/json", b'{"error": "no unicorn found"}\n')
        if self.path == "/vlm/query" and b"loading" in body:
            data = b'{"error": "VLM is loading", "code": "vlm_loading", "retry_after_s": 42}\n'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Retry-After", "42")
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path == "/vlm/query" and b"busy" in body:
            return self._reply(429, "application/json", b'{"error": "busy"}\n')
        self._reply(200, "application/json", json.dumps({"echo": json.loads(body or b"{}")}).encode() + b"\n")


@unittest.skipIf(vr is None, "PyGObject/GStreamer not available")
class Proxy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=cls.up.serve_forever, daemon=True).start()
        vr.VISION_UPSTREAM = f"http://127.0.0.1:{cls.up.server_port}"
        cls.front = ThreadingHTTPServer(("127.0.0.1", 0), vr.ApiHandler)
        cls.front.daemon_threads = True
        threading.Thread(target=cls.front.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.front.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.front.shutdown()
        cls.up.shutdown()

    def setUp(self):
        Upstream.seen.clear()

    def req(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(self.base + path, data=data, method=method)
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def test_which_paths_are_forwarded(self):
        for p in ("/vlm/query", "/vlm/detect", "/vlm/encode", "/vlm", "/vlm/", "/vlm/health?x=1"):
            self.assertTrue(vr._is_proxied(p), p)
        for p in ("/view", "/view/reset", "/snapshot", "/zoom", "/vlmx", "/findme", "/", "/zoom_on", "/find"):     # the last two were removed 2026-12-15
            self.assertFalse(vr._is_proxied(p), p)

    def test_post_body_and_status_are_relayed(self):
        code, h, data = self.req("POST", "/vlm/detect", {"target": "the shoes"})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(data)["echo"], {"target": "the shoes"})
        self.assertEqual(Upstream.seen[0][:3], ("POST", "/vlm/detect", b'{"target": "the shoes"}'))
        code, _, data = self.req("POST", "/vlm/detect", {"target": "unicorn"})
        self.assertEqual(code, 404)                          # upstream errors pass through
        self.assertIn("unicorn", json.loads(data)["error"])
        self.assertEqual(self.req("POST", "/vlm/query", {"question": "busy"})[0], 429)

    def test_host_header_is_forwarded(self):
        self.req("POST", "/vlm/detect", {"target": "x"})
        self.assertEqual(Upstream.seen[0][3], f"127.0.0.1:{self.front.server_port}")

    def test_binary_answer_and_headers_relayed(self):
        code, h, data = self.req("GET", "/vlm/picture/detect.png")
        self.assertEqual((code, h["Content-Type"], h["Cache-Control"]), (200, "image/png", "no-store"))
        self.assertEqual(data, b"\x89PNG\x00\x01binary")

    def test_query_string_is_kept(self):
        self.req("GET", "/vlm/health?verbose=1")
        self.assertEqual(Upstream.seen[0][1], "/vlm/health?verbose=1")

    def test_local_paths_are_not_forwarded(self):
        code, _, data = self.req("GET", "/view")
        self.assertEqual(code, 200)
        self.assertIn("zoom", json.loads(data))
        self.assertEqual(Upstream.seen, [])
        self.assertEqual(self.req("GET", "/nope")[0], 404)

    def test_oversized_body_refused_before_forwarding(self):
        r = urllib.request.Request(self.base + "/vlm/query", data=b"x" * 9000, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(r, timeout=5)
        self.assertEqual(cm.exception.code, 400)
        self.assertEqual(Upstream.seen, [])

    def test_retry_after_is_relayed(self):
        code, h, data = self.req("POST", "/vlm/query", {"question": "loading"})
        self.assertEqual(code, 503)
        self.assertEqual(h["Retry-After"], "42")
        self.assertEqual(json.loads(data)["code"], "vlm_loading")

    def test_upstream_down_gives_clean_502(self):
        saved = vr.VISION_UPSTREAM
        vr.VISION_UPSTREAM = "http://127.0.0.1:9"            # nothing listens there
        try:
            code, _, data = self.req("POST", "/vlm/query", {"question": "q"})
        finally:
            vr.VISION_UPSTREAM = saved
        self.assertEqual(code, 502)
        body = json.loads(data)
        self.assertIn("vision service unavailable", body["error"])
        self.assertEqual((body["code"], body["retry_after_s"]), ("vision_unavailable", 10))
        # and the local API still works
        self.assertEqual(self.req("GET", "/view")[0], 200)


if __name__ == "__main__":
    unittest.main()
