"""Tests for platform/jetson/services/webserver/webserver.py (stdlib only; systemctl is faked)."""
import importlib.util
import json
import os
import threading
import re
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import yaml
except ImportError:                                        # the spec tests then skip
    yaml = None

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "webserver", os.path.join(HERE, "..", "platform", "jetson", "services", "webserver", "webserver.py"))
ns = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)

MEMINFO = """MemTotal:        7620000 kB
MemFree:          300000 kB
MemAvailable:    2000000 kB
SwapTotal:       3810000 kB
SwapFree:        3800000 kB
"""
SYSTEMCTL = """video-streaming.service loaded active   running Video streaming
drone-ai.service        loaded active   running Drone AI
hotspot.service         loaded failed   failed  Hotspot
cups.service            loaded failed   failed  CUPS
ssh.service             loaded active   running OpenBSD Secure Shell server
"""


class Parsing(unittest.TestCase):
    def test_meminfo_in_megabytes_with_used_as_total_minus_available(self):
        m = ns.parse_meminfo(MEMINFO)
        self.assertEqual((m["total"], m["available"], m["used"]), (7441, 1953, 5488))
        self.assertEqual(m["swap_used"], 10)
        self.assertEqual(ns.parse_meminfo("nothing"), {})

    def test_the_project_services_come_in_order_a_missing_one_says_so_and_only_failed_others_are_added(self):
        rows = ns.services(ns.parse_systemctl(SYSTEMCTL), units=["drone-ai", "video-streaming", "hotspot", "mavlink-router"])
        self.assertEqual([r["name"] for r in rows], ["drone-ai", "video-streaming", "hotspot", "mavlink-router", "cups"])
        self.assertEqual(rows[2]["active"], "failed")
        self.assertEqual((rows[3]["active"], rows[3]["sub"]), ("missing", "not installed"))      # not in the listing
        self.assertNotIn("ssh", [r["name"] for r in rows])                                       # running and not ours: not shown

    def test_gpu_load_is_per_mille(self):
        self.assertEqual(ns.gpu_percent("523"), 52)
        self.assertIsNone(ns.gpu_percent(None))
        self.assertIsNone(ns.gpu_percent("x"))


class Fake:
    def __call__(self, cmd, timeout=3):
        return SYSTEMCTL


class Page(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.status = ns.Status(None, runner=Fake())
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), ns.make_handler(cls.status))
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as r:
            return r.status, r.headers["Content-Type"], r.read()

    def test_the_page_and_the_json(self):
        code, ctype, body = self.get("/")
        self.assertEqual((code, ctype.split(";")[0]), (200, "text/html"))
        self.assertIn(b"webserver", body)
        self.assertIn(b"api/status", body)                          # a relative URL: it works behind any prefix
        code, ctype, body = self.get("/api/status")
        d = json.loads(body)
        self.assertEqual(ctype, "application/json")
        self.assertEqual([s["name"] for s in d["services"]][:2], ["video-streaming", "drone-ai"])
        self.assertIn("error", d["monitor"])                        # no wifi-monitor module given here: the page says so instead of failing

    def test_the_camera_page_has_the_buttons_and_every_page_the_same_tabs(self):
        code, ctype, body = self.get("/camera")
        self.assertEqual((code, ctype.split(";")[0]), (200, "text/html"))
        for needle in (b'id="start"', b'id="stop"', b"/camera/record"):
            self.assertIn(needle, body)
        self.assertEqual(self.get("/camera/")[2], body)
        for path, tab in (("/", b'<a class="on" href="/">Status'), ("/camera", b'<a class="on" href="/camera">Camera'), ("/docs", b'<a class="on" href="/docs">API')):
            html = self.get(path)[2]
            self.assertIn(tab, html, path)
            self.assertEqual(html.count(b'class="on"'), 1, path)
            self.assertIn(b'href="/camera">Camera', html, path)

    def test_unknown_paths_are_404_and_nothing_can_be_changed(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.get("/nope")
        self.assertEqual(cm.exception.code, 404)
        req = urllib.request.Request(self.base + "/api/status", data=b"{}", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(cm.exception.code, 405)                     # the Status tab is read-only: only /camera/... takes a POST

    def test_one_sample_is_shared_between_browsers(self):
        n = []
        st = ns.Status(None, runner=lambda cmd, timeout=3: n.append(cmd[0]) or "")
        st.get()
        st.get()
        self.assertEqual(n.count("systemctl"), 1)


class FakeCamera(BaseHTTPRequestHandler):
    """Stands for the video service on :8080."""
    seen = []

    def log_message(self, *a):
        pass

    def _reply(self, code, ctype, data, extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        FakeCamera.seen.append(("GET", self.path, self.headers.get("Host"), b""))
        if self.path.startswith("/snapshot"):
            return self._reply(200, "image/jpeg", b"\xff\xd8jpeg", [("X-Rect", "0,0,3840,2160")])
        if self.path == "/vlm/health":
            return self._reply(503, "application/json", b'{"error": "loading", "retry_after_s": 7}', [("Retry-After", "7")])
        self._reply(200, "application/json", b'{"zoom": 1.0}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        FakeCamera.seen.append(("POST", self.path, self.headers.get("Host"), body))
        self._reply(200, "application/json", b'{"ok": true}')


class Docs(unittest.TestCase):
    """The API tab: Swagger UI served from here, the spec, and "Try it out" forwarded to the camera API."""

    @classmethod
    def setUpClass(cls):
        cls.cam = ThreadingHTTPServer(("127.0.0.1", 0), FakeCamera)
        threading.Thread(target=cls.cam.serve_forever, daemon=True).start()
        cls.web = ThreadingHTTPServer(("127.0.0.1", 0), ns.make_handler(ns.Status(None, runner=Fake()), camera=f"http://127.0.0.1:{cls.cam.server_port}"))
        threading.Thread(target=cls.web.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.web.server_port}"

    @classmethod
    def tearDownClass(cls):
        for srv in (cls.web, cls.cam):
            srv.shutdown()
            srv.server_close()

    def setUp(self):
        FakeCamera.seen.clear()

    def call(self, path, data=None, headers=None):
        req = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def test_the_docs_page_loads_swagger_from_this_server_not_from_a_cdn(self):
        code, h, body = self.call("/docs")
        self.assertEqual(code, 200)
        text = body.decode()
        self.assertIn("swagger-ui/swagger-ui-bundle.js", text)
        self.assertIn("openapi.yaml", text)
        self.assertNotIn("http://", text.replace("http://www.w3.org", ""))
        self.assertNotIn("https://", text)                          # nothing is fetched from the internet: the Jetson is often offline
        for name in ("swagger-ui-bundle.js", "swagger-ui.css", "LICENSE", "NOTICE"):
            code, _, data = self.call("/swagger-ui/" + name)
            self.assertEqual(code, 200, name)
            self.assertGreater(len(data), 10)
        self.assertIn(b'href="/docs"', self.call("/")[2])             # the Status tab links to the API tab

    def test_only_the_listed_swagger_files_are_served(self):
        for path in ("/swagger-ui/../webserver.py", "/swagger-ui/..%2fwebserver.py", "/swagger-ui/nope.js", "/swagger-ui/"):
            self.assertEqual(self.call(path)[0], 404, path)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_the_spec_is_yaml_openapi_with_a_server_that_goes_through_this_address(self):
        code, h, body = self.call("/openapi.yaml")
        spec = yaml.safe_load(body)
        self.assertEqual((code, h["Content-Type"].split(";")[0]), (200, "application/yaml"))
        self.assertTrue(spec["openapi"].startswith("3."))
        self.assertEqual(spec["servers"][0]["url"], "/camera")

    def test_try_it_out_is_forwarded_to_the_camera_api(self):
        code, _, body = self.call("/camera/view", b'{"zoom": 3}', {"Content-Type": "application/json", "Host": "192.168.55.1"})
        self.assertEqual((code, json.loads(body)), (200, {"ok": True}))
        method, path, host, sent = FakeCamera.seen[-1]
        self.assertEqual((method, path, sent), ("POST", "/view", b'{"zoom": 3}'))
        self.assertEqual(host, "192.168.55.1:8080")                  # so that overlay URLs in the answers point at an address that works
        code, h, body = self.call("/camera/snapshot?zoom=2")
        self.assertEqual((code, h["Content-Type"], h["X-Rect"], body[:2]), (200, "image/jpeg", "0,0,3840,2160", b"\xff\xd8"))
        self.assertEqual(FakeCamera.seen[-1][1], "/snapshot?zoom=2")

    def test_the_service_s_errors_are_relayed_as_they_are(self):
        code, h, body = self.call("/camera/vlm/health")
        self.assertEqual((code, h["Retry-After"], json.loads(body)["retry_after_s"]), (503, "7", 7))

    def test_only_camera_api_paths_are_forwarded(self):
        for path in ("/camera/etc/passwd", "/camera/../view", "/camera/viewer", "/camera/track/other",
                     "/camera/zoom_on", "/camera/find", "/camera/view/reset", "/camera/vlm/points", "/camera/vlm/last"):         # (removed routes)
            self.assertEqual(self.call(path)[0], 404, path)
        self.assertEqual(FakeCamera.seen, [])                        # nothing reached the camera API
        self.assertEqual(self.call("/view", b"{}")[0], 405)           # a POST anywhere else than /camera/ is refused

    def test_a_camera_api_that_does_not_answer_is_a_502(self):
        web = ThreadingHTTPServer(("127.0.0.1", 0), ns.make_handler(ns.Status(None, runner=Fake()), camera="http://127.0.0.1:1"))
        threading.Thread(target=web.serve_forever, daemon=True).start()
        self.addCleanup(web.server_close)
        self.addCleanup(web.shutdown)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{web.server_port}/camera/view", timeout=5)
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 502)
        else:
            self.fail("expected a 502")

    def test_only_localhost_the_hotspot_and_usb_are_answered(self):
        self.assertTrue(all(ns.allowed(ip) for ip in ("127.0.0.1", "10.42.0.7", "192.168.55.100")))
        self.assertFalse(any(ns.allowed(ip) for ip in ("192.168.1.20", "8.8.8.8", "10.42.1.5", "not an ip")))
        web = ThreadingHTTPServer(("127.0.0.1", 0), ns.make_handler(ns.Status(None, runner=Fake()), nets=[ns.ipaddress.ip_network("10.0.0.0/8")]))
        threading.Thread(target=web.serve_forever, daemon=True).start()
        self.addCleanup(web.server_close)
        self.addCleanup(web.shutdown)
        for path in ("/", "/api/status", "/docs", "/camera/view"):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{web.server_port}{path}", timeout=5)
            except urllib.error.HTTPError as e:
                self.assertEqual(e.code, 403, path)
            else:
                self.fail(f"{path} answered a client outside the allowed networks")


class Videos(unittest.TestCase):
    """The Camera tab's player: the recordings folder, listed and served read-only, with Range so that a <video> can seek."""

    @classmethod
    def setUpClass(cls):
        import shutil
        import tempfile
        cls.dir = tempfile.mkdtemp()
        cls.shutil = shutil
        cls.data = bytes(range(256)) * 40                                     # 10240 bytes
        for name in ("2026-12-14_10-02-11", "2026-12-15_19-31-38"):
            with open(os.path.join(cls.dir, name + ".mp4"), "wb") as f:
                f.write(cls.data)
        with open(os.path.join(cls.dir, "2026-12-15_19-31-38.events.jsonl"), "w") as f:
            f.write('{"kind": "recording"}\n')
        with open(os.path.join(cls.dir, "secret.txt"), "w") as f:
            f.write("not a recording")
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), ns.make_handler(ns.Status(None, runner=Fake()), videos=cls.dir))
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.shutil.rmtree(cls.dir, ignore_errors=True)

    def get(self, path, headers=None):
        req = urllib.request.Request(self.base + path, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def test_the_list_is_newest_first_with_sizes_and_whether_events_exist(self):
        code, _, body = self.get("/api/recordings")
        rows = json.loads(body)
        self.assertEqual([r["name"] for r in rows], ["2026-12-15_19-31-38", "2026-12-14_10-02-11"])
        self.assertEqual([r["events"] for r in rows], [True, False])
        self.assertEqual(rows[0]["mb"], 0.0)

    def test_a_missing_folder_is_an_empty_list(self):
        self.assertEqual(ns.list_recordings("/nonexistent/folder"), [])

    def test_the_whole_file_is_served_as_video_with_range_support_announced(self):
        code, h, body = self.get("/video/2026-12-15_19-31-38.mp4")
        self.assertEqual((code, h["Content-Type"], h["Accept-Ranges"], body), (200, "video/mp4", "bytes", self.data))
        self.assertNotIn("Content-Disposition", h)

    def test_ranges_give_206_with_the_right_bytes(self):
        code, h, body = self.get("/video/2026-12-15_19-31-38.mp4", {"Range": "bytes=100-199"})
        self.assertEqual((code, h["Content-Range"], body), (206, "bytes 100-199/10240", self.data[100:200]))
        code, h, body = self.get("/video/2026-12-15_19-31-38.mp4", {"Range": "bytes=10000-"})
        self.assertEqual((code, body), (206, self.data[10000:]))
        code, h, body = self.get("/video/2026-12-15_19-31-38.mp4", {"Range": "bytes=-50"})
        self.assertEqual((code, body), (206, self.data[-50:]))

    def test_a_range_outside_the_file_is_416(self):
        code, h, _ = self.get("/video/2026-12-15_19-31-38.mp4", {"Range": "bytes=99999-"})
        self.assertEqual((code, h["Content-Range"]), (416, "bytes */10240"))

    def test_download_asks_the_browser_to_save_it(self):
        code, h, _ = self.get("/video/2026-12-15_19-31-38.mp4?download=1")
        self.assertEqual((code, h["Content-Disposition"]), (200, 'attachment; filename="2026-12-15_19-31-38.mp4"'))
        code, h, body = self.get("/video/2026-12-15_19-31-38.events.jsonl")
        self.assertEqual((code, h["Content-Type"], body), (200, "application/x-ndjson", b'{"kind": "recording"}\n'))

    def test_only_recordings_are_served_nothing_else_in_the_folder_nor_outside_it(self):
        for path in ("/video/secret.txt", "/video/..%2Fetc%2Fpasswd", "/video/../webserver.py", "/video/.hidden.mp4", "/video/nope.mp4", "/video/",
                     "/video/%2e%2e/x.mp4", "/video/2026-12-15_19-31-38.mp4/x"):
            self.assertEqual(self.get(path)[0], 404, path)

    def test_nothing_can_be_written_through_it(self):
        req = urllib.request.Request(self.base + "/video/x.mp4", data=b"x", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(cm.exception.code, 405)

    def test_parse_range(self):
        self.assertIsNone(ns.parse_range(None, 100))
        self.assertIsNone(ns.parse_range("bytes=0-1,5-6", 100))               # several ranges: the whole file is sent
        self.assertEqual(ns.parse_range("bytes=10-500", 100), (10, 99))
        self.assertEqual(ns.parse_range("bytes=-0", 100), "bad")
        self.assertEqual(ns.parse_range("bytes=50-10", 100), "bad")


class DeleteVideo(unittest.TestCase):
    """DELETE /video/<name>.mp4 (the Camera tab's bin icon): removes the video and its events file, never the one being recorded."""

    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp()
        for n in ("a.mp4", "a.events.jsonl", "b.mp4", "secret.txt"):
            with open(os.path.join(self.dir, n), "w") as f:
                f.write("x")
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), ns.make_handler(ns.Status(None, runner=Fake()), videos=self.dir))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_port}"

    def tearDown(self):
        import shutil
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def delete(self, path):
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + path, method="DELETE"), timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def test_deletes_the_video_and_its_events_file_only(self):
        self.assertEqual(self.delete("/video/a.mp4"), 200)
        self.assertEqual(sorted(os.listdir(self.dir)), ["b.mp4", "secret.txt"])

    def test_missing_and_non_video_and_traversal_names_are_refused(self):
        self.assertEqual(self.delete("/video/zzz.mp4"), 404)
        self.assertEqual(self.delete("/video/secret.txt"), 404)
        self.assertEqual(self.delete("/video/a.events.jsonl"), 404)
        self.assertEqual(self.delete("/video/..%2Fx.mp4"), 404)
        self.assertEqual(self.delete("/api/status"), 405)
        self.assertEqual(len(os.listdir(self.dir)), 4)

    def test_the_video_being_recorded_is_refused(self):
        class Cam(BaseHTTPRequestHandler):
            def do_GET(self):
                body = b'{"active": true, "name": "b"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        cam = ThreadingHTTPServer(("127.0.0.1", 0), Cam)
        threading.Thread(target=cam.serve_forever, daemon=True).start()
        srv = ThreadingHTTPServer(("127.0.0.1", 0), ns.make_handler(ns.Status(None, runner=Fake()),
                                                                      camera=f"http://127.0.0.1:{cam.server_port}", videos=self.dir))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            for name, code in (("b", 409), ("a", 200)):
                req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/video/{name}.mp4", method="DELETE")
                try:
                    with urllib.request.urlopen(req, timeout=5) as r:
                        got = r.status
                except urllib.error.HTTPError as e:
                    got = e.code
                self.assertEqual(got, code)
        finally:
            srv.shutdown(); srv.server_close(); cam.shutdown(); cam.server_close()
        self.assertTrue(os.path.exists(os.path.join(self.dir, "b.mp4")))


class RecordDir(unittest.TestCase):
    def test_the_env_wins_then_the_nvme_when_writable_then_the_card(self):
        import unittest.mock as mock
        with mock.patch.dict(os.environ, {"DUCALE_RECORD_DIR": "/somewhere"}):
            self.assertEqual(ns.record_dir(), "/somewhere")
        env = {k: v for k, v in os.environ.items() if k != "DUCALE_RECORD_DIR"}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(ns.os, "access", lambda p, m: p == "/data/video"):
                self.assertEqual(ns.record_dir(), "/data/video")
            with mock.patch.object(ns.os, "access", lambda p, m: False):
                self.assertEqual(ns.record_dir(), "/home/nano/video")

    def test_it_is_the_same_rule_as_the_video_service(self):
        root = os.path.join(HERE, "..", "platform", "jetson", "services", "video-streaming", "video-rtsp.py")
        with open(root) as f:
            src = f.read()
        self.assertIn('RECORD_DIR_NVME, RECORD_DIR_CARD = "/data/video", "/home/nano/video"', src)
        self.assertIn('os.environ.get("DUCALE_RECORD_DIR") or (RECORD_DIR_NVME if os.access(RECORD_DIR_NVME, os.W_OK) else RECORD_DIR_CARD)', src)


class Spec(unittest.TestCase):
    """The spec cannot rot: a route in the code and not in openapi.yaml (or the other way round) fails here."""
    ROOT = os.path.join(HERE, "..", "platform", "jetson", "services")

    @classmethod
    def setUpClass(cls):
        if yaml is None:
            raise unittest.SkipTest("PyYAML not installed")
        with open(os.path.join(cls.ROOT, "webserver", "openapi.yaml")) as f:
            cls.spec = yaml.safe_load(f)

    def source(self, *parts):
        with open(os.path.join(self.ROOT, *parts)) as f:
            return f.read()

    def routes_in_the_code(self):
        video = self.source("video-streaming", "video-rtsp.py")
        vision = self.source("vision-api", "vision-api.py")
        paths = set(re.findall(r'(?:path|sub) == "(/[\w/]+)"', video))
        paths |= set(re.findall(r'^    "(/[\w/]+)": op_', vision, re.M))                        # the ROUTES table of the vision service
        paths |= set(re.findall(r'path == "(/vlm/\w+)"', vision))                              # /vlm/health
        return paths

    def test_the_documented_paths_are_exactly_the_ones_in_the_code(self):
        code, doc = self.routes_in_the_code(), set(self.spec["paths"])
        self.assertEqual(code - doc, set(), "in the code, not in openapi.yaml")
        self.assertEqual(doc - code, set(), "in openapi.yaml, not in the code")

    def test_every_documented_path_can_be_forwarded_and_nothing_else_of_the_recorder(self):
        for path in self.spec["paths"]:
            self.assertTrue(ns.CAMERA_PATHS.match(path), path)
        for path in ("/record/delete", "/record/start/x", "/recordings"):
            self.assertFalse(ns.CAMERA_PATHS.match(path), path)

    def test_every_reference_resolves_and_every_operation_has_a_unique_id(self):
        text = json.dumps(self.spec)
        for name in set(re.findall(r'#/components/schemas/(\w+)', text)):
            self.assertIn(name, self.spec["components"]["schemas"], name)
        ids = [op["operationId"] for item in self.spec["paths"].values() for op in item.values()]
        self.assertEqual(len(ids), len(set(ids)))


class Monitor(unittest.TestCase):
    def test_the_sampler_of_wifi_monitor_is_found_in_the_repo(self):
        mod = ns.load_monitor()
        self.assertIsNotNone(mod)
        self.assertTrue(hasattr(mod, "Sampler"))


if __name__ == "__main__":
    unittest.main()
