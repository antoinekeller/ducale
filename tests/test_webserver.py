"""Tests for platform/jetson/services/webserver/webserver.py (stdlib only; systemctl is faked)."""
import importlib.util
import json
import os
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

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

    def test_unknown_paths_are_404_and_nothing_can_be_changed(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.get("/nope")
        self.assertEqual(cm.exception.code, 404)
        req = urllib.request.Request(self.base + "/api/status", data=b"{}", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(cm.exception.code, 501)                     # the handler has no POST: read-only

    def test_one_sample_is_shared_between_browsers(self):
        n = []
        st = ns.Status(None, runner=lambda cmd, timeout=3: n.append(cmd[0]) or "")
        st.get()
        st.get()
        self.assertEqual(n.count("systemctl"), 1)


class Monitor(unittest.TestCase):
    def test_the_sampler_of_wifi_monitor_is_found_in_the_repo(self):
        mod = ns.load_monitor()
        self.assertIsNotNone(mod)
        self.assertTrue(hasattr(mod, "Sampler"))


if __name__ == "__main__":
    unittest.main()
