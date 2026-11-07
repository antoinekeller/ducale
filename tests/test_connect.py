import http.server
import threading
import time
import unittest

from ducale.connect import describe_connections, find_camera, find_drone
from ducale.link import DryRunLink, NoLink
from ducale.camera import DryRunCamera


class Stub(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


class FakeLink:
    def __init__(self, conn, delay=0.0, fail=None):
        self.conn, self.closed = conn, False
        if fail:
            raise RuntimeError(fail)
        time.sleep(delay)

    def close(self):
        self.closed = True


class Connect(unittest.TestCase):
    def test_camera_first_reachable_in_order_and_none_when_absent(self):
        srv = http.server.HTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        good = f"http://127.0.0.1:{srv.server_port}"
        self.assertEqual(find_camera(["http://127.0.0.1:9", good], 1).url, good)
        self.assertIsNone(find_camera(["http://127.0.0.1:9"], 1))

    def test_drone_found_in_candidate_order_and_losers_closed(self):
        made = []

        def make(conn, timeout=3):
            made.append(FakeLink(conn, delay=0.3 if conn == "a" else 0.0))
            return made[-1]
        link, problems = find_drone(["a", "b"], 2, make)
        self.assertEqual(link.conn, "a")
        self.assertEqual(problems, {})
        self.assertTrue(all(m.closed for m in made if m is not link))

    def test_drone_none_with_reasons(self):
        def make(conn, timeout=3):
            raise RuntimeError(f"no PX4 heartbeat on {conn}")
        link, problems = find_drone(["a"], 1, make)
        self.assertIsNone(link)
        self.assertIn("no PX4 heartbeat", problems["a"])

    def test_describe(self):
        self.assertEqual(describe_connections(DryRunLink(), DryRunCamera(), True), "dry-run")
        self.assertEqual(describe_connections(NoLink(), None), "drone: none, camera API: none")


if __name__ == "__main__":
    unittest.main()
