import http.server
import threading
import time
import unittest

from ducale.devices.connect import describe_connections, find_camera, find_drone
from ducale.devices.link import DryRunLink, NoLink
from ducale.devices.camera import DryRunCamera


class Stub(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


class VlmStub(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        import json
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        VlmStub.seen.append((self.path, body))
        data = json.dumps({"question": body["question"], "answer": "A man is waving."}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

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

    def test_a_question_goes_to_the_vlm_endpoint_and_the_answer_comes_back(self):
        from ducale.devices.camera import Camera
        from ducale.executor import Executor
        srv = http.server.HTTPServer(("127.0.0.1", 0), VlmStub)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        cam = Camera(f"http://127.0.0.1:{srv.server_port}")
        out = Executor(DryRunLink(echo=False), cam).run({"fn": "ask_vlm", "args": {"question": "what is the man doing"}})
        self.assertTrue(out.startswith("A man is waving."), out)
        self.assertEqual(VlmStub.seen[-1], ("/vlm/query", {"question": "what is the man doing", "source": "view"}))

    def test_describe(self):
        self.assertEqual(describe_connections(DryRunLink(), DryRunCamera(), True), "dry-run")
        self.assertEqual(describe_connections(NoLink(), None), "drone: none, camera: none")


if __name__ == "__main__":
    unittest.main()
