"""ducale/qwen/server.py (the model as a service, ducale.service on the Jetson) and how HttpModel talks to it."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale.qwen import server as qs
from ducale.__main__ import model_label
from ducale.qwen.backends import HttpModel, make_model


class Fake:
    def __init__(self):
        self.seen = []

    def translate(self, text):
        self.seen.append(text)
        return "mv 10 0 0" if "forward" in text else "q battery"


def post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=5) as r:
        return json.load(r)


class Service(unittest.TestCase):
    def serve(self, loader, name="qwen05_v10"):
        s = qs.QwenServer(loader, name, port=0, log=lambda m: None)
        self.addCleanup(s.close)
        s.start()
        return s, f"http://127.0.0.1:{s.port}"

    def test_a_model_is_served_after_loading_and_the_warm_up_is_not_the_users(self):
        model = Fake()
        s, base = self.serve(lambda: model)
        self.assertEqual(s.wait(), "ready")
        self.assertEqual(model.seen, [qs.WARMUP])                           # one generation before the first client
        self.assertEqual(get(base, "/llm/health"), {"ok": True, "ready": True, "state": "ready", "model": "qwen05_v10"})
        code, out = post(base, "/llm", {"text": "go forward 10 m"})
        self.assertEqual((code, out["out"]), (200, "mv 10 0 0"))
        self.assertIsInstance(out["ms"], int)
        self.assertEqual(post(base, "/llm", {"text": "  \n "})[0], 400)       # empty
        self.assertEqual(post(base, "/nope", {})[0], 404)

    def test_warmed_is_set_when_the_model_is_loaded_and_also_when_it_failed(self):
        warmed = threading.Event()
        s = qs.QwenServer(lambda: Fake(), "x", port=0, log=lambda m: None, warmed=warmed)
        self.addCleanup(s.close)
        s.start()
        self.assertTrue(warmed.wait(5))
        bad = threading.Event()

        def broken():
            raise RuntimeError("no model")
        b = qs.QwenServer(broken, "x", port=0, log=lambda m: None, warmed=bad)
        self.addCleanup(b.close)
        b.start()
        self.assertTrue(bad.wait(5))                                          # whoever waits for it (the VLM's warm-up) is never stuck
        self.assertEqual(b.wait(), "failed")

    def test_a_gate_keeps_the_service_loading_after_the_warm_up_until_it_opens(self):
        """drone_ai_server.py hosts the service next to the VLM: no request may reach the GPU while the VLM captures its CUDA graph."""
        warmed, gate = threading.Event(), threading.Event()
        s = qs.QwenServer(lambda: Fake(), "x", port=0, log=lambda m: None, warmed=warmed, gate=gate)
        self.addCleanup(s.close)
        s.start()
        base = f"http://127.0.0.1:{s.port}"
        self.assertTrue(warmed.wait(5))                                       # loaded and warmed up ...
        time.sleep(0.2)
        self.assertEqual(get(base, "/llm/health")["state"], "loading")        # ... but not served yet
        self.assertEqual(post(base, "/llm", {"text": "land"})[0], 503)
        gate.set()
        self.assertEqual(s.wait(), "ready")
        self.assertEqual(post(base, "/llm", {"text": "land"})[0], 200)

    def test_the_first_generation_waits_for_the_go_ahead(self):
        """It captures a CUDA graph, which fails every other GPU call (the VLM loader's synchronize): the model loads at once, the warm-up waits."""
        model, warmed, go = Fake(), threading.Event(), threading.Event()
        s = qs.QwenServer(lambda: model, "x", port=0, log=lambda m: None, warmed=warmed, warm_after=go)
        self.addCleanup(s.close)
        s.start()
        time.sleep(0.4)
        self.assertEqual(model.seen, [])                                      # loaded, but no generation yet
        self.assertFalse(warmed.is_set())
        go.set()
        self.assertEqual(s.wait(), "ready")
        self.assertEqual(model.seen, [qs.WARMUP])

    def test_while_loading_it_answers_503_and_health_says_so(self):
        gate = threading.Event()

        def slow():
            gate.wait(5)
            return Fake()
        s, base = self.serve(slow)
        self.assertEqual(get(base, "/llm/health")["state"], "loading")
        self.assertFalse(get(base, "/llm/health")["ready"])
        code, out = post(base, "/llm", {"text": "land"})
        self.assertEqual(code, 503)
        self.assertIn("loading", out["error"])
        gate.set()
        self.assertEqual(s.wait(), "ready")
        self.assertEqual(post(base, "/llm", {"text": "land"})[0], 200)

    def test_a_model_that_fails_to_load_is_reported_not_hidden(self):
        def broken():
            raise RuntimeError("model folder not found: /x")
        s, base = self.serve(broken)
        self.assertEqual(s.wait(), "failed")
        h = get(base, "/llm/health")
        self.assertEqual((h["state"], h["ok"]), ("failed", False))
        self.assertIn("model folder not found", h["error"])
        self.assertEqual(post(base, "/llm", {"text": "land"})[0], 503)

    def test_current_names_the_run_and_a_plain_folder_is_itself(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "qwen05_v10"))
            open(os.path.join(d, "current"), "w").write("qwen05_v10\n")
            self.assertEqual(qs.resolve(d), os.path.join(d, "qwen05_v10"))
            self.assertEqual(qs.resolve(os.path.join(d, "qwen05_v10")), os.path.join(d, "qwen05_v10"))
        self.assertEqual(qs.model_name("/m/runs/qwen05_v10/merged"), "qwen05_v10")
        self.assertEqual(qs.model_name("/home/nano/drone-ai/models/qwen05_v10/"), "qwen05_v10")

    def test_only_this_machine_can_reach_it(self):
        s = qs.QwenServer(lambda: Fake(), "x", port=0, log=lambda m: None)
        self.addCleanup(s.httpd.server_close)
        self.assertEqual(s.httpd.server_address[0], "127.0.0.1")


class Client(unittest.TestCase):
    def test_http_model_waits_for_a_service_that_is_still_loading(self):
        gate = threading.Event()

        def slow():
            gate.wait(5)
            return Fake()
        s = qs.QwenServer(slow, "qwen05_v10", port=0, log=lambda m: None)
        self.addCleanup(s.close)
        s.start()
        threading.Timer(1.2, gate.set).start()
        t0 = time.time()
        m = HttpModel(f"http://127.0.0.1:{s.port}", wait=10)
        self.assertGreater(time.time() - t0, 0.8)                           # it waited
        self.assertEqual((m.run, m.translate("go forward 10 m")), ("qwen05_v10", "mv 10 0 0"))
        self.assertEqual(model_label(f"http://127.0.0.1:{s.port}", None, m), "Qwen2.5-0.5B LoRA v10")

    def test_http_model_gives_up_on_a_failed_or_endless_load_and_says_why(self):
        def broken():
            raise RuntimeError("out of memory")
        s = qs.QwenServer(broken, "x", port=0, log=lambda m: None)
        self.addCleanup(s.close)
        s.start()
        s.wait()
        with self.assertRaises(RuntimeError) as cm:
            HttpModel(f"http://127.0.0.1:{s.port}", wait=5)
        self.assertIn("out of memory", str(cm.exception))
        gate = threading.Event()
        s2 = qs.QwenServer(lambda: (gate.wait(5), Fake())[1], "y", port=0, log=lambda m: None)
        self.addCleanup(s2.close)
        self.addCleanup(gate.set)
        s2.start()
        with self.assertRaises(RuntimeError) as cm:
            HttpModel(f"http://127.0.0.1:{s2.port}", wait=1.5)
        self.assertIn("still loading", str(cm.exception))

    def test_right_after_boot_the_client_waits_for_a_port_that_is_not_open_yet_when_told_a_service_is_expected(self):
        import socket
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()                                                       # a free port nobody listens on yet
        started = {}

        def late():
            time.sleep(1.5)
            started["s"] = qs.QwenServer(lambda: Fake(), "qwen05_v21", port=port, log=lambda m: None)
            started["s"].start()
        threading.Thread(target=late, daemon=True).start()
        t = time.monotonic()
        m = HttpModel(f"http://127.0.0.1:{port}", wait=20, retry_refused=True)
        self.assertGreater(time.monotonic() - t, 1.0)                      # it waited for the port, then for the model
        self.assertEqual(m.run, "qwen05_v21")
        self.addCleanup(lambda: started["s"].close())

    def test_no_service_at_all_is_an_error_at_once(self):
        t0 = time.time()
        with self.assertRaises(RuntimeError):
            make_model("http://127.0.0.1:9", "")
        self.assertLess(time.time() - t0, 3)

    def test_an_older_server_without_a_health_endpoint_still_works(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Old(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(404)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                body = json.dumps({"out": "q battery"}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Old)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        m = HttpModel(f"http://127.0.0.1:{srv.server_port}")
        self.assertEqual((m.run, m.translate("battery?")), (None, "q battery"))


if __name__ == "__main__":
    unittest.main()


class Launcher(unittest.TestCase):
    """ducale/bin/ducale on the Jetson (no platform/ folder next to it) points DRONE_LLM at ducale.service when it is up."""

    def run_launcher(self, state, env_llm=None, one_process=False):
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "bin"))
            os.makedirs(os.path.join(d, "ducale"))
            os.makedirs(os.path.join(d, "stub"))
            shutil.copy(os.path.join(ROOT, "ducale", "bin", "ducale"), os.path.join(d, "bin", "ducale"))
            open(os.path.join(d, "ducale", "__init__.py"), "w").close()
            with open(os.path.join(d, "stub", "systemctl"), "w") as f:       # a systemctl that reports the unit's state
                unit = "ExecStart=/x/python drone_ai_server.py --no-llm" + (" --qwen-models /m" if one_process else "")
                f.write(f'#!/bin/bash\nif [ "$1" = cat ]; then echo "{unit}"; else echo {state}; fi\n')
            with open(os.path.join(d, "stub", "python"), "w") as f:          # stands in for python: prints what the launcher set
                f.write('#!/bin/bash\necho "LLM=${DRONE_LLM:-unset} MAV=$DRONE_MAVLINK"\n')
            for n in ("systemctl", "python"):
                os.chmod(os.path.join(d, "stub", n), 0o755)
            env = dict(os.environ, PATH=os.path.join(d, "stub") + os.pathsep + os.environ["PATH"],
                       DUCALE_PYTHON=os.path.join(d, "stub", "python"))
            env.pop("DRONE_LLM", None)
            if env_llm:
                env["DRONE_LLM"] = env_llm
            return subprocess.run(["bash", os.path.join(d, "bin", "ducale")], capture_output=True, text=True, env=env, timeout=20).stdout.strip()

    def test_an_active_or_loading_service_is_used_and_anything_else_falls_back_to_loading_the_model_itself(self):
        self.assertIn("LLM=http://127.0.0.1:8091", self.run_launcher("active"))
        self.assertIn("LLM=http://127.0.0.1:8091", self.run_launcher("activating"))
        self.assertIn("LLM=unset", self.run_launcher("inactive"))
        self.assertIn("LLM=unset", self.run_launcher("failed"))
        self.assertIn("MAV=tcp:127.0.0.1:5760", self.run_launcher("active"))

    def test_in_the_one_process_layout_the_service_is_vlm_server_even_though_ducale_service_is_off(self):
        """2026-12-08: ducale.service disabled (inactive) and drone-ai serving /llm: the launcher fell back to loading a second Qwen inside ducale."""
        self.assertIn("LLM=http://127.0.0.1:8091", self.run_launcher("inactive", one_process=True))
        self.assertIn("LLM=http://127.0.0.1:8091", self.run_launcher("failed", one_process=True))
        self.assertIn("LLM=unset", self.run_launcher("inactive", one_process=False))          # a drone-ai without --qwen-models serves no Qwen

    def test_the_launcher_says_that_a_service_is_expected_so_that_the_client_waits_for_the_port(self):
        import re
        src = open(os.path.join(ROOT, "ducale", "bin", "ducale")).read()
        self.assertTrue(re.search(r'\[ -n "\$DRONE_LLM" \] && export DUCALE_LLM_WAIT=1', src))

    def test_an_explicit_llm_is_never_overridden(self):
        self.assertIn("LLM=thor", self.run_launcher("active", env_llm="thor"))
