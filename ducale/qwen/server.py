"""The command model as a service: `python -m ducale.qwen.server MODELS_DIR [--port 8091]`, started at boot by ducale.service.

The Jetson loads the Qwen model once, when it boots (30 s on that board), and every `ducale` afterwards talks to it over HTTP, so a
prompt is available the moment the terminal opens. The protocol is the one of drone_ai_server.py's LLM endpoint, which is what
ducale.qwen.backends.HttpModel speaks:

    POST /llm         {"text": "go forward 10 m"}  ->  {"out": "mv 10 0 0", "ms": 63}      (503 while the model is loading)
    GET  /llm/health  ->  {"ok": true, "ready": true, "state": "ready", "model": "qwen05_v22"}   (state: loading | ready | failed)

The HTTP side comes up first, so a client that arrives while the model loads is told so and can wait. MODELS_DIR is either a model folder or
a folder whose `current` file names the run to serve (what scripts/deploy.sh writes). Local only: it binds 127.0.0.1.
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WARMUP = "go forward by 10 m"


def resolve(path):
    """A model folder, or the models folder whose `current` file names the run to serve."""
    current = os.path.join(path, "current")
    if os.path.isfile(current):
        with open(current) as f:
            return os.path.join(path, f.read().strip())
    return path


def model_name(path):
    p = Path(path.rstrip("/"))
    return p.parent.name if p.name == "merged" else p.name


class QwenServer:
    """An HTTP front for a model with translate(text); `loader()` builds the model (in the background, after the port is open)."""

    def __init__(self, loader, name, host="127.0.0.1", port=8091, log=print, warmed=None, gate=None, warm_after=None):
        """`warmed` (an Event) is set when the model is loaded and warmed up, or has failed; `gate` (an Event), when given, keeps the state at "loading" until it is
        set: drone_ai_server.py hosts this service next to the VLM and opens the gate once the VLM is ready (see docs/drone-ai.md, "one process").
        `warm_after` (an Event), when given, holds the first generation back until it is set: that generation captures the CUDA graph, and a
        capture fails any other GPU call, such as the VLM loader's torch.cuda.synchronize() (seen on 2026-12-09), so it runs while the VLM thread waits."""
        self.loader, self.name, self.log = loader, name, log
        self.warmed, self.gate, self.warm_after = warmed or threading.Event(), gate, warm_after
        self.state, self.error, self.model = "loading", None, None
        self._gpu = threading.Lock()                       # one generation at a time
        self.httpd = ThreadingHTTPServer((host, port), self._handler())
        self.port = self.httpd.server_port

    def _handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.rstrip("/") == "/llm/health":
                    return self._send(200, {"ok": outer.state == "ready", "ready": outer.state == "ready", "state": outer.state,
                                            "model": outer.name, **({"error": outer.error} if outer.error else {})})
                self._send(404, {"error": "not found"})

            def do_POST(self):
                if self.path.rstrip("/") != "/llm":
                    return self._send(404, {"error": "not found"})
                if outer.state != "ready":
                    return self._send(503, {"error": f"the model is {outer.state}" + (f": {outer.error}" if outer.error else "")})
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    text = str(json.loads(self.rfile.read(n))["text"]).replace("\n", " ").strip()[:500]
                    if not text:
                        return self._send(400, {"error": "empty text"})
                    t = time.monotonic()
                    with outer._gpu:
                        out = outer.model.translate(text)
                    self._send(200, {"out": out, "ms": round((time.monotonic() - t) * 1000)})
                except Exception as e:                     # a bad request must not take the service down
                    self._send(400, {"error": str(e)})
        return Handler

    def start(self):
        """Serve in the background and load the model in another thread; returns at once."""
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        t = time.monotonic()
        try:
            self.model = self.loader()
            self.log(f"model {self.name} loaded in {time.monotonic() - t:.1f} s")
            if self.warm_after is not None and not self.warm_after.wait(300):
                self.log("the first generation waited 300 s for the go-ahead; going on")
            t = time.monotonic()
            out = self.model.translate(WARMUP)             # the first generation is slower (kernels): not the user's
            self.log(f"warm-up: {out!r} in {time.monotonic() - t:.2f} s")
            self.warmed.set()
            if self.gate is not None:
                self.gate.wait()
            self.state = "ready"
        except Exception as e:
            self.error, self.state = f"{type(e).__name__}: {e}", "failed"
            self.log(f"model failed to load: {self.error}")
        finally:
            self.warmed.set()

    def wait(self):
        while self.state == "loading":
            time.sleep(0.2)
        return self.state

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("models", help="a model folder, or a folder with a `current` file naming the run")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    a = ap.parse_args(argv)
    path = resolve(a.models)

    def loader():
        from ducale.qwen.local import LocalModel         # torch and transformers are imported here, after the port is open
        return LocalModel(path)

    server = QwenServer(loader, model_name(path), a.host, a.port, log=lambda m: print(m, flush=True))
    print(f"ducale model service on http://{a.host}:{a.port}/llm, loading {path}", flush=True)
    server.start()
    if server.wait() == "failed":
        return 1                                       # systemd restarts it (a bounded number of times)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
