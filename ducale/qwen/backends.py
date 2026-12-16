"""Where the command model runs: in this process, in a helper process (the Jetson), on a GPU box over SSH, or behind an HTTP endpoint.

All have translate(text) -> the model's compact answer, and close(). The model is only loaded when ducale starts, and gone when it exits."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

from .local import LocalModel

REMOTE = ("bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate drone_llm "
          "&& cd ~/drone_llm && python chat.py --raw --model {model} 2>/dev/null'")


class ProcessModel:
    """A model running in a child process that speaks one line each way: it prints READY once loaded, then answers every input
    line with `OUT:<compact answer>`. SSHModel is this on a GPU box, WorkerModel on this machine in another python."""

    where = "the model process"

    def __init__(self, cmd, cwd=None):
        self.err = tempfile.TemporaryFile()                  # what the child says on stderr, for the error message
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1, cwd=cwd)
        for line in self.p.stdout:
            if line.strip() == "READY":
                return
        raise RuntimeError(f"{self.where} did not start{self._why()}")

    def _why(self):
        self.err.seek(0)
        tail = self.err.read().decode(errors="replace").strip().splitlines()[-3:]
        return f": {' | '.join(tail)}" if tail else ""

    def translate(self, text):
        self.p.stdin.write(text.replace("\n", " ") + "\n")
        self.p.stdin.flush()
        for line in self.p.stdout:
            if line.startswith("OUT:"):
                return line[4:].strip()
        raise RuntimeError(f"{self.where} stopped{self._why()}")

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()


class SSHModel(ProcessModel):
    """Keeps chat.py --raw running on a remote GPU box; one prompt line in, one compact-output line out."""

    def __init__(self, host, model):
        self.where = f"the model on {host}"
        super().__init__(["ssh", "-o", "BatchMode=yes", host, REMOTE.format(model=model)])


class WorkerModel(ProcessModel):
    """The model in its own process, run by another python (DUCALE_MODEL_PYTHON) than ducale's: on the Jetson ducale runs with
    the system python (pymavlink, textual) and the model with the VLM's environment (torch, transformers). It lives as long as ducale."""

    where = "the model worker"

    def __init__(self, python, path):
        super().__init__([python, "-u", "-m", "ducale.qwen.worker", path], cwd=str(Path(__file__).resolve().parent.parent.parent))


class HttpModel:
    """Qwen served over HTTP: ducale.qwen.server (ducale.service on the Jetson) or drone_ai_server.py; POST /llm. Same interface as
    SSHModel / LocalModel. While the service is still loading the model (right after boot) this waits for it, up to `wait` seconds."""

    def __init__(self, url, wait=300, retry_refused=None):
        """retry_refused: also wait while the port is not open yet (right after boot, before the service listens). Default: when $DUCALE_LLM_WAIT is set (the Jetson launcher
        sets it when it knows that a service should be there); otherwise a refused connection is an error at once."""
        import time
        import urllib.error
        import urllib.request
        self._urlopen, self._Request = urllib.request.urlopen, urllib.request.Request
        self.base = url.rstrip("/")
        self.url = self.base + "/llm"
        self.run = None     # the fine-tune the server runs (qwen05_v22), for the header; an older server may not say
        if retry_refused is None:
            retry_refused = bool(os.environ.get("DUCALE_LLM_WAIT"))
        deadline = time.monotonic() + wait
        while True:
            try:
                health = json.load(self._urlopen(self._Request(self.base + "/llm/health"), timeout=5))
            except urllib.error.HTTPError:
                health = None                         # a server without the health endpoint: ask it something instead
            except Exception as e:
                refused = isinstance(e, ConnectionRefusedError) or isinstance(getattr(e, "reason", None), ConnectionRefusedError)
                if retry_refused and refused and time.monotonic() < deadline:
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"LLM endpoint {self.url} failed: {e}") from None
            if health is None:
                self._call("ping")
                return
            if health.get("state") == "failed":
                raise RuntimeError(f"the model service could not load the model: {health.get('error', 'unknown error')}")
            if health.get("ready", True):
                self.run = health.get("model")
                return
            if time.monotonic() > deadline:
                raise RuntimeError(f"the model service is still loading after {wait:.0f} s ({self.url})")
            time.sleep(1.0)

    def _call(self, text):
        req = self._Request(self.url, data=json.dumps({"text": text}).encode(), method="POST")
        try:
            return json.load(self._urlopen(req, timeout=60))["out"]
        except Exception as e:
            raise RuntimeError(f"LLM endpoint {self.url} failed: {e}") from None

    def translate(self, text):
        return self._call(text.replace("\n", " "))

    def close(self):
        pass


def default_model_path():
    """$DRONE_MODEL, else the merged Qwen in the repo's (git-ignored) models/runs/ folder."""
    return os.environ.get("DRONE_MODEL") or str(Path(__file__).resolve().parent.parent.parent / "models" / "runs" / "qwen05_v22" / "merged")


def make_model(spec, path):
    """The --llm option: 'none', 'local', an http(s) URL of drone_ai_server.py, or an ssh host."""
    if spec == "none":
        return None
    if spec == "local":
        python = os.environ.get("DUCALE_MODEL_PYTHON")
        return WorkerModel(python, path) if python else LocalModel(path)
    if spec.startswith("http"):
        return HttpModel(spec)            # e.g. http://127.0.0.1:8091 on the Jetson itself
    return SSHModel(spec, path)
