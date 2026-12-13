"""Where the command model runs: in this process, in a helper process (the Jetson), on a GPU box over SSH, or behind an HTTP endpoint.

All have translate(text) -> the model's compact answer, and close(). The model is only loaded when ducale starts, and gone when it exits."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SYSTEM = "Drone command parser."   # the system prompt the model was trained with (models/generate_dataset.py)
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
        super().__init__([python, "-u", "-m", "ducale.qwen_worker", path], cwd=str(Path(__file__).resolve().parent.parent))


class HttpModel:
    """Qwen served over HTTP: ducale.qwen_server (ducale.service on the Jetson) or drone_ai_server.py; POST /llm. Same interface as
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
        self.run = None     # the fine-tune the server runs (qwen05_v21), for the header; an older server may not say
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
    return os.environ.get("DRONE_MODEL") or str(Path(__file__).resolve().parent.parent / "models" / "runs" / "qwen05_v21" / "merged")


def model_label(spec, path, model=None):
    """What the header shows: the base model, that it is a LoRA fine-tune, and its version: 'Qwen2.5-0.5B LoRA v9'."""
    import re
    if spec == "none":
        return "no model (JSON only)"
    if spec.startswith("http"):
        run = getattr(model, "run", None) or ""
    else:
        run = Path(path).parent.name if Path(path).name == "merged" else Path(path).name
    m = re.search(r"(?:^|[_-])(v\d+\w*)$", run)         # only a version is shown, never a stray folder name
    label = "Qwen2.5-0.5B LoRA" + (f" {m.group(1)}" if m else "")
    return label + (f" on {spec}" if spec not in ("local",) and not spec.startswith("http") else "")


def whoami():
    """The user's name for the header: git's user.name, else the login."""
    import getpass
    import subprocess
    try:
        name = subprocess.run(["git", "config", "user.name"], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        name = ""
    return name or getpass.getuser()


class LocalModel:
    """Runs the model in this process (GPU if available); same interface as SSHModel."""

    def __init__(self, path):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise RuntimeError(f"--llm local needs torch and transformers ({e}); use --llm http://HOST:8091 (the Jetson's "
                               f"endpoint), --llm thor, or --llm none to type JSON") from None
        if not os.path.isdir(path):
            raise RuntimeError(f"model folder not found: {path} (pass --model, or set DRONE_MODEL)")
        self.torch, self.system = torch, SYSTEM
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(self.dev).eval()
        self.graph = None
        if self.dev == "cuda" and os.environ.get("DUCALE_QWEN_GRAPH", "1") != "0":     # 3x faster a token on the Jetson (ducale/qwen_graph.py)
            from ducale.qwen_graph import GraphDecoder
            eos = self.model.generation_config.eos_token_id
            eos = eos if isinstance(eos, (list, tuple)) else [eos if eos is not None else self.tok.eos_token_id]
            self.graph = GraphDecoder(self.model, eos, log=lambda m: print(m, file=sys.stderr, flush=True))

    def translate(self, text):
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": text.replace("\n", " ")}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.dev)
        if self.graph is not None:
            new = self.graph.generate(ids["input_ids"])
            if new is not None:                                  # None: a prompt too long for the graph, or the graph is broken: generate() below
                return self.tok.decode(new, skip_special_tokens=True).strip()
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=192, do_sample=False, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def close(self):
        pass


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
