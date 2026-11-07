"""Where the command model runs: in this process, on a GPU box over SSH, or behind the Jetson's HTTP endpoint.

All three have translate(text) -> the model's compact answer, and close()."""
import json
import os
import subprocess
from pathlib import Path

SYSTEM = "Drone command parser."   # the system prompt the model was trained with (models/generate_dataset.py)
REMOTE = ("bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate drone_llm "
          "&& cd ~/drone_llm && python chat.py --raw --model {model} 2>/dev/null'")


class SSHModel:
    """Keeps chat.py --raw running on a remote GPU box; one prompt line in, one compact-output line out."""

    def __init__(self, host, model):
        self.p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", host, REMOTE.format(model=model)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        for line in self.p.stdout:
            if line.strip() == "READY":
                return
        raise RuntimeError(f"model on {host} did not start")

    def translate(self, text):
        self.p.stdin.write(text.replace("\n", " ") + "\n")
        self.p.stdin.flush()
        for line in self.p.stdout:
            if line.startswith("OUT:"):
                return line[4:].strip()
        raise RuntimeError("model connection closed")

    def close(self):
        self.p.terminate()


class HttpModel:
    """Qwen served by drone_ai_server.py on the Jetson (POST /llm); same interface as SSHModel / LocalModel."""

    def __init__(self, url):
        import urllib.request
        self._urlopen, self._Request = urllib.request.urlopen, urllib.request.Request
        self.url = url.rstrip("/") + "/llm"
        self._call("ping")  # fail early if the server is not reachable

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
    return os.environ.get("DRONE_MODEL") or str(Path(__file__).resolve().parent.parent / "models" / "runs" / "qwen05_v9" / "merged")


def model_label(spec, path):
    """What the header shows: the base model and the fine-tune, e.g. 'Qwen2.5-0.5B · qwen05_v9'."""
    if spec == "none":
        return "no model (JSON only)"
    run = Path(path).parent.name if Path(path).name == "merged" else Path(path).name
    if spec.startswith("http"):
        return f"Qwen2.5-0.5B · {spec}"
    return f"Qwen2.5-0.5B · {run}" + ("" if spec == "local" else f" on {spec}")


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

    def translate(self, text):
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": text.replace("\n", " ")}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.dev)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=80, do_sample=False, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def close(self):
        pass


def make_model(spec, path):
    """The --llm option: 'none', 'local', an http(s) URL of drone_ai_server.py, or an ssh host."""
    if spec == "none":
        return None
    if spec == "local":
        return LocalModel(path)
    if spec.startswith("http"):
        return HttpModel(spec)            # e.g. http://127.0.0.1:8091 on the Jetson itself
    return SSHModel(spec, path)
