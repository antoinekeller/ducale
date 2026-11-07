"""Natural language -> LLM JSON -> safety check -> MAVLink -> PX4. Commands run immediately.

  python drone_chat.py --dry-run                      # no vehicle: prints the MAVLink it would send
  python drone_chat.py --connect udpin:0.0.0.0:14540  # PX4 SITL / real drone
  python drone_chat.py --no-drone                     # camera commands only, no PX4 needed
  python drone_chat.py --camera http://192.168.55.1:8080 ...   # camera API on the Jetson, from a laptop
  python drone_chat.py --llm none ...                 # no model: type JSON like {"calls":[{"fn":"land","args":{}}]}

The LLM runs in-process by default (--llm local); --llm thor runs it on a remote GPU over SSH
(chat.py --raw). Lines starting with '{' skip the LLM.
In the REPL: /state shows telemetry, /hold holds position, /quit exits. Ctrl-C during a
flight command stops waiting and puts the drone in hold.
"""
import argparse
import atexit
import json
import os
import readline
import subprocess
import sys

from drone_camera import Camera, CameraError, DryRunCamera
from drone_exec import ExecError, Executor
from drone_link import DryRunLink, LinkError, MavLink, NoLink
from drone_safety import CAMERA_FNS, Limits, check_plan, describe
from schema import decode, validate_calls

SYSTEM = "Drone command parser."   # the system prompt the model was trained with (llm/generate_dataset.py)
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


class LocalModel:
    """Runs the model in this process (GPU if available); same interface as SSHModel."""

    def __init__(self, path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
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


def parse(raw):
    """Return (calls, error). Accepts the model's compact format, or raw JSON typed by hand."""
    try:
        obj = json.loads(raw) if raw.startswith("{") else decode(raw)
    except ValueError as e:  # JSONDecodeError is a ValueError
        return None, f"model output is malformed ({e})"
    errs = validate_calls(obj)
    return (None, "model output fails the schema: " + "; ".join(errs)) if errs else (obj["calls"], None)


def handle(line, model, link, ex, lim):
    raw = line if line.startswith("{") else model.translate(line)
    print(f"  model: {raw}")
    calls, err = parse(raw)
    if err:
        return print(f"  REJECTED: {err}")
    msgs = [c for c in calls if c["fn"] in ("clarify", "refuse")]
    if msgs:  # never mix a refusal/clarification with actions: do nothing
        return print("  not executed: " + ", ".join(f"{c['fn']} ({c['args']['reason']})" for c in msgs))
    if not getattr(link, "connected", True):  # camera-only mode
        needs_drone = [c["fn"] for c in calls if c["fn"] not in CAMERA_FNS]
        if needs_drone:
            return print(f"  REJECTED: no drone connected, only camera commands (zoom) can run; needs the drone: "
                         f"{', '.join(needs_drone)}")
    problems = check_plan(calls, link.state(), lim)
    if problems:
        return print("  REJECTED by safety check:\n    - " + "\n    - ".join(problems))
    print("  plan: " + " -> ".join(describe(c) for c in calls))
    for i, c in enumerate(calls, 1):
        try:
            print(f"  [{i}/{len(calls)}] {describe(c)} ... ", end="", flush=True)
            print(ex.run(c))
        except (ExecError, LinkError, CameraError) as e:
            return print(f"FAILED: {e}\n  stopped; remaining steps skipped")
        except KeyboardInterrupt:
            link.hold()
            return print("interrupted, holding position")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--connect", default=os.environ.get("DRONE_MAVLINK", "udpin:0.0.0.0:14540"),
                   help="pymavlink connection string (default $DRONE_MAVLINK, else PX4 SITL udpin:0.0.0.0:14540; "
                        "on the Jetson the launcher sets tcp:127.0.0.1:5760 = mavlink-router -> the real Pixhawk)")
    g.add_argument("--dry-run", action="store_true", help="simulate; print MAVLink instead of sending")
    g.add_argument("--no-drone", action="store_true", help="camera commands only; do not wait for a PX4 heartbeat")
    ap.add_argument("--llm", default=os.environ.get("DRONE_LLM", "local"), help="'local' (this machine), an ssh host such as thor, an http URL of drone_ai_server.py on the Jetson "
                                                       "(http://127.0.0.1:8091), or 'none'")
    ap.add_argument("--model", default="runs/qwen05_v9/merged", help="model path (on the ssh host if remote)")
    ap.add_argument("--camera", default=os.environ.get("DRONE_CAMERA_URL"),
                    help="camera API URL (default $DRONE_CAMERA_URL, else http://127.0.0.1:8080 = the Jetson itself; with --dry-run "
                         "only the curl commands are printed unless you pass a URL, e.g. http://192.168.55.1:8080)")
    ap.add_argument("--max-move", type=float, default=Limits.max_move_m)
    ap.add_argument("--geofence", type=float, default=Limits.geofence_m)
    ap.add_argument("--max-alt", type=float, default=Limits.max_alt_m)
    a = ap.parse_args()
    lim = Limits(max_move_m=a.max_move, geofence_m=a.geofence, max_alt_m=a.max_alt)

    if a.dry_run:
        link = DryRunLink()
    elif a.no_drone:
        link = NoLink()
    else:
        try:
            link = MavLink(a.connect)
        except LinkError as e:
            print(f"  {e}\n  continuing without a drone: camera commands only (--no-drone skips this wait)")
            link = NoLink()
    camera = Camera(a.camera) if a.camera else DryRunCamera() if a.dry_run else Camera()
    ex = Executor(link, camera)
    if a.llm == "none":
        model = None
    elif a.llm == "local":
        model = LocalModel(a.model)
    elif a.llm.startswith("http"):
        model = HttpModel(a.llm)                      # e.g. http://127.0.0.1:8091 on the Jetson itself
    else:
        model = SSHModel(a.llm, a.model)
    if model:
        atexit.register(model.close)
    mode = "dry-run" if a.dry_run else a.connect if getattr(link, "connected", True) else "no drone, camera only"
    print(f"ready ({mode}); limits: move {lim.max_move_m:g} m, "
          f"geofence {lim.geofence_m:g} m, alt {lim.min_alt_m:g}-{lim.max_alt_m:g} m")

    hist = os.path.expanduser("~/.drone_exec_history")
    try:
        readline.read_history_file(hist)
    except OSError:
        pass
    atexit.register(readline.write_history_file, hist)
    tty = sys.stdin.isatty()
    while True:
        try:
            line = input("> " if tty else "").strip()
        except EOFError:
            break
        if line in ("/quit", "quit", "exit"):
            break
        if line == "/state":
            print(f"  {link.state()}" if getattr(link, "connected", True) else "  no drone connected")
        elif line == "/hold":
            link.hold()
            print("  holding position")
        elif line.startswith("/"):
            print("  commands: /state /hold /quit")
        elif line:
            if model is None and not line.startswith("{"):
                print("  --llm none: enter JSON")
                continue
            try:
                handle(line, model, link, ex, lim)
            except (LinkError, RuntimeError) as e:
                print(f"  ERROR: {e}")


if __name__ == "__main__":
    main()
