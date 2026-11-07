"""ducale in the terminal: natural language -> command model -> safety check -> MAVLink / camera. Commands run immediately.

  python3 -m ducale --dry-run                      # no vehicle: prints the MAVLink it would send
  python3 -m ducale --connect udpin:0.0.0.0:14540  # PX4 SITL / real drone
  python3 -m ducale --no-drone                     # camera commands only, no PX4 needed
  python3 -m ducale --no-camera                    # flight and telemetry only (PX4 SITL on a laptop, no VLM)
  python3 -m ducale --camera http://192.168.55.1:8080 ...   # camera API on the Jetson, from a laptop
  python3 -m ducale --llm none ...                 # no model: type JSON like {"calls":[{"fn":"land","args":{}}]}
  python3 -m ducale --log session.jsonl            # also write every event as a JSON line
  python3 -m ducale --plain                        # the line-by-line prompt instead of the terminal UI

The model runs in-process by default (--llm local); --llm thor runs it on a remote GPU over SSH, an http URL uses the
Jetson's endpoint. Lines starting with '{' skip the model. In the REPL: /state shows telemetry, /hold holds position,
/quit exits. Ctrl-C during a flight command stops waiting and puts the drone in hold.

On a terminal ducale opens the terminal UI (ducale/tui.py, needs `textual`); piped input, --plain, or a missing textual
give the plain prompt below. This module wires things together and prints events (render); the logic is in ducale.agent.
"""
import argparse
import atexit
import os
import readline
import shutil
import sys

from .agent import Agent
from .backends import default_model_path, make_model
from .camera import Camera, DryRunCamera
from .events import (EventLog, Interrupted, Malformed, ModelOutput, NoCamera, NoVehicle, NotExecuted, Notice, Plan,
                     Problem, Prompt, StepFailed, StepFinished, StepStarted, Unsafe)
from .errors import LinkError
from .executor import Executor
from .link import DryRunLink, MavLink, NoLink
from .safety import Limits


def render(ev):
    """Print one event the way the plain CLI shows it."""
    if isinstance(ev, Prompt):
        return                                    # the terminal already shows what was typed
    if isinstance(ev, ModelOutput):
        print(f"  model: {ev.raw}")
    elif isinstance(ev, Malformed):
        print(f"  REJECTED: {ev.error}")
    elif isinstance(ev, NotExecuted):
        print("  not executed: " + ", ".join(f"{fn} ({reason})" for fn, reason in ev.items))
    elif isinstance(ev, NoVehicle):
        print(f"  REJECTED: no drone connected, only camera commands (zoom) can run; needs the drone: "
              f"{', '.join(ev.needs)}")
    elif isinstance(ev, NoCamera):
        print(f"  REJECTED: no camera configured (--no-camera), only flight and telemetry commands can run; "
              f"needs the camera: {', '.join(ev.needs)}")
    elif isinstance(ev, Unsafe):
        print("  REJECTED by safety check:\n    - " + "\n    - ".join(ev.problems))
    elif isinstance(ev, Plan):
        print("  plan: " + " -> ".join(ev.steps))
    elif isinstance(ev, StepStarted):
        print(f"  [{ev.index}/{ev.total}] {ev.text} ... ", end="", flush=True)
    elif isinstance(ev, StepFinished):
        print(ev.result)
    elif isinstance(ev, StepFailed):
        print(f"FAILED: {ev.error}\n  stopped; remaining steps skipped")
    elif isinstance(ev, Interrupted):
        print("interrupted, holding position")
    elif isinstance(ev, Problem):
        print(f"  ERROR: {ev.message}")
    elif isinstance(ev, Notice):
        print(f"  {ev.text}")


def tui_wanted(plain):
    """The terminal UI needs a terminal and the textual package; otherwise (or with --plain) the plain prompt is used."""
    if plain or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        import textual  # noqa: F401
    except ImportError:
        print("  (the textual package is not installed: using the plain prompt; `pip install textual` for the terminal UI)")
        return False
    return True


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
    ap.add_argument("--model", default=default_model_path(),
                    help="merged Qwen folder for --llm local (default $DRONE_MODEL, else models/runs/qwen05_v9/merged in the repo); "
                         "on the ssh host for an ssh --llm")
    ap.add_argument("--camera", default=os.environ.get("DRONE_CAMERA_URL"),
                    help="camera API URL (default $DRONE_CAMERA_URL, else http://127.0.0.1:8080 = the Jetson itself; with --dry-run "
                         "only the curl commands are printed unless you pass a URL, e.g. http://192.168.55.1:8080)")
    ap.add_argument("--no-camera", action="store_true",
                    help="flight and telemetry only (e.g. PX4 SITL on a laptop, no VLM): a plan with a camera call is refused")
    ap.add_argument("--plain", action="store_true", help="the line-by-line prompt instead of the terminal UI "
                                                         "(also used automatically when input is not a terminal)")
    ap.add_argument("--log", default=None, help="append every event of the session to this file, one JSON object per line")
    ap.add_argument("--max-move", type=float, default=Limits.max_move_m)
    ap.add_argument("--geofence", type=float, default=Limits.geofence_m)
    ap.add_argument("--max-alt", type=float, default=Limits.max_alt_m)
    a = ap.parse_args()
    if a.no_camera and a.camera:
        ap.error("--no-camera and --camera cannot be used together")
    if a.no_camera and a.no_drone:
        ap.error("--no-camera and --no-drone together leave nothing to control")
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
    camera = None if a.no_camera else Camera(a.camera) if a.camera else DryRunCamera() if a.dry_run else Camera()
    if a.llm == "local":
        print(f"  loading the model from {a.model} ...", flush=True)
    try:
        model = make_model(a.llm, a.model)
    except (RuntimeError, OSError) as e:
        sys.exit(f"  {e}")
    if model:
        atexit.register(model.close)
    agent = Agent(model, link, Executor(link, camera), lim)
    log = EventLog(a.log) if a.log else None
    mode = "dry-run" if a.dry_run else a.connect if getattr(link, "connected", True) else "no drone, camera only"
    mode += ", no camera" if a.no_camera else ""
    hist = os.path.expanduser("~/.ducale_history")
    old = os.path.expanduser("~/.drone_exec_history")           # the name before ducale: keep the user's history
    if not os.path.exists(hist) and os.path.exists(old):
        shutil.copyfile(old, hist)
    if tui_wanted(a.plain):
        from .tui import run_tui
        run_tui(agent, link, camera, agent.ex, mode, f"move {lim.max_move_m:g} m · geofence {lim.geofence_m:g} m · "
                f"alt {lim.min_alt_m:g}-{lim.max_alt_m:g} m", log, hist)
        return
    print(f"ready ({mode}); limits: move {lim.max_move_m:g} m, "
          f"geofence {lim.geofence_m:g} m, alt {lim.min_alt_m:g}-{lim.max_alt_m:g} m")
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
        if line:
            for event in agent.handle(line):
                render(event)
                if log:
                    log.write(event)
