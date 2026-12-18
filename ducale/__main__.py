"""ducale in the terminal: natural language -> command model -> safety check -> MAVLink / camera. Commands run immediately.

  python3 -m ducale --dry-run                      # no vehicle: prints the MAVLink it would send
  python3 -m ducale --connect udpin:0.0.0.0:14540  # PX4 SITL / real drone
  python3 -m ducale --no-drone                     # camera commands only, no PX4 needed
  python3 -m ducale --no-camera                    # flight and telemetry only (PX4 SITL on a laptop, no VLM)
  python3 -m ducale --camera http://192.168.55.1:8080 ...   # camera API on the Jetson, from a laptop
  python3 -m ducale --llm none ...                 # no model: type JSON like {"calls":[{"fn":"land","args":{}}]}
  python3 -m ducale --log session.jsonl            # write the session log here (default ~/logs/ducale/DATE.jsonl; --no-log: none)
  python3 -m ducale --plain                        # the line-by-line prompt instead of the terminal UI

The model runs in-process by default (--llm local); --llm thor runs it on a remote GPU over SSH, an http URL uses the
Jetson's endpoint. Lines starting with '{' skip the model. In the REPL: /quit exits. Ctrl-C during a flight command stops waiting and puts the drone in hold.

On a terminal ducale opens the terminal UI (ducale/tui/app.py, needs `textual`); piped input, --plain, or a missing textual
give the plain prompt below. This module wires things together and prints events (render); the logic is in ducale.agent.
"""
import argparse
import atexit
import os
import readline
import shutil
import sys
import threading
from pathlib import Path

from .agent import Agent
from .devices.camera import Camera, DryRunCamera
from .devices.connect import DEFAULT_CAMERAS, DEFAULT_MAVLINK, describe_connections, find_camera, find_drone
from .events import (Declined, EventLog, Interrupted, ManualTakeover, Malformed, ModelOutput, NoCamera, NoVehicle, NotExecuted, Notice, Plan, PlanChanged,
                     Problem, Prompt, StepFailed, StepFinished, StepStarted, Unsafe, default_log_path, prune_logs)
from .executor import Executor
from .devices.link import DryRunLink, NoLink
from .qwen.backends import default_model_path, make_model
from .safety import Limits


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
    elif isinstance(ev, PlanChanged):
        print("  plan, added: " + " -> ".join(ev.steps))
    elif isinstance(ev, StepStarted):
        print(f"  [{ev.index}/{ev.total}] {ev.text} ... ", end="", flush=True)
    elif isinstance(ev, StepFinished):
        print(ev.result)
    elif isinstance(ev, StepFailed):
        print(f"FAILED: {ev.error}\n  stopped; remaining steps skipped")
    elif isinstance(ev, Declined):
        print("  cancelled: nothing was run")
    elif isinstance(ev, Interrupted):
        print("interrupted, holding position")
    elif isinstance(ev, ManualTakeover):
        print(f"Manual RC took over ({ev.mode}); remaining steps skipped, nothing more is sent")
    elif isinstance(ev, Problem):
        print(f"  ERROR: {ev.message}")
    elif isinstance(ev, Notice):
        print(f"  {ev.text}")


def set_terminal_title(title="ducale", out=None):
    """Name the terminal tab (the escape sequence xterm, GNOME Terminal and others understand), like `claude` does; the shell's own
    prompt sets it back to user@host when ducale ends."""
    out = out or sys.stdout
    if out.isatty():
        out.write(f"\x1b]0;{title}\x07")
        out.flush()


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
    ap = argparse.ArgumentParser(prog="ducale", description="Type ducale: it finds the drone and the camera by itself (the options below only "
                                             "override that).")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--connect", default=None,
                   help="pymavlink address of the PX4 (default: look for one on $DRONE_MAVLINK, else on UDP 14540 = PX4 SITL; "
                        "the Jetson's launcher sets tcp:127.0.0.1:5760 = mavlink-router -> the real Pixhawk)")
    g.add_argument("--dry-run", action="store_true", help="simulate the drone and the camera; print MAVLink instead of sending")
    g.add_argument("--no-drone", action="store_true", help="do not look for a drone (camera commands only)")
    ap.add_argument("--llm", default=os.environ.get("DRONE_LLM", "local"), help="'local' (this machine), an ssh host such as thor, an http URL of drone_ai_server.py on the Jetson "
                                                       "(http://127.0.0.1:8091), or 'none'")
    ap.add_argument("--model", default=default_model_path(),
                    help="merged Qwen folder for --llm local (default $DRONE_MODEL, else models/runs/qwen05_v22/merged in the repo); "
                         "on the ssh host for an ssh --llm")
    ap.add_argument("--camera", default=os.environ.get("DRONE_CAMERA_URL"),
                    help="camera API URL, used as given (default $DRONE_CAMERA_URL, else look for it on this machine, over USB "
                         "(192.168.55.1) and over the Jetson's hotspot)")
    ap.add_argument("--connect-timeout", type=float, default=2.0, metavar="SEC",
                    help="how long to listen for a PX4 heartbeat (default 2; a running PX4 sends one a second)")
    ap.add_argument("--no-camera", action="store_true", help="do not look for a camera: a plan with a camera call is refused")
    ap.add_argument("--manual", action="store_true", help="manual mode: ask before takeoff, land, move, turn and the other flight "
                                                          "actions (in the terminal UI Shift+Tab switches modes)")
    ap.add_argument("--plain", action="store_true", help="the line-by-line prompt instead of the terminal UI "
                                                         "(also used automatically when input is not a terminal)")
    ap.add_argument("--log", default=None, help="write every event of the session (what was typed, what the model answered, the plan, "
                                                "the steps) to this file, one JSON object per line; default: a new file "
                                                "~/logs/ducale/YYYY-MM-DD_HH-MM-SS.jsonl ($DUCALE_LOG_DIR), logs older than 30 days are deleted")
    ap.add_argument("--no-log", action="store_true", help="do not write a session log")
    a = ap.parse_args()
    if a.no_camera and a.camera:
        ap.error("--no-camera and --camera cannot be used together")
    if a.no_camera and a.no_drone:
        ap.error("--no-camera and --no-drone together leave nothing to control")
    lim = Limits()

    # What to look for. Explicit flags are used as given; otherwise ducale looks, quickly and in parallel, and the UI keeps
    # looking for whatever is still missing (so the simulator or the Jetson can be started after ducale).
    drone_candidates = [a.connect] if a.connect else [os.environ["DRONE_MAVLINK"]] if os.environ.get("DRONE_MAVLINK") else DEFAULT_MAVLINK
    look_for_drone = not (a.dry_run or a.no_drone)
    look_for_camera = not (a.dry_run or a.no_camera or a.camera)
    link = DryRunLink() if a.dry_run else NoLink()
    camera = None if a.no_camera else Camera(a.camera) if a.camera else DryRunCamera() if a.dry_run else None

    found, failed = {}, {}

    def look_for(name, fn):
        try:
            found[name] = fn()
        except Exception as e:
            failed[name] = e

    use_tui = tui_wanted(a.plain)
    set_terminal_title()
    jobs = []
    # With the terminal UI nothing is waited for here: the window opens at once, and the model is loaded and the drone and
    # camera are looked for inside it (the plain prompt has no window to show that in, so it waits).
    if not use_tui and look_for_drone:
        jobs.append(("drone", lambda: find_drone(drone_candidates, a.connect_timeout)))
    if not use_tui and look_for_camera:
        jobs.append(("camera", lambda: find_camera(DEFAULT_CAMERAS, min(a.connect_timeout, 1.5))))
    if not use_tui and a.llm != "none":
        if a.llm == "local":
            print(f"  loading the model from {a.model} ...", flush=True)
        jobs.append(("model", lambda: make_model(a.llm, a.model)))
    threads = [threading.Thread(target=look_for, args=job, daemon=True) for job in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if "model" in failed:
        sys.exit(f"  {failed['model']}")
    model = found.get("model")
    if "drone" in found and found["drone"][0] is not None:
        link = found["drone"][0]
    elif "drone" in found:
        for conn, why in found["drone"][1].items():
            if "no PX4 heartbeat" not in why:       # the usual "nothing there" is just the banner; the rest is worth saying
                print(f"  {conn}: {why}")
    camera = found.get("camera") or camera
    if model:
        atexit.register(model.close)
    agent = Agent(model, link, Executor(link, camera), lim)
    agent.ex.on_track = lambda info: print(f"  [tracking] {info['text']}")          # the tracker speaks from its own thread
    atexit.register(agent.ex.stop_tracking, "ducale closed")
    agent.manual = a.manual
    log = None
    if not a.no_log:
        try:
            path = a.log or default_log_path()
            if not a.log:
                prune_logs(os.path.dirname(path))
            log = EventLog(path)
        except OSError as e:
            print(f"  (no session log: {e})")
    hist = os.path.expanduser("~/.ducale_history")
    old = os.path.expanduser("~/.drone_exec_history")           # the name before ducale: keep the user's history
    if not os.path.exists(hist) and os.path.exists(old):
        shutil.copyfile(old, hist)
    if use_tui:
        from .tui.app import run_tui
        retry = {"drone": drone_candidates if look_for_drone else None, "camera": DEFAULT_CAMERAS if look_for_camera else None,
                 "seconds": a.connect_timeout, "every": 3.0, "first": 0.05}
        load = None if a.llm == "none" else (lambda: make_model(a.llm, a.model))
        run_tui(agent, log, hist, a.dry_run, retry, (lambda m: model_label(a.llm, a.model, m), whoami()), load)
        return
    print(f"ready ({describe_connections(agent.link, agent.ex.camera, a.dry_run)})")
    try:
        readline.read_history_file(hist)
    except OSError:
        pass
    atexit.register(readline.write_history_file, hist)
    tty = sys.stdin.isatty()
    agent.confirm = lambda: input("  run it? [y/N] ").strip().lower() in ("y", "yes")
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


if __name__ == "__main__":
    main()
