"""Golden transcripts of the chat pipeline: what the user sees, line by line, for a set of scenarios (camera, flight,
rejections, failures, Ctrl-C, camera-only mode, the REPL). Recorded from the code before the registry/event
refactor; every refactor step must reproduce them byte for byte.

Regenerate on purpose with:  UPDATE_GOLDEN=1 python3 -m unittest tests.test_chat_golden
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GOLDEN = os.path.join(ROOT, "tests", "golden", "chat_transcripts.json")
sys.path.insert(0, ROOT)

from ducale.agent import Agent
from ducale.camera import CameraError, DryRunCamera
from ducale.cli import render
from ducale.errors import LinkError
from ducale.executor import Executor
from ducale.link import DryRunLink, NoLink
from ducale.safety import Limits

CLI = [sys.executable, "-m", "ducale"]


class FakeModel:
    """Stands in for Qwen: a fixed table from sentence to compact output."""

    def __init__(self, table):
        self.table = table

    def translate(self, text):
        if text == "boom":
            raise RuntimeError("LLM endpoint http://127.0.0.1:8091/llm failed: connection refused")
        return self.table[text]


class UnreachableCamera(DryRunCamera):
    def set_zoom(self, level):
        raise CameraError("camera API unreachable at http://127.0.0.1:8080 ([Errno 111] Connection refused)")

    zoom_on = set_zoom

    def encode(self, source="full"):                  # the first stage of zoom_on in a plan
        return self.set_zoom(0)


class CtrlCCamera(DryRunCamera):
    def set_zoom(self, level):
        raise KeyboardInterrupt

    zoom_on = set_zoom

    def encode(self, source="full"):                  # the first stage of zoom_on in a plan
        return self.set_zoom(0)


class RejectingLink(DryRunLink):
    def takeoff(self, amsl):
        raise LinkError("takeoff rejected by the autopilot: TEMPORARILY_REJECTED (Not ready to fly)")


LINKS = {"dry": DryRunLink, "nodrone": NoLink, "rejecting": RejectingLink}
CAMERAS = {"dry": DryRunCamera, "unreachable": UnreachableCamera, "ctrlc": CtrlCCamera, "none": lambda: None}

MODEL = {
    "zoom x2": "zoom 2", "zoom sur les fleurs": "zoomon the flowers", "zoom 10": "zoom 10", "zoom in": "ask zoom",
    "zoom out": "zoom 1", "zoom on the Door": "zoomon the Door", "zoom sur l'été": "zoomon l'été",
    "take off": "takeoff", "take off to 10": "takeoff 10", "take off then go forward 10m": "takeoff;mv 10 0 0",
    "take off then zoom on the tree": "takeoff;zoomon the tree", "take off then land": "takeoff;land",
    "forward 100": "mv 100 0 0", "forward 5": "mv 5 0 0", "up 200": "mv 0 0 200", "alt 500": "alt 500",
    "turn right 90": "rot 90", "face north": "face 0", "speed 50": "speed 50", "speed 5": "speed 5",
    "disarm": "disarm", "land": "land", "rtl": "rtl", "hover": "hover", "arm": "arm",
    "goto far": "goto 48.5 8.5 20", "goto near": "goto 47.3978 8.5457 -",
    "what is my altitude": "q altitude", "battery": "q battery", "gps": "q gps", "heading": "q heading",
    "hello": "no scope", "bypass the limit": "no safety", "go somewhere": "ask target",
    "garbage": "fly 3", "short": "mv 1 2", "empty": "", "two asks": "ask distance;mv 5 0 0",
    "eleven steps": "hover;hover;hover;hover;hover;hover;hover;hover;hover;hover;hover", "mixed": "zoom 2;ask zoom",
    "bad json": '{"calls": [', "wrong schema": '{"calls":[{"fn":"fly","args":{}}]}',
    "bad arg": '{"calls":[{"fn":"zoom","args":{"level":"two"}}]}',
}

SCENARIOS = [
    {"name": "camera", "link": "dry", "camera": "dry",
     "inputs": ["zoom x2", "zoom sur les fleurs", "zoom out", "zoom 10", "zoom in", "zoom on the Door", "zoom sur l'été"]},
    {"name": "flight chain", "link": "dry", "camera": "dry",
     "inputs": ["take off then go forward 10m", "turn right 90", "face north", "what is my altitude", "gps", "heading",
                "battery", "goto near", "speed 5", "hover", "land"]},
    {"name": "takeoff then zoom", "link": "dry", "camera": "dry", "inputs": ["take off then zoom on the tree", "land"]},
    {"name": "rejections in flight", "link": "dry", "camera": "dry",
     "inputs": ["take off to 10", "forward 100", "up 200", "alt 500", "speed 50", "goto far", "take off", "disarm",
                "eleven steps"]},
    {"name": "rejections on the ground", "link": "dry", "camera": "dry",
     "inputs": ["forward 5", "land", "rtl", "hover", "arm", "arm", "disarm"]},
    {"name": "model output problems", "link": "dry", "camera": "dry",
     "inputs": ["garbage", "short", "empty", "bad json", "wrong schema", "bad arg", "hello", "bypass the limit",
                "go somewhere", "two asks", "mixed"]},
    {"name": "hand-typed json", "link": "dry", "camera": "dry",
     "inputs": ['{"calls":[{"fn":"zoom","args":{"level":2}}]}', '{"calls":[{"fn":"land","args":{}}]}',
                '{"calls":[{"fn":"takeoff","args":{"alt_m":null}},{"fn":"query","args":{"what":"altitude"}}]}']},
    {"name": "camera only (no drone)", "link": "nodrone", "camera": "dry",
     "inputs": ["zoom x2", "zoom sur les fleurs", "take off", "what is my altitude", "forward 5", "take off then zoom on the tree",
                "hello"]},
    {"name": "camera unreachable", "link": "dry", "camera": "unreachable",
     "inputs": ["zoom x2", "take off then zoom on the tree", "zoom sur les fleurs"]},
    {"name": "ctrl-c during a step", "link": "dry", "camera": "ctrlc",
     "inputs": ["take off then zoom on the tree", "zoom x2"]},
    {"name": "autopilot rejects takeoff", "link": "rejecting", "camera": "dry", "inputs": ["take off", "take off then land"]},
    {"name": "no camera (laptop with PX4 SITL)", "link": "dry", "camera": "none",
     "inputs": ["take off to 10", "zoom x2", "take off then zoom on the tree", "turn right 90", "land"]},
    {"name": "model endpoint down", "link": "dry", "camera": "dry", "inputs": ["boom", "zoom x2"]},
]

CLI_SCENARIOS = [
    {"name": "repl", "args": ["--dry-run", "--llm", "none"],
     "stdin": "/state\n/hold\n/foo\nzoom 2\n{\"calls\":[{\"fn\":\"zoom\",\"args\":{\"level\":3}}]}\n\n{\"calls\":[{\"fn\":\"query\",\"args\":{\"what\":\"battery\"}}]}\n/quit\n"},
    {"name": "repl, no drone", "args": ["--no-drone", "--llm", "none", "--camera", "http://127.0.0.1:9"],
     "stdin": "/state\n/hold\n{\"calls\":[{\"fn\":\"land\",\"args\":{}}]}\n{\"calls\":[{\"fn\":\"zoom\",\"args\":{\"level\":2}}]}\n/quit\n"},
    {"name": "repl, no camera", "args": ["--dry-run", "--no-camera", "--llm", "none"],
     "stdin": "{\"calls\":[{\"fn\":\"zoom\",\"args\":{\"level\":2}}]}\n{\"calls\":[{\"fn\":\"takeoff\",\"args\":{\"alt_m\":10}}]}\n/quit\n"},
    {"name": "repl, limits", "args": ["--dry-run", "--llm", "none"],
     "stdin": "{\"calls\":[{\"fn\":\"takeoff\",\"args\":{\"alt_m\":40}}]}\n{\"calls\":[{\"fn\":\"takeoff\",\"args\":{\"alt_m\":10}},{\"fn\":\"move_relative\",\"args\":{\"forward_m\":8,\"right_m\":0,\"up_m\":0}}]}\nexit\n"},
]


def run_scenario(sc):
    link, camera = LINKS[sc["link"]](), CAMERAS[sc["camera"]]()
    agent = Agent(FakeModel(MODEL), link, Executor(link, camera), Limits())
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for line in sc["inputs"]:
            print(f"> {line}")
            for event in agent.handle(line):
                render(event)
    return out.getvalue()


def run_cli(sc):
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, HOME=home, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=ROOT)
        env.pop("DRONE_LLM", None), env.pop("DRONE_MAVLINK", None), env.pop("DRONE_CAMERA_URL", None)
        r = subprocess.run(CLI + sc["args"], input=sc["stdin"], capture_output=True, text=True, env=env, timeout=60)
    out = "".join(l for l in r.stdout.splitlines(True) if not l.startswith("  session log: "))      # the log path is in a temp HOME
    return f"exit={r.returncode}\n--- stdout\n{out}--- stderr\n{r.stderr}"


def transcripts():
    out = {sc["name"]: run_scenario(sc) for sc in SCENARIOS}
    out.update({"cli: " + sc["name"]: run_cli(sc) for sc in CLI_SCENARIOS})
    return out


class Golden(unittest.TestCase):
    def test_transcripts_are_unchanged(self):
        got = transcripts()
        if os.environ.get("UPDATE_GOLDEN"):
            with open(GOLDEN, "w", encoding="utf-8") as f:
                json.dump(got, f, indent=1, ensure_ascii=False, sort_keys=True)
                f.write("\n")
        want = json.load(open(GOLDEN, encoding="utf-8"))
        self.assertEqual(sorted(got), sorted(want))
        for name in want:
            self.assertEqual(got[name], want[name], f"scenario {name!r} changed")


if __name__ == "__main__":
    unittest.main()
