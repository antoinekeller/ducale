"""Everything that happens while ducale handles a prompt is an event.

The agent yields them in order; a front end only renders them (the plain CLI prints them, the terminal UI will draw
panels), and the session log is the same stream written as JSON lines, so a session can be replayed in a test. Events
are plain data: nothing here knows how they are shown.
"""
import json
import time
from dataclasses import asdict, dataclass, field
from typing import ClassVar


@dataclass
class Event:
    kind: ClassVar[str] = "event"

    def to_dict(self):
        return {"kind": self.kind, **asdict(self)}


@dataclass
class Prompt(Event):
    """The user's line, as typed."""
    kind: ClassVar[str] = "prompt"
    text: str
    t: float = field(default_factory=time.time)


@dataclass
class ModelOutput(Event):
    """What the model answered: the compact text, or the JSON the user typed by hand."""
    kind: ClassVar[str] = "model_output"
    raw: str
    t: float = field(default_factory=time.time)


@dataclass
class Malformed(Event):
    """The model's answer does not parse or fails the schema; nothing runs."""
    kind: ClassVar[str] = "malformed"
    error: str
    t: float = field(default_factory=time.time)


@dataclass
class NotExecuted(Event):
    """The model asked a question or refused (fn, reason); nothing runs."""
    kind: ClassVar[str] = "not_executed"
    items: list
    t: float = field(default_factory=time.time)


@dataclass
class NoVehicle(Event):
    """Camera-only mode and the plan needs the drone (the functions that need it); nothing runs."""
    kind: ClassVar[str] = "no_vehicle"
    needs: list
    t: float = field(default_factory=time.time)


@dataclass
class NoCamera(Event):
    """No camera is configured (--no-camera) and the plan needs it (the functions that do); nothing runs."""
    kind: ClassVar[str] = "no_camera"
    needs: list
    t: float = field(default_factory=time.time)


@dataclass
class Unsafe(Event):
    """The safety gate rejected the plan, with the reasons; nothing runs."""
    kind: ClassVar[str] = "unsafe"
    problems: list
    t: float = field(default_factory=time.time)


@dataclass
class Plan(Event):
    """The plan passed the gate: one line per step."""
    kind: ClassVar[str] = "plan"
    steps: list
    t: float = field(default_factory=time.time)


@dataclass
class PlanChanged(Event):
    """A step found it needs more steps (the target is not in the current view: look in the whole one): `steps` are inserted into the plan
    at `index` (0-based, after the step that just finished); the numbers of the steps after them go up."""
    kind: ClassVar[str] = "plan_changed"
    index: int
    steps: list
    t: float = field(default_factory=time.time)


@dataclass
class Confirm(Event):
    """Manual mode: the plan has flight actions and waits for the user's OK before anything runs."""
    kind: ClassVar[str] = "confirm"
    steps: list
    t: float = field(default_factory=time.time)


@dataclass
class Declined(Event):
    """The user did not confirm the plan; nothing ran."""
    kind: ClassVar[str] = "declined"
    t: float = field(default_factory=time.time)


@dataclass
class StepStarted(Event):
    kind: ClassVar[str] = "step_started"
    index: int
    total: int
    text: str
    t: float = field(default_factory=time.time)
    fn: str = ""                  # the tool this step belongs to (the TUI names what is going on from it: "Taking off", "Asking the VLM")


@dataclass
class StepFinished(Event):
    kind: ClassVar[str] = "step_finished"
    index: int
    total: int
    result: str
    t: float = field(default_factory=time.time)
    answer: bool = False          # the result is the answer to a question (the VLM, a telemetry query), not the report of an action


@dataclass
class StepFailed(Event):
    """A step failed; the rest of the plan is skipped."""
    kind: ClassVar[str] = "step_failed"
    index: int
    total: int
    error: str
    t: float = field(default_factory=time.time)


@dataclass
class Interrupted(Event):
    """Ctrl-C during a step: the vehicle was put in hold."""
    kind: ClassVar[str] = "interrupted"
    t: float = field(default_factory=time.time)


@dataclass
class ManualTakeover(Event):
    """The pilot took control with the RC while a step was running: nothing more is sent, the rest of the plan is dropped."""
    kind: ClassVar[str] = "manual_takeover"
    mode: str
    t: float = field(default_factory=time.time)


@dataclass
class Problem(Event):
    """The model endpoint or the link failed outside a step."""
    kind: ClassVar[str] = "problem"
    message: str
    t: float = field(default_factory=time.time)


@dataclass
class Notice(Event):
    """A plain line for the user (answers to the slash commands)."""
    kind: ClassVar[str] = "notice"
    text: str
    t: float = field(default_factory=time.time)


class EventLog:
    """Appends every event to a file as one JSON object per line."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def write(self, event):
        d = event.to_dict()
        d.setdefault("t", time.time())                 # wall clock of every line, to line it up with the tlog
        self.f.write(json.dumps(d, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


LOG_KEEP_DAYS = 30


def default_log_path(now=None, directory=None):
    """~/logs/ducale/YYYY-MM-DD_HH-MM-SS.jsonl ($DUCALE_LOG_DIR overrides the folder); the folder is created."""
    import os
    directory = directory or os.environ.get("DUCALE_LOG_DIR") or os.path.expanduser("~/logs/ducale")
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(now)) + ".jsonl")


def prune_logs(directory, keep_days=LOG_KEEP_DAYS, now=None):
    """Delete the session logs (*.jsonl) of that folder that are older than keep_days; returns how many."""
    import os
    limit = (now or time.time()) - keep_days * 86400
    n = 0
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if name.endswith(".jsonl") and os.path.isfile(path) and os.path.getmtime(path) < limit:
            os.remove(path)
            n += 1
    return n
