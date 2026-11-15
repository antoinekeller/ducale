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


@dataclass
class StepFinished(Event):
    kind: ClassVar[str] = "step_finished"
    index: int
    total: int
    result: str
    t: float = field(default_factory=time.time)


@dataclass
class SubStep(Event):
    """What the running step is doing inside (the VLM zoom: frame grabbed, image encoded, target found, zooming).
    `step` names the stage; state "running" opens it and "done" closes it, seconds is how long it took (when known).
    It belongs to the step that is running; it arrives while that step is still blocked."""
    kind: ClassVar[str] = "substep"
    step: str
    text: str
    state: str
    seconds: float | None = None
    t: float = field(default_factory=time.time)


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
        self.f.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()
