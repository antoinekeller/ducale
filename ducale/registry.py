"""The tool registry: one definition of every call ducale can make.

A call is {"fn": <tool name>, "args": {...}}. Everything that has to know about a tool reads it from here instead of
keeping its own list: the validator and the compact text format (language.py), the safety gate (safety.py), the
executor (executor.py), the plan text, the docs table, and the tests that keep them consistent. Adding a tool means
adding one Tool in ducale/tools/.

A Tool carries its arguments, how the model writes it, how it is described in a plan, what the safety gate checks and
how the executor runs it. The check and run functions are plain functions and this module imports nothing heavy, so the
trainer on the GPU box can import the language without MAVLink or HTTP.
"""
from dataclasses import dataclass
from typing import Callable, Optional

CATEGORIES = ("flight", "camera", "telemetry", "control")


def no_check(sim, args, limits):
    return None


@dataclass(frozen=True)
class Arg:
    name: str
    spec: object          # float | (float, NoneType) | str | [allowed values]: the vocabulary of language._ok
    unit: str = ""


@dataclass(frozen=True)
class Compact:
    """How a call is written in the model's compact text; `verbs` are all the first words that mean this tool."""
    verbs: tuple
    usage: str                    # shown in docs, e.g. "mv F R U"
    encode: Callable              # args -> the whole call as text
    decode: Callable              # (verb, tokens) -> args; raises ValueError on a malformed call


@dataclass(frozen=True)
class Tool:
    name: str
    category: str                 # flight | camera | telemetry | control
    summary: str
    args: tuple
    compact: Compact
    describe: Callable            # args -> the line shown in a plan
    run: Optional[Callable] = None        # (executor, **args) -> result text; None for tools that never execute
    check: Callable = no_check            # (sim, args, limits) -> error text or None; may update the predicted state
    needs_airborne: bool = False          # the gate refuses it unless the vehicle is flying
    examples: tuple = ()                  # (sentence, compact text) pairs: docs and consistency tests
    notes: str = ""
    moves_vehicle: bool = False           # a camera tool whose last step flies the drone (orbit around an object): manual mode asks before it
    needs_telemetry: bool = False         # a camera tool that also reads the vehicle's state (position, attitude): needs the drone connected
    stages: Optional[Callable] = None     # args -> [(plan line, run)]: the call as several steps of the plan; run(executor, state)
                                          # -> result text, `state` is a dict shared by the stages of one call. `run` still works alone

    @property
    def needs_vehicle(self):
        """Flight and telemetry calls need the autopilot; camera calls do not (unless they read the vehicle's state)."""
        return self.category in ("flight", "telemetry") or self.needs_telemetry

    @property
    def needs_confirmation(self):
        """Manual mode asks before these: every flight action except holding position and setting the speed."""
        return (self.category == "flight" and self.name not in ("hover", "set_speed")) or self.moves_vehicle

    @property
    def needs_camera(self):
        """Camera calls need the camera API."""
        return self.category == "camera"

    @property
    def needs_gps(self):
        """The gate wants a 3D GPS fix before it lets a flight call through (or a call that turns a picture into a position)."""
        return self.category == "flight" or self.needs_telemetry


TOOLS = {}
VERBS = {}


def register(tool):
    if tool.name in TOOLS:
        raise ValueError(f"tool {tool.name!r} is registered twice")
    if tool.category not in CATEGORIES:
        raise ValueError(f"{tool.name}: unknown category {tool.category!r}")
    for verb in tool.compact.verbs:
        if verb in VERBS:
            raise ValueError(f"verb {verb!r} of {tool.name} is already used by {VERBS[verb].name}")
    TOOLS[tool.name] = tool
    VERBS.update({verb: tool for verb in tool.compact.verbs})
    return tool


def names(category):
    return [t.name for t in TOOLS.values() if t.category == category]


def markdown_table():
    """The command table of docs/ducale.md, generated so it cannot drift from the tools."""
    rows = ["| compact | call | effect |", "|---|---|---|"]
    for t in TOOLS.values():
        effect = t.summary + (f"; {t.notes}" if t.notes else "")
        rows.append(f"| `{t.compact.usage}` | `{t.name}` | {effect} |")
    return "\n".join(rows)
