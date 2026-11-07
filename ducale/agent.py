"""The agent: one line from the user in, a stream of events out.

    for event in agent.handle("zoom sur les fleurs"):
        render(event)

It asks the model for a command list (or takes JSON typed by hand), validates it, stops on a question or a refusal,
checks camera-only mode and the safety gate, then runs the steps one at a time, yielding an event before and after
each. It knows nothing about the terminal. Slash commands (/state, /hold) are answered here as well.
"""
from .errors import CameraError, ExecError, LinkError
from .events import (Interrupted, Malformed, ModelOutput, NoCamera, NoVehicle, NotExecuted, Notice, Plan, Problem,
                     Prompt, StepFailed, StepFinished, StepStarted, Unsafe)
from .language import parse
from .registry import TOOLS
from .safety import check_plan, describe

COMMANDS = "commands: /state /hold /quit"


class Agent:
    def __init__(self, model, link, executor, limits):
        self.model, self.link, self.ex, self.lim = model, link, executor, limits

    def attach(self, link, camera):
        """Swap what the agent is connected to (a drone or a camera appeared or went away); never while a command runs."""
        self.link, self.ex.link, self.ex.camera = link, link, camera

    def handle(self, line):
        yield Prompt(line)
        try:
            yield from self._slash(line) if line.startswith("/") else self._prompt(line)
        except (LinkError, RuntimeError) as e:       # the model endpoint or the link failed outside a step
            yield Problem(str(e))

    def _slash(self, line):
        if line == "/state":
            yield Notice(str(self.link.state()) if getattr(self.link, "connected", True) else "no drone connected")
        elif line == "/hold":
            self.link.hold()
            yield Notice("holding position")
        else:
            yield Notice(COMMANDS)

    def _prompt(self, line):
        if self.model is None and not line.startswith("{"):
            yield Notice("--llm none: enter JSON")
            return
        raw = line if line.startswith("{") else self.model.translate(line)
        yield ModelOutput(raw)
        calls, err = parse(raw)
        if err:
            yield Malformed(err)
            return
        asked = [c for c in calls if TOOLS[c["fn"]].category == "control"]
        if asked:  # never mix a refusal/clarification with actions: do nothing
            yield NotExecuted([(c["fn"], c["args"]["reason"]) for c in asked])
            return
        if not getattr(self.link, "connected", True):  # camera-only mode
            needs = [c["fn"] for c in calls if TOOLS[c["fn"]].needs_vehicle]
            if needs:
                yield NoVehicle(needs)
                return
        if getattr(self.ex, "camera", None) is None:   # --no-camera: refuse the whole plan before anything moves
            needs = [c["fn"] for c in calls if TOOLS[c["fn"]].needs_camera]
            if needs:
                yield NoCamera(needs)
                return
        problems = check_plan(calls, self.link.state(), self.lim)
        if problems:
            yield Unsafe(problems)
            return
        yield Plan([describe(c) for c in calls])
        for i, c in enumerate(calls, 1):
            yield StepStarted(i, len(calls), describe(c))
            try:
                result = self.ex.run(c)
            except (ExecError, LinkError, CameraError) as e:
                yield StepFailed(i, len(calls), str(e))
                return
            except KeyboardInterrupt:
                self.link.hold()
                yield Interrupted()
                return
            yield StepFinished(i, len(calls), result)
