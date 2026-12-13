"""The agent: one line from the user in, a stream of events out.

    for event in agent.handle("zoom on the car"):
        render(event)

It asks the model for a command list (or takes JSON typed by hand), validates it, stops on a question or a refusal,
checks camera-only mode and the safety gate, then runs the steps one at a time, yielding an event before and after
each. It knows nothing about the terminal. The only slash command (/quit) is handled by the front ends; any other is answered here.
"""
from .errors import CameraError, ExecError, LinkError, PilotTookOver
from .events import (Confirm, Declined, Interrupted, ManualTakeover, Malformed, ModelOutput, NoCamera, NoVehicle, NotExecuted, Notice, Plan, PlanChanged, Problem,
                     Prompt, StepFailed, StepFinished, StepStarted, Unsafe)
from .language import parse
from .registry import TOOLS
from .safety import check_plan, describe

COMMANDS = "commands: /quit"


class Agent:
    def __init__(self, model, link, executor, limits):
        self.model, self.link, self.ex, self.lim = model, link, executor, limits
        self.manual = False       # manual mode: ask before flight actions (takeoff, land, move, turn...); auto: never ask
        self.confirm = None       # () -> bool, called (and may block) when a plan needs the user's OK; None = decline
        self._inserted = []       # steps that a running step asked to add right after itself, see _steps

    def attach(self, link, camera):
        """Swap what the agent is connected to (a drone or a camera appeared or went away); never while a command runs."""
        self.link, self.ex.link, self.ex.camera = link, link, camera

    def handle(self, line):
        yield Prompt(line)
        try:
            yield from self._slash(line) if line.startswith("/") else self._prompt(line)
        except (LinkError, RuntimeError) as e:       # the model endpoint or the link failed outside a step
            yield Problem(str(e))

    def _steps(self, calls):
        """The plan: one line per call, or one per stage for a tool that has stages (zoom_on: encode, detect, fly wide, ...)."""
        out = []
        for c in calls:
            tool = TOOLS[c["fn"]]
            if tool.stages is None:
                out.append((describe(c), lambda c=c: self.ex.run(c)))
            else:
                state = {}
                out += [(text, self._bind(fn, state)) for text, fn in tool.stages(c["args"])]
        return out

    def _bind(self, fn, state):
        """A stage as a thunk. A stage may put `state["insert"] = [(plan line, stage), ...]`: those steps are added to the plan right after it."""
        def run():
            result = fn(self.ex, state)
            more = state.pop("insert", None)
            if more:
                self._inserted += [(text, self._bind(f, state)) for text, f in more]
            return result
        return run

    def _slash(self, line):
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
        run = self._steps(calls)                      # [(plan line, thunk)]: a tool with stages is several lines
        answers = {describe(c) for c in calls if c["fn"] == "ask_vlm" or TOOLS[c["fn"]].category == "telemetry"}
        steps = [text for text, _ in run]
        yield Plan(steps)
        if any(c["fn"] in ("arm", "takeoff") for c in calls) and self.link.state().rc_ok is False:
            yield Notice("no RC signal: the autopilot does not receive your transmitter, you could not take manual control")
        if self.manual and any(TOOLS[c["fn"]].needs_confirmation for c in calls):
            yield Confirm(steps)
            if not (self.confirm and self.confirm()):
                yield Declined()
                return
        i = 0
        while i < len(run):
            text, thunk = run[i]
            i += 1
            yield StepStarted(i, len(run), text)
            try:
                result = thunk()
            except (ExecError, LinkError, CameraError) as e:
                yield StepFailed(i, len(run), str(e))
                return
            except PilotTookOver as e:
                yield ManualTakeover(e.mode)
                return
            except KeyboardInterrupt:
                self.link.hold()
                yield Interrupted()
                return
            yield StepFinished(i, len(run), result, answer=text in answers)
            if self._inserted:                           # the step added steps (it needs a wider search): they come next
                extra, self._inserted = self._inserted, []
                run[i:i] = extra
                yield PlanChanged(i, [t for t, _ in extra])
