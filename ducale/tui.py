"""The terminal UI: what `ducale` shows on a terminal. A conversation, a prompt, and a live status bar.

Each prompt becomes a turn that shows how ducale understood it (the model's command), the plan with every step's status as
it runs, and the safety verdict, rejection or failure. The turn is built from the same events the plain CLI prints
(ducale/events.py); the agent runs in a worker thread, so the screen stays alive while the drone flies. Esc or Ctrl-C asks
the running step to stop and holds the vehicle; Ctrl-D on an empty line leaves. Needs the `textual` package (`ducale --plain` does not).
"""
import functools
import math
import os
import re
import textwrap
import threading
import time
from urllib.parse import urlparse

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Input, Static

from . import connect
from . import events as ev
from . import netlink, status
from .language import decode
from .link import NoLink
from .registry import TOOLS
from .suggest import suggest

HELP = ("ask in English or French: \"take off\", \"go forward 10 m\", \"zoom on the car\", \"what is my battery?\"\n"
        "Esc or Ctrl-C: hold now (drops what is queued)      up/down: history      /examples: more to try\n"
        "you can type the next command while one runs: it waits its turn      /quit or Ctrl-D on an empty line: leave")
EXAMPLES = """what ducale can do (each line is a sentence you can type; they can be chained with "then"):
  fly        take off to 15 meters  ·  go forward 10 m  ·  go right 20 m  ·  go up 5 m  ·  turn right 90 degrees  ·  set speed to 3 m/s  ·  return to launch  ·  land
  telemetry  what is my battery?  ·  what is my altitude?  ·  what is my heading?  ·  where am I?  ·  what time is it?  ·  what day is it?
  camera     zoom on the car  ·  zoom x3  ·  zoom out  ·  look up  ·  look down  ·  look center (moves the crop, same zoom)
  ask        describe the scene  ·  what is the person doing?  ·  how many cars are there?  ·  is it day or night?
  find       look for the person (turns right until it sees one)  ·  localize the car (its GPS position)  ·  track the person  ·  stop tracking
  circle     orbit around the table  ·  circle the car  ·  orbit around 47.397742, 8.545594
  chains     take off to 10 m then go forward 20 m then land  ·  take off then look for the car  ·  look for the person then orbit around it"""
LOST_AFTER = 5.0          # seconds of silence from the autopilot before the drone is given up
GPS_FIX = {0: "no fix", 1: "no fix", 2: "2D", 3: "3D", 4: "3D DGPS", 5: "RTK float", 6: "RTK fixed"}
LOGO = ("▀▛▘      ▝▜▀",              # a drone seen from the front in quadrant blocks (2x2 pixels a character), 12 wide: rotors, body with eyes, feet
        " ▀▜█▜██▛█▛▀ ",
        "  ▝█▀▀▀▀█▘  ")
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
STAR = "·✢✳✶✻✽✻✶✳✢"          # the glyph of the 'working' line, it grows and shrinks like a pulse (like Claude Code)
BLINK_TICKS = 5                 # ticks (0.1 s) per phase of the blinking ● of a running step
STAR_TICKS = 2                  # ticks (0.1 s) per frame
WORKING = "Ducaling"
# The colours of Claude Code's own spinner line and mode line, read from a screenshot of it (dark theme, 24-bit): the orange of "Gusting…" and its lighter
# shimmer that sweeps across the word, the gold of "auto mode on", the grey of the hints around it.
CLAUDE_ORANGE, CLAUDE_SHIMMER, AUTO_GOLD, HINT_GREY = "#d77757", "#eb9f7f", "#ffc107", "#999999"
SHIMMER_WIDTH = 3                       # letters lit at a time
SHIMMER_TICKS = 2                       # ticks (0.1 s) per letter of the sweep
# The grey line of the running step, with a blinking ● at the start of the line, names what is going on ("Taking off…", with [37%] when the step can tell
# how far it is). When the step is done the line is replaced by its result sentence with a solid ● ("Took off, now at 5.0 m"). Only for a tool that is a single
# step; a tool with stages (zoom on an object...) keeps its stage lines.
DOING = {"orbit": "Orbiting around {t}", "approach": "Getting closer to {t}"}      # the target without its quotes; every other step says its plan line as it goes: "Taking off to 5 m…"
BULLET = os.environ.get("DUCALE_BULLET") or "●"      # the dot before each answer: Claude Code uses ● on Linux (⏺ on a Mac); DUCALE_BULLET=⏺ to try another


GERUNDS = {"take": "Taking", "move": "Moving", "turn": "Turning", "face": "Facing", "zoom": "Zooming", "go": "Going", "set": "Setting", "look": "Looking",
           "read": "Reading", "stop": "Stopping", "track": "Tracking", "hold": "Holding", "return": "Returning", "land": "Landing", "disarm": "Disarming",
           "arm": "Arming", "orbit": "Orbiting", "get": "Getting", "locate": "Locating", "search": "Searching", "grab": "Grabbing", "detect": "Detecting",
           "compute": "Computing", "find": "Finding", "start": "Starting", "encode": "Encoding", "fly": "Flying", "climb": "Climbing", "rotate": "Rotating",
           "change": "Changing", "send": "Sending", "wait": "Waiting", "approach": "Approaching", "follow": "Following"}


def ongoing(text):
    """A plan line as what is going on now: "turn 90° right" -> "Turning 90° right", "move backwards 50 m" -> "Moving backwards 50 m"."""
    first, _, rest = text.partition(" ")
    if first == "vlm":                                           # "vlm query: what is that"
        return "Asking the VLM:" + rest.partition(":")[2] if ":" in rest else "Asking the VLM"
    word = GERUNDS.get(first.lower())
    if word is None:                                             # a verb not in the table: the usual rules, else the line as it is
        w = first.lower()
        if not w.isalpha() or len(w) < 3:
            return text[:1].upper() + text[1:]
        word = (w[:-1] if w.endswith("e") and not w.endswith("ee") else w) + "ing"
        word = word[:1].upper() + word[1:]
    second, _, tail = rest.removeprefix("and ").partition(" ") if rest.startswith("and ") else ("", "", "")
    if second.lower() in GERUNDS:                                # "grab and encode the view" -> "Grabbing and encoding the view"
        return f"{word} and {GERUNDS[second.lower()].lower()} {tail}".rstrip()
    return f"{word} {rest}".rstrip()


def duration(secs):
    """3s, 1m 05s, 1h 02m: how long a turn has been running."""
    secs = int(secs)
    if secs < 60:
        return f"{secs}s"
    if secs < 3600:
        return f"{secs // 60}m {secs % 60:02d}s"
    return f"{secs // 3600}h {secs % 3600 // 60:02d}m"
ICON = {"pending": ("○", "dim"), "running": ("▸", "bold yellow"), "done": ("✓", "green"), "failed": ("✗", "bold red")}


SAY_RULES = (                                    # (regex on the step's result, sentence) for the results that read badly as they are: first person, one fact
    (r"^armed$", lambda m: "I armed the motors"),
    (r"^disarmed$", lambda m: "I disarmed the motors"),
    (r"^landed$", lambda m: "I landed"),
    (r"^landed at home$", lambda m: "I flew back to the launch point and landed"),
    (r"^holding position$", lambda m: "I am holding position"),
    (r"^moved (.*)$", lambda m: f"I moved {m.group(1)}"),                                  # "I moved backwards 50 m", "I moved forward 10 m and up 5 m"
    (r"^flew to (.*)$", lambda m: f"I flew to {m.group(1)}"),
    (r"^altitude changed to (.*)$", lambda m: f"I changed the altitude to {m.group(1)}"),
    (r"^heading (\d+) deg \((\w+)\)$", lambda m: f"I turned: I now face {m.group(1)}° ({m.group(2)})"),
    (r"^speed ([\d.]+) m/s$", lambda m: f"I set the speed to {m.group(1)} m/s"),
    (r"^zoom x([\d.]+)$", lambda m: f"I zoomed the camera to x{m.group(1)}"),
    (r"^looking (up|down|center)\b", lambda m: f"I moved the camera view {m.group(1)}"),
    (r"^zoomed on '(.*)' \(zoom x([\d.]+)\)", lambda m: f"I zoomed on the {m.group(1)} (x{float(m.group(2)):g})"),
    (r"^found (\d+) '(.*)'", lambda m: f"I found {m.group(1)} {m.group(2)} in the view"),
    (r"^closer to '(.*)': (.*)$", lambda m: f"I got closer to {m.group(1)}: {m.group(2)}"),
    (r"^orbited ([\d.\-]+), ([\d.\-]+): (\d+) laps? in (\d+) s", lambda m: f"I flew {m.group(3)} lap around {m.group(1)}, {m.group(2)} in {m.group(4)} s and I am holding position"),
    (r"^following '(.*)' with ", lambda m: f"I am following {m.group(1)} with the camera"),
    (r"^stopped tracking '(.*)'", lambda m: f"I stopped tracking {m.group(1)}"),
    (r"^was not tracking anything", lambda m: "I was not tracking anything"),
)
ANSWER_RULES = (                                 # the telemetry answers (not the VLM's, which are free text)
    (r"^battery (.*?)(?:, ([\d.]+) V)?$", lambda m: f"The battery is at {m.group(1)}" + (f" ({m.group(2)} V)" if m.group(2) else "")),
    (r"^([\d.\-]+) m above home", lambda m: f"I am flying {m.group(1)} m above home"),
    (r"^GPS ([\d.\-]+), ([\d.\-]+), (\d+) satellites", lambda m: f"I am at {m.group(1)}, {m.group(2)} ({m.group(3)} satellites)"),
    (r"^([\d.]+) m/s ground speed$", lambda m: f"I am going {m.group(1)} m/s"),
    (r"^(\d+) deg \((\w+)\)$", lambda m: f"I am facing {m.group(1)}° ({m.group(2)})"),
    (r"^(armed|disarmed)$", lambda m: f"The motors are {m.group(1)}"),
    (r"^(\d+) m from home$", lambda m: f"I am {m.group(1)} m from home"),
)


def say(step):
    """The sentence a finished step leaves in the transcript ('' = nothing: a working stage such as encoding the view)."""
    head = step["result"].split("\n")[0].strip() if step["result"] else ""
    if step.get("answer") and head:
        for pattern, make in ANSWER_RULES:
            m = re.match(pattern, head)
            if m:
                return make(m)
        return head                                              # the answer to a question, as it is
    if head.startswith("encoded in"):
        return ""
    if head.startswith("dry run"):
        head = ""
    for pattern, make in SAY_RULES:
        m = re.match(pattern, head)
        if m:
            return make(m)
    if step["text"].startswith("take off") and head.startswith("at "):
        return f"I took off and climbed to {head[3:]}"
    text = head or step["text"]
    return text[:1].upper() + text[1:]


class TurnView(Static):
    """One prompt and everything that followed it, built up event by event."""

    def __init__(self, line):
        super().__init__("")
        self.line, self.t0, self.blocks, self.current, self.plan = line, None, [], None, []
        self.live, self.phase, self.began, self.frame, self.asking = False, "Understanding", time.monotonic(), 0, False
        self.elapsed, self.ended = None, ""        # set when the turn ends: "Done in 3s · 9:41 PM"
        self.step_began = 0.0
        self.understood = ""                       # "understood in 52 ms: takeoff 5;zoom 2": the model's answer, a grey line while the turn runs
        self.progress = None                       # how far the running step is (0..1) when it can say
        self.activity = []                         # transient grey lines under the running step (the MAVLink a simulated link sent); gone when it ends
        self.update(self.build())

    # -- the running indicator: a spinner, what is going on, how long, and how to stop it (like Claude Code)
    ACTIVITY_LINES = 4

    def start(self):
        self.live, self.began = True, time.monotonic()
        self.update(self.build())

    def note(self, text):
        """One more transient line under the running step; only the last few are kept, and none survives the turn."""
        self.activity = (self.activity + [text])[-self.ACTIVITY_LINES:]

    def set_progress(self, fraction):
        """How far the running step is (0..1), shown as [37%] at the end of its grey line."""
        if self.live and self.current is not None and self.current["status"] == "running" and fraction != self.progress:
            self.progress = fraction
            self.update(self.build())

    def finish(self):
        self.live = False
        self.elapsed = time.monotonic() - self.began
        self.ended = time.strftime("%I:%M %p").lstrip("0")
        self.update(self.build())

    def on_mount(self):
        self.set_interval(0.1, self._spin)

    def _spin(self):
        if self.live:
            self.frame += 1
            self.update(self.build())

    # -- event -> state
    def apply(self, e):
        if isinstance(e, ev.Prompt):
            self.t0 = e.t
        elif isinstance(e, ev.ModelOutput):
            self.phase = "Checking the plan"
            self.blocks.append(("understood", e.raw, None if self.t0 is None else (e.t - self.t0) * 1000))
            self.understood = "understood" + ("" if self.t0 is None else f" in {(e.t - self.t0) * 1000:.0f} ms") + f": {e.raw}"[:100]
        elif isinstance(e, ev.Plan):
            self.plan = [{"text": t, "status": "pending", "result": "", "trace": []} for t in e.steps]
            self.blocks.append(("plan", self.plan))
        elif isinstance(e, ev.PlanChanged):                    # steps added after the one that just finished: the plan block is the same list
            self.plan[e.index:e.index] = [{"text": t, "status": "pending", "result": "", "trace": []} for t in e.steps]
        elif isinstance(e, ev.Declined):
            self.blocks.append(("note", "bold yellow", "■ cancelled: nothing was run"))
        elif isinstance(e, ev.StepStarted):
            self.current = self.plan[e.index - 1]
            self.current["status"] = "running"
            self.phase = e.text
            self.progress, self.activity = None, []
            self.step_began = time.monotonic()
            single = e.fn in DOING and (e.fn not in TOOLS or TOOLS[e.fn].stages is None)      # a tool with stages keeps its stage lines
            found = re.search(r"'(.*)'", e.text) or re.search(r"around (.*)$", e.text)           # the object ('the car') or the coordinates of `orbit LAT LON`
            target = found.group(1) if found else "the object"
            self.current["doing"] = (DOING[e.fn].format(t=target) if single else ongoing(e.text)) + "…"
        elif isinstance(e, ev.StepFinished):
            self.plan[e.index - 1].update(status="done", result=e.result, answer=e.answer)
            self.progress, self.activity = None, []
        elif isinstance(e, ev.StepFailed):
            self.plan[e.index - 1].update(status="failed", result=e.error)
            self.blocks.append(("note", "bold red", "stopped: the remaining steps were skipped"))
        elif isinstance(e, ev.Interrupted):
            self.phase = "Holding position"
            if self.current is not None and self.current["status"] == "running":
                self.current["status"] = "failed"
            self.blocks.append(("note", "bold yellow", "■ interrupted: holding position"))
        elif isinstance(e, ev.ManualTakeover):
            self.phase = "Manual RC took over"
            if self.current is not None and self.current["status"] == "running":
                self.current["status"] = "failed"
            self.blocks.append(("note", "bold yellow", "■ Manual RC took over: the remaining steps were skipped"))
        elif isinstance(e, ev.Malformed):
            self.blocks.append(("note", "bold red", f"✗ the model's answer was rejected: {e.error}"))
        elif isinstance(e, ev.NotExecuted):
            self.blocks.append(("note", "yellow", "◇ nothing done: " + ", ".join(f"{fn} ({reason})" for fn, reason in e.items)))
        elif isinstance(e, ev.NoVehicle):
            self.blocks.append(("note", "bold red", "✗ no drone connected: only camera commands can run; needs the drone: "
                                + ", ".join(e.needs)))
        elif isinstance(e, ev.NoCamera):
            self.blocks.append(("note", "bold red", "✗ no camera (--no-camera): only flight and telemetry can run; needs the "
                                "camera: " + ", ".join(e.needs)))
        elif isinstance(e, ev.Unsafe):
            self.blocks.append(("verdict", e.problems))
        elif isinstance(e, ev.Problem):
            self.blocks.append(("note", "bold red", f"✗ error: {e.message}"))
        elif isinstance(e, ev.Notice):
            self.blocks.append(("note", "", e.text))
        self.update(self.build())

    def add_trace(self, lines):
        """MAVLink messages sent by the simulated link, shown under the step that sent them."""
        if self.current is not None and lines:
            self.current["trace"].extend(lines)
        for line in lines:
            self.note("sent " + line.strip()[:100])
        if lines:
            self.update(self.build())

    # -- state -> text
    PROMPT_BG = "on #373737"

    def _prompt_text(self):
        """What was typed, on a grey band as wide as the window (a long line wraps inside the band), like Claude Code."""
        width = self.size.width
        if not width:                                            # not laid out yet: the band appears at the first resize
            t = Text("❯ ", style=f"bold {self.PROMPT_BG}")
            t.append(self.line, style=self.PROMPT_BG)
            return t
        lines = textwrap.wrap(self.line, width - 2, break_long_words=True) or [""]
        t = Text()
        for i, line in enumerate(lines):
            if i:
                t.append("\n")
            t.append(("❯ " if i == 0 else "  "), style=f"bold {self.PROMPT_BG}")
            t.append(line.ljust(width - 2), style=self.PROMPT_BG)
        return t

    def _bullet(self, sentence):
        """'● sentence', wrapped with the following lines indented under the text (like Claude Code), not under the dot."""
        width = max(20, (self.size.width or 80) - 2)
        lines = []
        for para in sentence.split("\n"):
            lines += textwrap.wrap(para, width) or [""]
        t = Text(BULLET + " ")
        t.append(("\n  ").join(lines))
        return t

    def on_resize(self, event):
        self.update(self.build())                            # the wrapping depends on the width

    def _parts(self):
        """(one Text per finished step / note, stopped?): a sentence for each step that is done, the problems as they are."""
        stopped, parts = False, []
        for b in self.blocks:
            kind = b[0]
            if kind == "plan":
                for step in b[1]:
                    if step["status"] == "failed":
                        stopped = True
                        head = step["result"].split("\n")[0] if step["result"] else ""
                        parts.append(Text(f"✗ {step['text']}" + (f"   {head}" if head else ""), style="red"))
                    elif step["status"] == "done":
                        sentence = say(step)
                        if sentence:
                            parts.append(self._bullet(sentence))
                    elif not self.live:                                        # never ran (stopped before it)
                        parts.append(Text(f"○ {step['text']}", style="dim"))
            elif kind == "verdict":
                stopped = True
                v = Text("✗ the safety gate rejected the plan", style="bold red")
                for problem in b[1]:
                    v.append(f"\n    - {problem}", style="red")
                parts.append(v)
            elif kind == "note":
                stopped = stopped or b[1].startswith(("bold red", "bold yellow"))
                parts.append(Text(b[2], style=b[1]))
            # "understood" is working, not a result: a grey line while it runs, then the session log only
        return parts, stopped

    def build(self):
        """The turn as a chat: what was typed, then one plain sentence per step as soon as it is done (the answer itself for a
        question), a blank line between them; while it runs a few grey lines say what is going on (they vanish), and when it
        has ended a grey 'Done in 3s · 9:41 PM'."""
        t = self._prompt_text()
        t.append("\n")                                       # a blank line after what was typed
        parts, stopped = self._parts()
        if self.live and self.understood:                      # grey, right under what was typed; gone when the turn ends
            t.append(f"  ⎿ {self.understood}\n", style="dim")
        for part in parts:
            t.append("\n")
            t.append_text(part)
            t.append("\n")
        if self.live and self.asking:
            for b in self.blocks:                              # the plan to approve
                if b[0] == "plan":
                    t.append("\n")
                    for i, step in enumerate(b[1], 1):
                        t.append(f"\n  ○ {i}  {step['text']}", style="dim")
            t.append("\n\n? ", style="bold yellow")
            t.append("Run this plan?", style="bold")
            t.append("  Enter or y = yes · n or Esc = no", style="dim")
        elif self.live:                                        # the running step (a blinking ●), then what comes next
            pending = []
            for step in self.plan:
                if step["status"] == "running":                # the ● at the start of the line blinks, then the result sentence above takes its place, solid
                    mark = "●" if self.frame // BLINK_TICKS % 2 == 0 else " "
                    t.append(f"\n{mark} {step.get('doing', step['text'] + '…')}", style="dim")
                    if self.progress is not None:
                        t.append(f" [{int(self.progress * 100)}%]", style="dim")
                    t.append(f" · {duration(time.monotonic() - self.step_began)}", style="dim")
                    for line in self.activity:
                        t.append(f"\n  · {line}", style="dim")
                elif step["status"] == "pending":
                    pending.append(step["text"])
            if pending:                                        # what comes after the running step: ⎿  Next steps:, then one line each
                t.append("\n  ⎿  Next steps:", style="dim")
                for text in pending:
                    t.append(f"\n       ○ {text[:1].upper() + text[1:]}", style="dim")
        elif self.ended:
            secs = 0 if self.elapsed is None else self.elapsed
            t.append(f"\n✻ {'Stopped' if stopped else 'Done'} in {duration(secs)} · {self.ended}", style="dim")
        return t

    def working_text(self):
        """The 'Ducaling… (3s)' line: the app draws it just above the prompt, not inside the transcript."""
        t = Text()
        t.append(f"{STAR[self.frame // STAR_TICKS % len(STAR)]} ", style=CLAUDE_ORANGE)
        word = f"{WORKING}…"
        lit = self.frame // SHIMMER_TICKS % (len(word) + 8) - SHIMMER_WIDTH          # the highlight enters from the left, leaves on the right, then a pause
        for i, ch in enumerate(word):
            t.append(ch, style=CLAUDE_SHIMMER if lit <= i < lit + SHIMMER_WIDTH else CLAUDE_ORANGE)
        t.append(f" ({duration(time.monotonic() - self.began)})", style=HINT_GREY)
        return t


class DucaleApp(App):
    CSS = """
    Screen { layout: vertical; padding-top: 1; }          /* a blank line above the header */
    #header { height: auto; min-height: 4; }
    #top { width: 1fr; height: 4; padding: 0 1; }
    #log { height: 1fr; padding: 0 1; }
    TurnView { margin-bottom: 1; }
    #working { height: auto; margin: 0 1; }
    #promptbox { height: 3; margin: 0 1; border-top: solid gray; border-bottom: solid gray; }
    #chevron { width: 2; height: 1; color: white; text-style: bold; }
    #prompt { border: none; padding: 0; height: 1; background: transparent; }
    #prompt:focus { border: none; background: transparent; }
    #status { width: auto; max-width: 60%; height: auto; padding: 0 1; text-align: right; }
    #mode { height: 1; padding: 0 1; }
    """
    BINDINGS = [Binding("escape", "hold", "hold", priority=True), Binding("ctrl+c", "hold", "hold", priority=True, show=False),
                Binding("ctrl+d", "leave", "leave", priority=True), Binding("shift+tab", "cycle_mode", "mode", priority=True),
                Binding("tab", "accept_suggestion", "suggestion", priority=True, show=False),
                Binding("y", "answer(True)", "yes", show=False), Binding("enter", "answer(True)", "yes", show=False),
                Binding("n", "answer(False)", "no", show=False)]

    def __init__(self, agent, log=None, history_path=None, dry_run=False, retry=None, who=None, load_model=None):
        """load_model: () -> model, run in the background after the window is up; who: (model label or a function of the model, user name) for the header; retry: what to keep looking for while it is missing, {"drone": [addresses], "camera": [urls], "seconds": s,
        "every": s}; a missing key or None means "do not look"."""
        super().__init__()
        self.theme = "ansi-dark"                 # the terminal's own colours and background (the Ubuntu purple), not Textual's
        self.agent, self.executor, self.log_file = agent, agent.ex, log
        self.who = who or ("", "")
        self.load_model, self.loading = load_model, load_model is not None
        self.history_path, self.dry_run, self.retry = history_path, dry_run, retry or {}
        self.suggestion, self._last_calls, self._last_prompt = None, [], ""
        self.busy, self.info, self.io_lock, self._last_progress, self._polls = False, {}, threading.Lock(), 0.0, 0
        self._reconnecting, self._pending, self._said = False, {}, set()
        self._asking, self._answer, self._ok = False, threading.Event(), False
        self._queue = []                         # lines typed while a command runs: they run one after the other, in order
        agent.confirm = self._ask
        self.history = self._load_history()
        self.hist_pos = len(self.history)
        if hasattr(agent.link, "echo"):
            agent.link.echo = False              # the simulated link prints; the screen shows its messages under the step
        self.executor.on_progress = self._progress
        self.executor.on_track = self._track_event

    @property
    def link(self):
        return self.agent.link

    @property
    def camera(self):
        return self.executor.camera

    @property
    def connected(self):
        return getattr(self.agent.link, "connected", True)

    # -- layout
    def compose(self) -> ComposeResult:
        with Horizontal(id="header"):                    # the logo and names on the left, the vehicle status in the top-right corner
            yield Static(self._top_text(), id="top")
            yield Static(self._status_text(), id="status")
        yield VerticalScroll(id="log")
        yield Static("", id="working")                   # 'Ducaling… (3s)' while a command runs, just above the prompt
        with Horizontal(id="promptbox"):                 # two horizontal rules and a chevron, no box
            yield Static("❯ ", id="chevron")
            yield Input(placeholder="tell the drone what to do", id="prompt")
        yield Static(self._mode_text(), id="mode")

    def on_mount(self):
        self.query_one("#prompt", Input).focus()
        self.set_interval(1.0, self._poll)
        self.set_interval(0.2, self._tick_working)
        if self.retry.get("drone") or self.retry.get("camera"):
            self.set_interval(self.retry.get("every", 3.0), self._reconnect)
            self.set_timer(self.retry.get("first", 3.0), self._reconnect)       # the first look right away, not after one period
        if self.load_model is not None:
            self._model_line = self._event("wait", self._model_name(), "loading…", quiet=True)
            self.run_worker(self._load, thread=True, group="model")
        self._poll()

    def _model_name(self):
        model = self.who[0]
        return model(self.agent.model) if callable(model) else (model or "model")

    def _load(self):
        """Worker thread: the model loads after the window is up (Qwen takes a few seconds, torch is slow to import)."""
        model, error = None, None
        try:
            try:
                from transformers.utils import logging as hf_logging
                hf_logging.disable_progress_bar()          # a progress bar would be drawn over the window
            except ImportError:
                pass
            model = self.load_model()
        except Exception as e:
            error = str(e)
        self.call_from_thread(self._loaded, model, error)

    def _loaded(self, model, error):
        self.loading = False
        self.agent.model = model
        if getattr(model, "close", None):
            import atexit
            atexit.register(model.close)
        name = self._model_name()
        if error:
            self._model_line.update(self._status_line("fail", "model did not load", f"{error}  ·  type JSON by hand, or restart"))
            self._model_line.display = True                 # only a problem is shown; the header says the rest
        else:
            self._model_line.update(self._status_line("ok", f"{name}", "loaded"))
        if self.log_file:
            self.log_file.write(ev.Notice(f"model did not load: {error}" if error else f"model loaded: {name}"))
        self._update("#top", self._top_text())
        self._merge_status({})

    def _top_text(self):
        model, user = self.who
        if callable(model):
            model = model(self.agent.model) + (" (loading…)" if self.loading else "")
        logo = LOGO
        lines = [Text.assemble(("ducale", "bold"), f"  ·  {user}" if user else ""),
                 Text(model, style="dim") if model else Text(""),
                 Text(connect.describe_connections(self.link, self.camera, self.dry_run), style="dim"), Text("")]
        out = Text()
        for i, (mark, line) in enumerate(zip(logo, lines)):
            out.append(mark, style="cyan")
            out.append("  ")
            out.append_text(line)
            if i < len(logo) - 1:
                out.append("\n")
        return out

    # -- the transcript, as plain text (tests, debugging)
    def transcript(self):
        return "\n\n".join(v.build().plain for v in self.query(TurnView))

    # -- history
    def _load_history(self):
        try:
            with open(self.history_path, encoding="utf-8", errors="replace") as f:
                return [l.rstrip("\n") for l in f if l.strip()]
        except (OSError, TypeError):
            return []

    def _remember(self, line):
        if not self.history or self.history[-1] != line:
            self.history.append(line)
            if self.history_path:
                try:
                    with open(self.history_path, "a", encoding="utf-8") as f:
                        f.write(line + "\n")
                except OSError:
                    pass
        self.hist_pos = len(self.history)

    def on_key(self, event):
        box = self.query_one("#prompt", Input)
        if event.key not in ("up", "down") or box.disabled or not box.has_focus:
            return
        self.hist_pos = max(0, self.hist_pos - 1) if event.key == "up" else min(len(self.history), self.hist_pos + 1)
        box.value = self.history[self.hist_pos] if self.hist_pos < len(self.history) else ""
        box.cursor_position = len(box.value)
        event.stop()
        event.prevent_default()

    # -- a prompt
    def on_input_submitted(self, event):
        line = event.value.strip()
        event.input.value = ""
        if not line:
            return
        if self.busy:
            self._type_ahead(line)
            return
        self._submit(line)

    def _type_ahead(self, line):
        """A line typed while a command runs (like in Claude Code): /help and /examples answer at once, anything else waits its turn."""
        if line in ("/quit", "quit", "exit"):
            self._append(Static("a command is running: press Esc to hold first, then /quit", classes="note"))
        elif line == "/help":
            self._append(Static(HELP, classes="note"))
        elif line == "/examples":
            self._append(Static(EXAMPLES, classes="note"))
        elif self.loading and not line.startswith("{"):
            self._append(Static("the model is still loading: try again in a moment (or type JSON)", classes="note"))
        else:
            self._remember(line)
            self._queue.append(line)
            self._append(Static(Text.assemble(("⏳ queued ", "yellow"), (f"({len(self._queue)}) ", "dim"), (line, "bold"), ("  runs when the current command is done · Esc drops the queue", "dim")), classes="note"))
            if self.log_file:
                self.log_file.write(ev.Notice(f"queued: {line}"))

    def _submit(self, line):
        if line in ("/quit", "quit", "exit"):
            self.exit()
            return
        if self.loading and not line.startswith("{"):
            self._append(Static("the model is still loading: try again in a moment (or type JSON)", classes="note"))
            return
        self._remember(line)
        if line == "/help":
            self._append(Static(HELP, classes="note"))
            return
        if line == "/examples":
            self._append(Static(EXAMPLES, classes="note"))
            return
        self._last_prompt, self._last_calls = line, []
        view = TurnView(line)
        view.start()
        self._view = view
        self._append(view)
        self.busy = True
        self._update("#mode", self._mode_text())
        self.query_one("#prompt", Input).placeholder = ""
        self.run_worker(functools.partial(self._work, line, view), thread=True)

    def _append(self, widget):
        log = self.query_one("#log", VerticalScroll)
        log.mount(widget)
        self.call_after_refresh(log.scroll_end, animate=False)

    def _work(self, line, view):
        """Runs in a worker thread: the agent blocks while the vehicle moves."""
        sent = len(getattr(self.link, "sent", ()))
        try:
            with self.io_lock:
                self.executor.clear_stop()
                for e in self.agent.handle(line):
                    trace = list(getattr(self.link, "sent", ())[sent:])
                    sent += len(trace)
                    self.call_from_thread(self._on_event, view, e, trace)
        except Exception as exc:                 # a bug must not freeze the UI with the prompt disabled
            self.call_from_thread(self._on_event, view, ev.Problem(f"{type(exc).__name__}: {exc}"), [])
        self.call_from_thread(self._done)

    def _on_event(self, view, e, trace):
        if isinstance(e, ev.ModelOutput):
            try:
                self._last_calls = decode(e.raw)["calls"]
            except Exception:                       # typed JSON or something the decoder refuses: no hint from it
                self._last_calls = []
        view.add_trace(trace)
        view.apply(e)
        if self.log_file:
            self.log_file.write(e)
        self.call_after_refresh(self.query_one("#log", VerticalScroll).scroll_end, animate=False)

    def _done(self):
        if getattr(self, "_view", None) is not None:
            self._view.finish()
        self.busy = False
        self._update("#mode", self._mode_text())
        box = self.query_one("#prompt", Input)
        box.disabled = False
        box.focus()
        self._refresh_suggestion()
        if self._pending:
            self._apply({})
        self._poll()
        while self._queue and not self.busy:     # the next typed-ahead line (a /help in the queue cannot occur: it answers at once)
            self._submit(self._queue.pop(0))

    # -- auto / manual mode (Shift+Tab); in manual mode flight actions wait for an OK
    def _mode_text(self):
        """The mode line; 'esc to interrupt' only while a command runs (otherwise there is nothing to interrupt)."""
        stop = " · esc to interrupt" if self.busy else ""
        if self.agent.manual:
            return Text.assemble(("⏸ manual mode", AUTO_GOLD), (f": asks before takeoff, land, move, turn… (shift+tab to cycle){stop}", HINT_GREY))
        return Text.assemble(("⏵⏵ auto mode on", AUTO_GOLD), (f" (shift+tab to cycle){stop}", HINT_GREY))

    def action_cycle_mode(self):
        self.agent.manual = not self.agent.manual
        self._update("#mode", self._mode_text())

    def _ask(self):
        """Worker thread: called by the agent when a plan needs the user's OK; blocks until it is given or refused."""
        self._answer.clear()
        self._ok = False
        self._asking = True
        self.call_from_thread(self._show_asking, True)
        self._answer.wait()
        self._asking = False
        self.call_from_thread(self._show_asking, False)
        return self._ok

    def _show_asking(self, asking):
        box = self.query_one("#prompt", Input)
        box.disabled = asking                    # y / n / Enter answer the question: they must not be typed into the box
        if not asking:
            box.disabled = False
            box.focus()
        view = getattr(self, "_view", None)
        if view is not None:
            view.asking = asking
            view.update(view.build())

    def action_answer(self, ok):
        if self._asking:
            self._ok = ok
            self._answer.set()

    def on_unmount(self):
        self.executor.stop_tracking("ducale closed")
        self._ok = False
        self._answer.set()                       # never leave the worker waiting for a key that cannot come

    # -- hold
    def action_hold(self):
        dropped = len(self._queue)
        self._queue.clear()                      # a hold means stop: nothing typed ahead may start afterwards
        tail = f" · {dropped} queued command{'s' if dropped != 1 else ''} dropped" if dropped else ""
        if self._asking:
            self.action_answer(False)
            if dropped:
                self._append(Static(f"plan refused{tail}", classes="note"))
        elif self.busy:
            self.executor.stop()                 # the waiting step raises StopRequested; the agent holds the vehicle
            self._append(Static(f"hold requested…{tail}", classes="note"))

    # -- leave
    def action_leave(self):
        """Like a shell: Ctrl-D leaves on an empty line, deletes to the right otherwise (the input box's own Ctrl-D),
        and does not leave while a command is running (Esc holds first)."""
        box = self.query_one("#prompt", Input)
        if box.value:
            box.action_delete_right()
        elif self.busy:
            self._append(Static("a command is running: press Esc to hold first, then Ctrl-D", classes="note"))
        else:
            self.exit()

    # -- what is connected: looked for in the background, so the simulator or the Jetson can be started after ducale
    def _reconnect(self):
        if self.busy or self._reconnecting:
            return
        drone, cam = self.retry.get("drone"), self.retry.get("camera")
        look_drone = bool(drone) and not self.connected
        lost = bool(drone) and self.connected and not self.dry_run and hasattr(self.link, "age") and self.link.age() > LOST_AFTER
        look_camera = bool(cam) and self.camera is None
        if look_drone or lost or look_camera:
            self._reconnecting = True
            self.run_worker(functools.partial(self._reconnect_io, look_drone, lost, look_camera), thread=True, group="reconnect")

    def _reconnect_io(self, look_drone, lost, look_camera):
        got = {}
        try:
            if lost:
                got["lost"] = True
            if look_drone:
                link, problems = connect.find_drone(self.retry["drone"], self.retry.get("seconds", 2.0))
                if link is not None:
                    got["link"] = link
                for conn, why in problems.items():
                    if "no PX4 heartbeat" not in why and (conn, why) not in self._said:
                        self._said.add((conn, why))
                        got.setdefault("problems", []).append(f"{conn}: {why}")
            if look_camera:
                cam = connect.find_camera(self.retry["camera"], 1.5)
                if cam is not None:
                    got["camera"] = cam
        finally:
            self.call_from_thread(self._apply, got)

    def _apply(self, got):
        """UI thread. Swap in what was found, but never while a command is using the link: keep it for later."""
        self._reconnecting = False
        got = {**self._pending, **got}
        if not got:
            return
        if not self.io_lock.acquire(blocking=False):
            self._pending = got
            return
        self._pending = {}
        try:
            for text in got.get("problems", []):
                self._note(text)
            if got.get("lost") and "link" not in got:
                old = self.link
                self.agent.attach(NoLink(), self.camera)
                old.close()
                self.info["state"] = None
                self._event("warn", "drone went quiet", f"no message for {LOST_AFTER:g} s  ·  flight commands are refused until it is back")
            if "link" in got:
                old = self.link
                self.agent.attach(got["link"], self.camera)
                old.close()
                self.info["state"] = None
                if getattr(got["link"], "no_position", False):
                    self._event("warn", "drone connected", f"PX4  ·  {got['link'].conn}  ·  no GPS position yet: flight commands wait for a 3D fix", quiet=True)
                else:
                    self._event("ok", "drone connected", f"PX4  ·  {got['link'].conn}", quiet=True)
            if "camera" in got:
                self.agent.attach(self.link, got["camera"])
                self._event("ok", "camera API connected", got["camera"].url, quiet=True)
                self._vlm_shown, self._polls = None, 0          # the next poll asks the VLM state at once
                self._vlm_line = self._event("wait", "Moondream2 VLM", "checking…", quiet=True)
        finally:
            self.io_lock.release()
        self._update("#top", self._top_text())
        self._merge_status({})
        self._poll()

    def _note(self, text):
        self._append(Static(text, classes="note"))
        if self.log_file:
            self.log_file.write(ev.Notice(text))

    # A "● label  detail" line: a coloured dot, a bold label, a dim detail (green = ok, yellow = in progress or lost, red = failed).
    DOT = {"ok": ("●", "green"), "wait": ("◌", "yellow"), "warn": ("▲", "yellow"), "fail": ("✗", "bold red")}

    def _status_line(self, state, label, detail=""):
        dot, colour = self.DOT[state]
        return Text.assemble((f"{dot} ", colour), (label, "bold"), (f"  {detail}" if detail else "", "dim"))

    def _event(self, state, label, detail="", quiet=False):
        """Add a status line to the session log and the transcript; returns the widget so that it can be updated in place.
        quiet: the normal start-up lines (loaded, connected) are not drawn: the header already says it, only a problem shows."""
        widget = Static(self._status_line(state, label, detail), classes="note")
        widget.display = not quiet
        self._append(widget)
        if self.log_file:
            self.log_file.write(ev.Notice(f"{label} {detail}".strip()))
        return widget

    # -- status bar
    def _track_event(self, info):
        """Called from the tracker's thread: the camera started or stopped following an object, or lost it."""
        self.call_from_thread(self._show_track, info)

    def _show_track(self, info):
        kind = info.get("kind")
        self._event("ok" if kind in ("started", "stopped") else "warn", "tracking", info.get("text", ""))
        self._merge_status({"tracking": info.get("target") if kind == "started" else None})

    def _progress(self, state):
        """Called from the step's thread on every poll: show live telemetry, at most about twice a second."""
        now = time.monotonic()
        if now - self._last_progress >= 0.5:
            self._last_progress = now
            self.call_from_thread(self._merge_status, {"state": state})
            self.call_from_thread(self._live_detail, state)

    def _tick_working(self):
        view = getattr(self, "_view", None)
        text = view.working_text() if (self.busy and view is not None and view.live and not view.asking) else Text("")
        try:
            self.query_one("#working", Static).update(text)
            self.query_one("#working", Static).display = bool(text.plain)
        except NoMatches:                                  # the screen is going away
            pass

    def _live_detail(self, st):
        """The progress of the step that waits for the vehicle ([37%] on its line); no altitude or flight mode here, the status bar has them."""
        view = getattr(self, "_view", None)
        if view is not None and self.busy and st is not None:
            view.set_progress(getattr(self.executor, "progress", None))

    def _poll(self):
        if not self.busy:
            self.run_worker(self._poll_io, thread=True, exclusive=True, group="poll")

    def _poll_io(self):
        info = {}
        if self.connected and self.io_lock.acquire(blocking=False):      # never read the link while a step is using it
            try:
                info["state"] = self.link.state()
            except Exception:
                info["state"] = None
            finally:
                self.io_lock.release()
        self._polls += 1
        if self.camera is not None and self._polls % 3 == 1:
            t0 = time.monotonic()
            try:
                info["vlm"] = self.camera.health().get("vlm", {}).get("state", "?")
                info["rtt_ms"] = (time.monotonic() - t0) * 1000
                info["zoom"] = self.camera.view().get("zoom")
            except Exception:
                info["vlm"], info["zoom"], info["rtt_ms"] = "camera unreachable", None, None
            info["net"] = netlink.describe(urlparse(self.camera.url).hostname or "", info["rtt_ms"])
        self.call_from_thread(self._merge_status, info)

    def _update(self, widget_id, content):
        """Update a header/status line; a background worker may report just as the screen is going away: ignore that."""
        try:
            self.query_one(widget_id, Static).update(content)
        except NoMatches:
            pass

    VLM_WORDS = {"loading": "loading…", "warming_up": "warming up…"}

    def _show_vlm(self, vlm):
        """The VLM line under the camera line: loading… / warming up… until the model answers, then loaded (once per change)."""
        line = getattr(self, "_vlm_line", None)
        if line is None or vlm == self._vlm_shown or vlm == "camera unreachable":
            return
        self._vlm_shown = vlm
        line.display = vlm not in ("ready", "dry-run") and vlm not in self.VLM_WORDS           # shown only when the VLM is down or odd
        if vlm in ("ready", "dry-run"):
            line.update(self._status_line("ok", "Moondream2 VLM", "loaded" if vlm == "ready" else "dry run"))
            if self.log_file:
                self.log_file.write(ev.Notice("VLM " + ("loaded" if vlm == "ready" else "dry run")))
        elif vlm in self.VLM_WORDS:
            line.update(self._status_line("wait", "Moondream2 VLM", self.VLM_WORDS[vlm]))
        else:
            line.update(self._status_line("warn", "Moondream2 VLM", str(vlm)))

    def _refresh_suggestion(self):
        """The grey hint of the empty prompt: the likely next sentence (Tab takes it; Enter on an empty box never runs it)."""
        box = self.query_one("#prompt", Input)
        if self.busy:
            box.placeholder = ""
            return
        self.suggestion = suggest(self.info.get("state"), self._last_calls, self._last_prompt)
        box.placeholder = self.suggestion if self.suggestion else "tell the drone what to do"

    def on_descendant_blur(self, event):
        """A click outside the prompt must never take the keyboard away: typing always goes to the prompt."""
        if isinstance(event.widget, Input):
            self.call_after_refresh(self._focus_prompt)

    def _focus_prompt(self):
        try:
            box = self.query_one("#prompt", Input)
        except NoMatches:
            return
        if not box.disabled and self.focused is not box:
            box.focus()

    def action_accept_suggestion(self):
        box = self.query_one("#prompt", Input)
        if self.suggestion and not self.busy and not box.value:
            box.value = self.suggestion
            box.cursor_position = len(box.value)

    def _merge_status(self, info):
        self.info.update(info)
        if "state" in info and not self.busy:
            self._refresh_suggestion()
        if "vlm" in info:
            self._show_vlm(info["vlm"])
        self._update("#status", self._status_text())

    def _status_text(self):
        parts, st = [], self.info.get("state")
        if not self.connected:
            parts.append("no drone (looking)" if self.retry.get("drone") else "no drone")
        elif st is None:
            parts.append("telemetry …")
        else:
            volts = "" if math.isnan(st.battery_v) else f" {st.battery_v:.1f} V"
            parts += [status.label(st), f"GPS {GPS_FIX.get(st.gps_fix, st.gps_fix)}, {st.sats} sats",
                      f"battery {st.battery_pct}%{volts}" if st.battery_pct >= 0 else "battery ?"]
        if self.loading:
            parts.append("loading model…")
        if self.camera is None:
            parts.append("no camera (looking)" if self.retry.get("camera") else "no camera")
        else:
            zoom = self.info.get("zoom")
            parts.append(f"zoom x{zoom:g}" if zoom else "zoom ?")
            vlm = self.info.get("vlm", "?")
            if vlm not in ("ready", "dry-run"):                  # nothing to say when it works: only when it is loading, down or unknown
                parts.append(f"VLM {vlm}")
            net, warn = self.info.get("net", ("", False))
            if net:
                parts.append(f"⚠ {net}" if warn else net)
            if self.info.get("tracking"):
                parts.append(f"tracking {self.info['tracking']}")
        return "\n".join(parts)                              # one item per line: mode, GPS, battery, zoom, then what is wrong


def run_tui(agent, log=None, history_path=None, dry_run=False, retry=None, who=None, load_model=None):
    DucaleApp(agent, log, history_path, dry_run, retry, who, load_model).run()
