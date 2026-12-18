"""One turn of the conversation as a widget: the prompt that was typed, then a sentence per step as events arrive, the grey lines
of the step that is running, and the 'Done in 3s' line at the end. The app (tui.py) holds a list of these."""
import os
import re
import textwrap
import time

from rich.text import Text
from textual.widgets import Static

from .. import events as ev
from ..registry import TOOLS
from .narration import DOING, duration, ongoing, say

STAR = "·✢✳✶✻✽✻✶✳✢"          # the glyph of the 'working' line, it grows and shrinks like a pulse (like Claude Code)
BLINK_TICKS = 5                 # ticks (0.1 s) per phase of the blinking ● of a running step
STAR_TICKS = 2                  # ticks (0.1 s) per frame
WORKING = "Ducaling"
# The colours of Claude Code's own spinner line and mode line, read from a screenshot of it (dark theme, 24-bit): the orange of "Gusting…" and its lighter
# shimmer that sweeps across the word, the gold of "auto mode on", the grey of the hints around it.
CLAUDE_ORANGE, CLAUDE_SHIMMER, AUTO_GOLD, HINT_GREY = "#d77757", "#eb9f7f", "#ffc107", "#999999"
SHIMMER_WIDTH = 3                       # letters lit at a time
SHIMMER_TICKS = 2                       # ticks (0.1 s) per letter of the sweep
BULLET = os.environ.get("DUCALE_BULLET") or "●"      # the dot before each answer: Claude Code uses ● on Linux (⏺ on a Mac); DUCALE_BULLET=⏺ to try another


class TurnView(Static):
    """One prompt and everything that followed it, built up event by event."""

    def __init__(self, line):
        super().__init__("")
        self.line, self.t0, self.blocks, self.current, self.plan = line, None, [], None, []
        self.live, self.began, self.frame, self.asking = False, time.monotonic(), 0, False
        self.elapsed, self.ended = None, ""        # set when the turn ends: "Done in 3s · 9:41 PM"
        self.step_began = 0.0
        self.understood = ""                       # "understood in 52 ms: takeoff 5;zoom 2": the model's answer, a grey line while the turn runs (and after it when no plan was made)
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
            self.understood = "understood" + ("" if self.t0 is None else f" in {(e.t - self.t0) * 1000:.0f} ms") + f": {e.raw}"[:100]
        elif isinstance(e, ev.Plan):
            self.plan = [{"text": t, "status": "pending", "result": ""} for t in e.steps]
            self.blocks.append(("plan", self.plan))
        elif isinstance(e, ev.PlanChanged):                    # steps added after the one that just finished: the plan block is the same list
            self.plan[e.index:e.index] = [{"text": t, "status": "pending", "result": ""} for t in e.steps]
        elif isinstance(e, ev.Declined):
            self.blocks.append(("note", "bold yellow", "■ cancelled: nothing was run"))
        elif isinstance(e, ev.StepStarted):
            self.current = self.plan[e.index - 1]
            self.current["status"] = "running"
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
            if self.current is not None and self.current["status"] == "running":
                self.current["status"] = "failed"
            self.blocks.append(("note", "bold yellow", "■ interrupted: holding position"))
        elif isinstance(e, ev.ManualTakeover):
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
            # "understood" is working, not a result: a grey line while it runs, then gone (kept only when nothing ran: see build)
        return parts, stopped

    def build(self):
        """The turn as a chat: what was typed, then one plain sentence per step as soon as it is done (the answer itself for a
        question), a blank line between them; while it runs a few grey lines say what is going on (they vanish), and when it
        has ended a grey 'Done in 3s · 9:41 PM'."""
        t = self._prompt_text()
        t.append("\n")                                       # a blank line after what was typed
        parts, stopped = self._parts()
        if self.understood and (self.live or not self.plan):   # grey, right under what was typed; gone when the turn ends, unless it was refused before any plan (what the model made of it is what you want to read then)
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
