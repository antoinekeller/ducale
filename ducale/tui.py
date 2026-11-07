"""The terminal UI: what `ducale` shows on a terminal. A conversation, a prompt, and a live status bar.

Each prompt becomes a turn that shows how ducale understood it (the model's command), the plan with every step's status as
it runs, and the safety verdict, rejection or failure. The turn is built from the same events the plain CLI prints
(ducale/events.py); the agent runs in a worker thread, so the screen stays alive while the drone flies. Esc or Ctrl-C asks
the running step to stop and holds the vehicle; Ctrl-D on an empty line leaves. Needs the `textual` package (`ducale --plain` does not).
"""
import functools
import math
import threading
import time

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Input, Static

from . import events as ev

HELP = ("ask in English or French: \"take off\", \"go forward 10 m\", \"zoom sur les fleurs\", \"what is my battery?\"\n"
        "Esc or Ctrl-C: hold now      up/down: history      /state: telemetry      /hold: hold      /quit or Ctrl-D on an empty line: leave")
GPS_FIX = {0: "no fix", 1: "no fix", 2: "2D", 3: "3D", 4: "3D DGPS", 5: "RTK float", 6: "RTK fixed"}
ICON = {"pending": ("○", "dim"), "running": ("▸", "bold yellow"), "done": ("✓", "green"), "failed": ("✗", "bold red")}


class TurnView(Static):
    """One prompt and everything that followed it, built up event by event."""

    def __init__(self, line):
        super().__init__("")
        self.line, self.t0, self.blocks, self.current, self.plan = line, None, [], None, []
        self.update(self.build())

    # -- event -> state
    def apply(self, e):
        if isinstance(e, ev.Prompt):
            self.t0 = e.t
        elif isinstance(e, ev.ModelOutput):
            self.blocks.append(("understood", e.raw, None if self.t0 is None else (e.t - self.t0) * 1000))
        elif isinstance(e, ev.Plan):
            self.plan = [{"text": t, "status": "pending", "result": "", "trace": []} for t in e.steps]
            self.blocks.append(("plan", self.plan))
        elif isinstance(e, ev.StepStarted):
            self.current = self.plan[e.index - 1]
            self.current["status"] = "running"
        elif isinstance(e, ev.StepFinished):
            self.plan[e.index - 1].update(status="done", result=e.result)
        elif isinstance(e, ev.StepFailed):
            self.plan[e.index - 1].update(status="failed", result=e.error)
            self.blocks.append(("note", "bold red", "stopped: the remaining steps were skipped"))
        elif isinstance(e, ev.Interrupted):
            if self.current is not None and self.current["status"] == "running":
                self.current["status"] = "failed"
            self.blocks.append(("note", "bold yellow", "■ interrupted: holding position"))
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
            self.update(self.build())

    # -- state -> text
    def build(self):
        t = Text()
        t.append("you  ", style="bold cyan")
        t.append(self.line)
        for b in self.blocks:
            t.append("\n")
            kind = b[0]
            if kind == "understood":
                t.append("◇ understood", style="dim")
                if b[2] is not None:
                    t.append(f" · {b[2]:.0f} ms", style="dim")
                t.append("  ")
                t.append(b[1] or "(empty)", style="bold")
            elif kind == "plan":
                t.append("◇ plan  ", style="dim")
                t.append("✓ safety ok", style="green")
                for i, step in enumerate(b[1], 1):
                    icon, style = ICON[step["status"]]
                    t.append(f"\n    {icon} ", style=style)
                    t.append(f"{i}  {step['text']}")
                    head, *rest = step["result"].split("\n") if step["result"] else [""]
                    if head:
                        t.append(f"   {head}", style="red" if step["status"] == "failed" else "green")
                    for extra in rest:
                        t.append(f"\n        {extra.strip()}", style="dim")
                    for line in step["trace"]:
                        t.append(f"\n        ↳ {line}", style="dim")
            elif kind == "verdict":
                t.append("✗ the safety gate rejected the plan", style="bold red")
                for problem in b[1]:
                    t.append(f"\n    - {problem}", style="red")
            else:
                t.append(b[2], style=b[1])
        return t


class DucaleApp(App):
    CSS = """
    Screen { layout: vertical; }
    #top { height: 1; background: $boost; padding: 0 1; }
    #log { height: 1fr; padding: 0 1; }
    TurnView { margin-bottom: 1; }
    #hint { margin-bottom: 1; color: $text-muted; }
    #prompt { margin: 0 1; }
    #status { height: 1; background: $boost; padding: 0 1; }
    """
    BINDINGS = [Binding("escape", "hold", "hold", priority=True), Binding("ctrl+c", "hold", "hold", priority=True, show=False),
                Binding("ctrl+d", "leave", "leave", priority=True)]

    def __init__(self, agent, link, camera, executor, mode, limits, log=None, history_path=None):
        super().__init__()
        self.agent, self.link, self.camera, self.executor, self.log_file = agent, link, camera, executor, log
        self.mode, self.limits, self.history_path = mode, limits, history_path
        self.connected = getattr(link, "connected", True)
        self.busy, self.info, self.io_lock, self._last_progress, self._polls = False, {}, threading.Lock(), 0.0, 0
        self.history = self._load_history()
        self.hist_pos = len(self.history)
        if hasattr(link, "echo"):
            link.echo = False                    # the simulated link prints; the screen shows its messages under the step
        executor.on_progress = self._progress

    # -- layout
    def compose(self) -> ComposeResult:
        yield Static(Text.assemble(("ducale", "bold"), f"  ·  {self.mode}  ·  {self.limits}"), id="top")
        yield VerticalScroll(Static(HELP, id="hint"), id="log")
        yield Input(placeholder="tell the drone what to do", id="prompt")
        yield Static(self._status_text(), id="status")

    def on_mount(self):
        self.query_one("#prompt", Input).focus()
        self.set_interval(1.0, self._poll)
        self._poll()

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
        if not line or self.busy:
            return
        if line in ("/quit", "quit", "exit"):
            self.exit()
            return
        self._remember(line)
        if line == "/help":
            self._append(Static(HELP, classes="note"))
            return
        view = TurnView(line)
        self._append(view)
        self.busy = True
        self.query_one("#prompt", Input).disabled = True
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
        view.add_trace(trace)
        view.apply(e)
        if self.log_file:
            self.log_file.write(e)
        self.call_after_refresh(self.query_one("#log", VerticalScroll).scroll_end, animate=False)

    def _done(self):
        self.busy = False
        box = self.query_one("#prompt", Input)
        box.disabled = False
        box.focus()
        self._poll()

    # -- hold
    def action_hold(self):
        if self.busy:
            self.executor.stop()                 # the waiting step raises StopRequested; the agent holds the vehicle
            self._append(Static("hold requested…", classes="note"))
        else:
            view = TurnView("/hold")
            self._append(view)
            self.busy = True
            self.query_one("#prompt", Input).disabled = True
            self.run_worker(functools.partial(self._work, "/hold", view), thread=True)

    # -- leave
    def action_leave(self):
        """Like a shell: Ctrl-D leaves on an empty line, deletes to the right otherwise (the input box's own Ctrl-D),
        and does not leave while a command is running (Esc holds first)."""
        box = self.query_one("#prompt", Input)
        if self.busy:
            self._append(Static("a command is running: press Esc to hold first, then Ctrl-D", classes="note"))
        elif box.value:
            box.action_delete_right()
        else:
            self.exit()

    # -- status bar
    def _progress(self, state):
        """Called from the step's thread on every poll: show live telemetry, at most about twice a second."""
        now = time.monotonic()
        if now - self._last_progress >= 0.5:
            self._last_progress = now
            self.call_from_thread(self._merge_status, {"state": state})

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
            try:
                info["vlm"] = self.camera.health().get("vlm", {}).get("state", "?")
                info["zoom"] = self.camera.view().get("zoom")
            except Exception:
                info["vlm"], info["zoom"] = "camera unreachable", None
        self.call_from_thread(self._merge_status, info)

    def _merge_status(self, info):
        self.info.update(info)
        self.query_one("#status", Static).update(self._status_text())

    def _status_text(self):
        parts, st = [], self.info.get("state")
        if not self.connected:
            parts.append("no drone")
        elif st is None:
            parts.append("telemetry …")
        else:
            volts = "" if math.isnan(st.battery_v) else f" {st.battery_v:.1f} V"
            parts += [f"battery {st.battery_pct}%{volts}" if st.battery_pct >= 0 else "battery ?",
                      f"GPS {GPS_FIX.get(st.gps_fix, st.gps_fix)}, {st.sats} sats", f"alt {st.rel_alt:.1f} m",
                      f"hdg {st.heading:.0f}°", ("ARMED " if st.armed else "") + st.mode]
        if self.camera is None:
            parts.append("no camera")
        else:
            zoom = self.info.get("zoom")
            parts += [f"zoom x{zoom:g}" if zoom else "zoom ?", f"VLM {self.info.get('vlm', '?')}"]
        return " │ ".join(parts)


def run_tui(agent, link, camera, executor, mode, limits, log=None, history_path=None):
    DucaleApp(agent, link, camera, executor, mode, limits, log, history_path).run()
