"""The terminal UI (ducale/tui/app.py), driven headlessly with Textual's test pilot: prompts typed, results shown, Esc holds,
history, the status bar. Skipped when `textual` is not installed (the plain CLI and the agent are tested elsewhere)."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

try:
    from textual.widgets import Input, Static
    from ducale.tui.app import DucaleApp
    from ducale.tui.turn import AUTO_GOLD, TurnView
except ImportError:                      # pragma: no cover
    DucaleApp = None

from ducale.agent import Agent
from ducale.devices.camera import DryRunCamera
from ducale.events import EventLog
from ducale.executor import Executor
from ducale.devices.link import DryRunLink, NoLink
from ducale.safety import Limits

TABLE = {"zoom": "zoom 2", "flowers": "zoomon the flowers", "far": "mv 100 0 0", "take off": "takeoff 10",
         "chain": "takeoff;zoomon the tree", "ask": "ask zoom", "up": "takeoff", "hello": "no scope"}


class Model:
    def translate(self, text):
        return TABLE[text]


class SlowLink(DryRunLink):
    """The takeoff never completes, so the executor waits; polling is slow enough for a key press to land."""

    def takeoff(self, amsl):
        self._log("COMMAND_LONG MAV_CMD_NAV_TAKEOFF (never arrives)")

    def wait_until(self, pred, timeout, period=0.2):
        end = time.time() + min(timeout, 20)        # (takeoff also makes a short 0.6 s wait of its own for the home altitude: it must not take 20 s)
        while time.time() < end:
            if pred(self.s):
                return True
            time.sleep(0.05)
        return False


def make_app(link=None, camera="dry", history=None, log=None):
    link = link or DryRunLink()
    cam = DryRunCamera() if camera == "dry" else camera
    ex = Executor(link, cam)
    agent = Agent(Model(), link, ex, Limits())
    return DucaleApp(agent, log, history, dry_run=True), link


async def submit(app, pilot, text):
    app.query_one(Input).value = text
    await pilot.press("enter")
    await settle(app, pilot)


async def settle(app, pilot, seconds=10):
    end = time.time() + seconds
    while time.time() < end:
        await pilot.pause(0.05)
        if not app.busy:
            return
    raise AssertionError("the command did not finish")


@unittest.skipIf(DucaleApp is None, "textual not installed")
class Tui(unittest.IsolatedAsyncioTestCase):
    async def test_a_prompt_shows_how_it_was_understood_the_plan_and_the_result(self):
        app, link = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await submit(app, pilot, "flowers")
            text = app.transcript()
        self.assertIn("❯ flowers", text)
        self.assertNotIn("understood", text)                       # the working is shown while it runs, not left behind
        self.assertNotIn("safety ok", text)
        self.assertNotIn("◇ plan", text)
        for line in ("Grab and encode the current view", "Detect 'the flowers' in it", "Zoom the camera on 'the flowers'"):
            self.assertIn(f"\n\n● {line}\n\n", text)               # one plain sentence per step, a blank line between them
        self.assertNotIn("✓", text)
        self.assertRegex(text, r"\n\n✻ Done in \d+s · \d?\d:\d\d [AP]M$")

    async def test_the_running_turn_is_the_result_sentences_then_the_running_step_then_next(self):
        from ducale import events as ev
        from ducale.tui.turn import TurnView
        app, _ = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            v = TurnView("take off, orbit the car, describe the scene")
            app._append(v)
            v.start()
            v.apply(ev.ModelOutput(raw="takeoff;circle the car;vlm describe the scene"))
            v.apply(ev.Plan(steps=["take off to 5 m", "orbit around 'the car'", "vlm query: describe the scene"]))
            live = v.build().plain
            self.assertRegex(live, r"^❯ take off, orbit the car, describe the scene\s*\n  ⎿ understood")      # right under the prompt, no blank line between
            self.assertIn(": takeoff;circle the car;vlm describe the scene", live)
            self.assertNotIn("safety check", live)
            self.assertIn("\n  ⎿  Next steps:\n       ○ Take off to 5 m\n       ○ Orbit around 'the car'\n       ○ Vlm query: describe the scene", live)   # nothing runs yet
            v.apply(ev.StepStarted(index=1, total=3, text="take off to 5 m", fn="takeoff"))
            v.frame = 0
            live = v.build().plain
            self.assertRegex(live, r"\n● Taking off to 5 m… · \d+s")                         # the ● at the start of the line, and how long the step has run
            self.assertIn("\n  ⎿  Next steps:\n       ○ Orbit around 'the car'\n       ○ Vlm query: describe the scene", live)     # the running step is not in the list any more
            self.assertNotIn("%", live)                                              # no progress known yet
            v.frame = 5
            self.assertIn("\n  Taking off to 5 m…", v.build().plain)                         # the other half of the blink: no disk
            v.set_progress(0.37)
            v.frame = 0
            self.assertIn("\n● Taking off to 5 m… [37%] · ", v.build().plain)
            self.assertIn("Ducaling…", v.working_text().plain)                       # the line above the prompt stays the same
            v.apply(ev.StepFinished(index=1, total=3, result="at 5.0 m"))
            v.apply(ev.StepStarted(index=2, total=3, text="orbit around 'the car'", fn="orbit"))
            live = v.build().plain
            self.assertRegex(live, r"\n● I took off and climbed to 5\.0 m\n\n● Orbiting around the car… · ")   # the same ●, now solid, with the result; the running step under it
            self.assertNotIn("Taking off", live)
            self.assertNotIn("%", live)                                              # the progress of the step before is gone
            v.set_progress(0.62)
            self.assertIn("● Orbiting around the car… [62%]", v.build().plain)
            v.apply(ev.StepFinished(index=2, total=3, result="orbited"))
            v.apply(ev.StepStarted(index=3, total=3, text="vlm query: describe the scene", fn="ask_vlm"))
            live = v.build().plain
            self.assertIn("Asking the VLM: describe the scene…", live)
            self.assertNotIn("Next steps:", live)                                          # nothing left to come
            v.apply(ev.StepFinished(index=3, total=3, result="A room.", answer=True))
            v.finish()
            done = v.build().plain
            self.assertNotIn("understood", done)                                     # gone when everything is done
            self.assertNotIn("Next steps:", done)

    async def test_a_tool_with_stages_lists_its_stage_lines(self):
        from ducale import events as ev
        from ducale.tui.turn import TurnView
        app, _ = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            v = TurnView("zoom on the man")
            app._append(v)
            v.start()
            v.apply(ev.Plan(steps=["find the man", "zoom on it"]))
            v.apply(ev.StepStarted(index=1, total=2, text="find the man", fn="zoom_on"))
            v.frame = 0
            self.assertIn("\n● Finding the man…", v.build().plain)
            v.apply(ev.StepFinished(index=1, total=2, result="found"))
            self.assertNotIn("find the man", v.build().plain)                         # a stage that says nothing leaves nothing behind

    async def test_each_result_appears_as_soon_as_its_step_is_done_while_the_turn_runs(self):
        from ducale import events as ev
        from ducale.tui.turn import TurnView
        app, _ = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            v = TurnView("zoom x2 then describe the scene")
            app._append(v)
            v.start()
            v.apply(ev.Plan(steps=["zoom camera to x2", "vlm query: describe the scene"]))
            v.apply(ev.StepStarted(index=1, total=2, text="zoom camera to x2"))
            v.apply(ev.StepFinished(index=1, total=2, result="zoom x2"))
            v.apply(ev.StepStarted(index=2, total=2, text="vlm query: describe the scene"))
            live = v.build().plain
            self.assertIn("\n\n● I zoomed the camera to x2\n", live)                 # shown now, the second step is still running
            self.assertIn("● Asking the VLM: describe the scene…", live)               # the line for what runs
            self.assertNotIn("Done", live)
            v.apply(ev.StepFinished(index=2, total=2, result="A room.\ntiming", answer=True))
            v.finish()
            done = v.build().plain
        self.assertTrue(done.startswith("❯ zoom x2 then describe the scene\n\n● I zoomed the camera to x2\n\n● A room.\n\n✻ Done in"))

    async def test_the_prompt_sits_on_a_grey_band_as_wide_as_the_window_while_running_and_done(self):
        from ducale.tui.turn import TurnView
        app, _ = make_app()
        async with app.run_test(size=(60, 30)) as pilot:
            v = TurnView("a prompt that is long enough to wrap onto a second line inside the grey band, see")
            app._append(v)
            v.start()
            await pilot.pause(0.3)
            for state in ("running", "done"):
                if state == "done":
                    v.finish()
                t = v.build()
                first = t.plain.rstrip("\n").split("\n\n")[0].split("\n")
                self.assertGreaterEqual(len(first), 2)                                    # wrapped inside the band
                self.assertTrue(all(len(l) == v.size.width for l in first), (state, [len(l) for l in first], v.size.width))
                self.assertTrue(all("#373737" in str(sp.style) for sp in t.spans[:2 * len(first)]))
            self.assertTrue(t.plain.startswith("❯ a prompt"))

    async def test_a_long_answer_wraps_under_its_text_not_under_the_dot(self):
        from ducale.tui.turn import TurnView
        app, _ = make_app()
        async with app.run_test(size=(40, 30)) as pilot:
            v = TurnView("describe")
            app._append(v)
            await pilot.pause(0.2)
            text = str(v._bullet("one two three four five six seven eight nine ten eleven twelve"))
        lines = text.split("\n")
        self.assertTrue(lines[0].startswith("● one"))
        self.assertTrue(all(l.startswith("  ") for l in lines[1:]) and len(lines) > 1)
        self.assertTrue(all(len(l) <= 40 for l in lines))

    def test_finished_steps_read_as_plain_sentences_like_a_chat(self):
        from ducale.tui.narration import say
        for step, want in (({"text": "zoom camera to x3", "result": "zoom x3"}, "I zoomed the camera to x3"),
                           ({"text": "look up", "result": "looking up (zoom x3, the same)"}, "I moved the camera view up"),
                           ({"text": "zoom on", "result": "zoomed on 'videoprojector' (zoom x6.000)"}, "I zoomed on the videoprojector (x6)"),
                           ({"text": "detect", "result": "found 1 'videoprojector'"}, "I found 1 videoprojector in the view"),
                           ({"text": "grab and encode the current view", "result": "encoded in 1.4 s"}, ""),      # a working stage says nothing
                           ({"text": "vlm query: x", "result": "A room.\nencode 1.4 s", "answer": True}, "A room."),
                           ({"text": "take off to 10 m", "result": "at 10.0 m"}, "I took off and climbed to 10.0 m"),
                           ({"text": "rotate", "result": "heading 90 deg (E)"}, "I turned: I now face 90° (E)"),
                           ({"text": "read the battery", "result": "battery 87%, 15.9 V", "answer": True}, "The battery is at 87% (15.9 V)"),
                           ({"text": "read the altitude", "result": "12.3 m above home (502.3 m AMSL)", "answer": True}, "I am flying 12.3 m above home"),
                           ({"text": "read the heading", "result": "90 deg (E)", "answer": True}, "I am facing 90° (E)"),
                           ({"text": "land", "result": "landed"}, "I landed"),
                           ({"text": "orbit", "result": "orbited 47.397800, 8.545700: 1 lap in 38 s (radius 20 m); holding position"}, "I flew 1 lap around 47.397800, 8.545700 in 38 s and I am holding position"),
                           ({"text": "move backwards 50 m", "result": "moved backwards 50 m"}, "I moved backwards 50 m"),
                           ({"text": "move left 10 m", "result": "moved left 10 m"}, "I moved left 10 m"),
                           ({"text": "go to", "result": "flew to 47.397800, 8.545700 at 20 m"}, "I flew to 47.397800, 8.545700 at 20 m"),
                           ({"text": "alt", "result": "altitude changed to 12 m"}, "I changed the altitude to 12 m"),
                           ({"text": "rotate 90", "result": "heading 90"}, "Heading 90")):
            self.assertEqual(say(step), want, step)

    def test_durations_read_like_3s_1m_05s_1h_02m(self):
        from ducale.tui.narration import duration
        self.assertEqual([duration(x) for x in (0, 3.9, 59, 60, 65, 190, 3600, 3725)], ["0s", "3s", "59s", "1m 00s", "1m 05s", "3m 10s", "1h 00m", "1h 02m"])

    async def test_a_question_ends_with_the_answer_in_plain_text_and_a_grey_done_line(self):
        from ducale import events as ev
        from ducale.tui.turn import TurnView
        app, _ = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            v = TurnView("can you see a chair")
            app._append(v)
            v.start()
            v.apply(ev.Prompt("can you see a chair"))
            v.apply(ev.ModelOutput(raw="vlm can you see the chair"))
            v.apply(ev.Plan(steps=["vlm query: can you see the chair"]))
            v.apply(ev.StepStarted(index=1, total=1, text="vlm query: can you see the chair"))
            v.apply(ev.StepFinished(index=1, total=1, result="Yes, the chair legs are visible.\nencode 1.4 s · query 0.4 s · total 1.9 s", answer=True))
            v.finish()
            text = v.build().plain
        lines = text.split("\n")
        self.assertEqual(lines[:3], ["❯ can you see a chair", "", "● Yes, the chair legs are visible."])      # a blank line after the prompt
        self.assertEqual(lines[3], "")                                                                      # and before Done
        self.assertRegex(lines[4], r"^✻ Done in \d+s · \d?\d:\d\d [AP]M$")
        self.assertEqual(len(lines), 5)                                      # no understood, no plan, no repeated question, no timings

    async def test_a_chain_shows_every_step_and_the_simulated_mavlink_under_its_step(self):
        app, link = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await submit(app, pilot, "chain")
            text = app.transcript()
        self.assertIn("I took off and climbed to 2.5 m", text)
        self.assertIn("Grab and encode the current view", text)
        self.assertIn("Zoom the camera on 'the tree'", text)
        self.assertNotIn("↳", text)                                            # the link's messages are working, not a result

    async def test_rejections_are_explained_and_nothing_is_sent(self):
        app, link = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await submit(app, pilot, "far")
            await submit(app, pilot, "ask")
            await submit(app, pilot, "hello")
            text = app.transcript()
        self.assertIn("the safety gate rejected the plan", text)
        self.assertIn("not flying", text)
        self.assertIn("nothing done: clarify (missing_zoom)", text)
        self.assertIn("nothing done: refuse (out_of_scope)", text)
        self.assertEqual(link.sent, [])

    async def test_no_drone_and_no_camera_are_said_plainly(self):
        app, _ = make_app(link=NoLink())
        async with app.run_test(size=(110, 40)) as pilot:
            await submit(app, pilot, "take off")
            self.assertIn("no drone connected", app.transcript())
            self.assertRegex(app.transcript(), r"\n  ⎿ understood in \d+ ms: takeoff \d+\n")        # a refused turn keeps what the model made of the sentence
        app2, _ = make_app(camera=None)
        async with app2.run_test(size=(110, 40)) as pilot:
            await submit(app2, pilot, "zoom")
            self.assertIn("no camera", app2.transcript())

    async def test_the_input_stays_usable_while_a_command_runs(self):
        """Like Claude Code: the user can type the next thing while the drone is still doing the last one."""
        app, link = make_app(link=SlowLink())
        async with app.run_test(size=(110, 40)) as pilot:
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.3)
            box = app.query_one(Input)
            self.assertTrue(app.busy)
            self.assertFalse(box.disabled)
            self.assertEqual(box.placeholder, "")
            await pilot.press("escape")
            await settle(app, pilot)
            self.assertFalse(app.query_one(Input).disabled)
            self.assertEqual(app.query_one(Input).placeholder, "tell the drone what to do")

    async def test_the_prompt_suggests_the_next_command_and_tab_takes_it(self):
        app, link = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            app._merge_status({"state": link.state()})
            box = app.query_one(Input)
            self.assertEqual(app.suggestion, "take off 5m")
            self.assertEqual("take off 5m", box.placeholder)
            await pilot.press("enter")                         # an empty box never runs the suggestion
            await pilot.pause(0.1)
            self.assertFalse(app.busy)
            self.assertEqual(len(app.query("TurnView")), 0)
            await pilot.press("tab")
            self.assertEqual(box.value, "take off 5m")
            self.assertEqual(box.cursor_position, len("take off 5m"))

    async def test_a_click_outside_the_prompt_keeps_the_keyboard_on_the_prompt(self):
        app, link = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.click("#log")
            await pilot.pause(0.2)
            self.assertIs(app.focused, app.query_one(Input))
            await pilot.press("h", "i")
            self.assertEqual(app.query_one(Input).value, "hi")

    async def test_the_suggestion_is_hidden_while_a_command_runs(self):
        app, link = make_app(link=SlowLink())
        async with app.run_test(size=(110, 40)) as pilot:
            app._merge_status({"state": link.state()})
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.3)
            self.assertTrue(app.busy)
            self.assertEqual(app.query_one(Input).placeholder, "")
            await pilot.press("tab")                            # nothing to take while busy
            self.assertEqual(app.query_one(Input).value, "")

    async def test_a_line_typed_while_a_command_runs_waits_and_then_runs(self):
        app, link = make_app()
        handled, gate = [], threading.Event()

        def handle(line):
            handled.append(line)
            if len(handled) == 1:
                gate.wait(5)
            return iter(())
        app.agent.handle = handle
        async with app.run_test(size=(110, 40)) as pilot:
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.3)
            self.assertTrue(app.busy)
            app.query_one(Input).value = "land"
            await pilot.press("enter")
            await pilot.pause(0.2)
            self.assertEqual(app._queue, ["land"])
            self.assertEqual(handled, ["take off"])                              # not started yet
            self.assertIn("queued", self._notes(app))
            self.assertEqual(app.query_one(Input).value, "")                     # the box is free for the next one
            gate.set()
            await settle(app, pilot)
            self.assertEqual(handled, ["take off", "land"])                      # in order
            self.assertEqual(app._queue, [])
            self.assertFalse(app.busy)

    async def test_several_queued_lines_run_in_the_order_typed(self):
        app, link = make_app()
        handled, gate = [], threading.Event()

        def handle(line):
            handled.append(line)
            if len(handled) == 1:
                gate.wait(5)
            return iter(())
        app.agent.handle = handle
        async with app.run_test(size=(110, 40)) as pilot:
            for line in ("take off", "go forward 5 m", "zoom 2"):
                app.query_one(Input).value = line
                await pilot.press("enter")
                await pilot.pause(0.25)
            self.assertEqual(app._queue, ["go forward 5 m", "zoom 2"])
            gate.set()
            await settle(app, pilot)
            self.assertEqual(handled, ["take off", "go forward 5 m", "zoom 2"])

    async def test_escape_holds_and_drops_what_was_typed_ahead(self):
        """A hold means stop: a queued command must not start right after it."""
        app, link = make_app(link=SlowLink())
        async with app.run_test(size=(110, 40)) as pilot:
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.4)
            app.query_one(Input).value = "land"
            await pilot.press("enter")
            await pilot.pause(0.2)
            self.assertEqual(app._queue, ["land"])
            await pilot.press("escape")
            await settle(app, pilot)
            self.assertEqual(app._queue, [])
            self.assertIn("1 queued command dropped", self._notes(app))
            self.assertEqual(len(list(app.query(TurnView))), 1)                   # "land" never became a turn

    async def test_help_answers_at_once_even_while_a_command_runs(self):
        app, link = make_app(link=SlowLink())
        async with app.run_test(size=(110, 40)) as pilot:
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.3)
            app.query_one(Input).value = "/help"
            await pilot.press("enter")
            await pilot.pause(0.2)
            self.assertEqual(app._queue, [])
            self.assertTrue(app.busy)
            await pilot.press("escape")
            await settle(app, pilot)

    async def test_escape_stops_a_step_that_is_waiting_and_holds_the_vehicle(self):
        app, link = make_app(link=SlowLink())
        async with app.run_test(size=(110, 40)) as pilot:
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.4)
            self.assertTrue(app.busy)
            await pilot.press("escape")
            notes = [w for w in app.query(".note") if "hold requested" in str(getattr(w, "content", getattr(w, "renderable", "")))]
            await settle(app, pilot)
            text = app.transcript()
        self.assertIn("interrupted: holding position", text)
        self.assertIn("✗ take off", text)
        self.assertIn("✻ Stopped in", text)
        self.assertIn("sub=LOITER", link.sent[-1])
        self.assertTrue(notes, "no 'hold requested' note was shown")

    async def test_escape_when_idle_does_nothing(self):
        app, link = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.press("escape")
            await pilot.pause(0.2)
            self.assertFalse(app.busy)
        self.assertEqual(link.sent, [])

    async def test_a_stale_hold_does_not_cancel_the_next_command(self):
        app, link = make_app()
        app.executor.stop()                                  # as if Esc had been pressed during a camera call
        async with app.run_test(size=(110, 40)) as pilot:
            await submit(app, pilot, "up")
            self.assertIn("I took off", app.transcript())

    async def test_up_and_down_walk_through_the_history_and_it_is_saved(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "history")
            with open(path, "w") as f:
                f.write("older one\n")
            app, _ = make_app(history=path)
            async with app.run_test(size=(110, 40)) as pilot:
                await submit(app, pilot, "zoom")
                await submit(app, pilot, "hello")
                box = app.query_one(Input)
                await pilot.press("up")
                self.assertEqual(box.value, "hello")
                await pilot.press("up")
                self.assertEqual(box.value, "zoom")
                await pilot.press("up")
                self.assertEqual(box.value, "older one")
                await pilot.press("down")
                self.assertEqual(box.value, "zoom")
                await pilot.press("down", "down")
                self.assertEqual(box.value, "")
            with open(path) as f:
                self.assertEqual(f.read().split("\n")[:3], ["older one", "zoom", "hello"])

    async def test_the_status_bar_shows_telemetry_zoom_and_the_vlm(self):
        app, link = make_app()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.5)
            bar = str(app.query_one("#status", Static).render())
        self.assertEqual(bar.split("\n"), ["Ready to fly", "GPS 3D, 12 sats", "battery 100% 16.2 V", "zoom x1"])        # no altitude
        self.assertNotIn("alt ", bar)
        self.assertNotIn("hdg", bar)                                             # the heading and a working VLM are not shown
        self.assertNotIn("VLM", bar)

    async def test_the_status_bar_shows_the_network_quality_and_warns_when_it_is_bad(self):
        app, link = make_app()
        with mock.patch("ducale.tui.netlink.describe", return_value=("Wi-Fi -80 dBm 54 Mb/s 12 ms", True)):
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause(0.5)
                bar = str(app.query_one("#status", Static).render())
        self.assertIn("⚠ Wi-Fi -80 dBm 54 Mb/s 12 ms", bar)
        app, link = make_app()
        with mock.patch("ducale.tui.netlink.describe", return_value=("Wi-Fi -50 dBm 433 Mb/s 9 ms", False)):
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause(0.5)
                bar = str(app.query_one("#status", Static).render())
        self.assertIn("Wi-Fi -50 dBm 433 Mb/s 9 ms", bar)
        self.assertNotIn("⚠", bar)

    async def test_the_status_bar_follows_the_vehicle_during_a_command(self):
        app, link = make_app()
        async with app.run_test(size=(120, 40)) as pilot:
            await submit(app, pilot, "take off")
            await pilot.pause(1.2)
            bar = str(app.query_one("#status", Static).render())
        self.assertNotIn("Ready to fly", bar)

    async def test_the_session_log_gets_the_same_events(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            log = EventLog(path)
            app, _ = make_app(log=log)
            async with app.run_test(size=(110, 40)) as pilot:
                await submit(app, pilot, "flowers")
            log.close()
            with open(path) as f:
                kinds = [json.loads(l)["kind"] for l in f]
        self.assertEqual(kinds, ["prompt", "model_output", "plan"] + ["step_started", "step_finished"] * 3)

    async def test_ctrl_d_leaves_on_an_empty_line_like_a_shell(self):
        app, _ = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.press("ctrl+d")
            await pilot.pause(0.3)
        self.assertFalse(app.is_running)

    async def test_ctrl_d_with_text_typed_deletes_to_the_right_and_does_not_leave(self):
        app, _ = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            box = app.query_one(Input)
            box.value = "abc"
            box.cursor_position = 1
            await pilot.press("ctrl+d")
            await pilot.pause(0.2)
            self.assertEqual(box.value, "ac")
            self.assertTrue(app.is_running)

    async def test_ctrl_d_does_not_leave_while_a_command_is_running(self):
        app, link = make_app(link=SlowLink())
        async with app.run_test(size=(110, 40)) as pilot:
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.3)
            self.assertTrue(app.busy)
            await pilot.press("ctrl+d")
            await pilot.pause(0.2)
            self.assertTrue(app.is_running and app.busy)
            await pilot.press("escape")
            await settle(app, pilot)
            await pilot.press("ctrl+d")
            await pilot.pause(0.3)
        self.assertFalse(app.is_running)

    def _notes(self, app):
        return " | ".join(str(w.render()) for w in app.query(".note"))

    def _reconnecting_app(self, link, camera=None):
        ex = Executor(link, camera)
        agent = Agent(Model(), link, ex, Limits())
        retry = {"drone": ["x"], "camera": ["http://x"], "seconds": 0.1, "every": 0.2}
        return DucaleApp(agent, None, None, retry=retry), agent

    async def test_a_drone_started_after_ducale_is_found(self):
        app, agent = self._reconnecting_app(NoLink())
        fake = DryRunLink()
        fake.conn = "udpin:test"
        with mock.patch("ducale.devices.connect.find_drone", return_value=(fake, {})), \
                mock.patch("ducale.devices.connect.find_camera", return_value=None):
            async with app.run_test(size=(110, 40)) as pilot:
                await pilot.pause(1.0)
                self.assertIs(agent.link, fake)
                self.assertIn("drone connected", self._notes(app))
                self.assertIn("udpin:test", str(app.query_one("#top", Static).render()))

    async def test_a_camera_started_after_ducale_is_found(self):
        app, agent = self._reconnecting_app(DryRunLink())
        class Found(DryRunCamera):
            url = "http://found:1"
        cam = Found()
        with mock.patch("ducale.devices.connect.find_camera", return_value=cam), mock.patch("ducale.devices.connect.find_drone", return_value=(None, {})):
            async with app.run_test(size=(110, 40)) as pilot:
                await pilot.pause(1.0)
                self.assertIs(agent.ex.camera, cam)
                self.assertIn("camera API connected", self._notes(app))

    async def test_the_vlm_line_goes_from_loading_to_loaded(self):
        app, agent = self._reconnecting_app(DryRunLink())
        class Found(DryRunCamera):
            url = "http://found:1"
            state = "loading"
            def health(self):
                return {"vlm": {"state": self.state}, "ok": True}
        cam = Found()
        with mock.patch("ducale.devices.connect.find_camera", return_value=cam), mock.patch("ducale.devices.connect.find_drone", return_value=(None, {})):
            async with app.run_test(size=(110, 40)) as pilot:
                await pilot.pause(1.0)
                self.assertIn("Moondream2 VLM", self._notes(app))
                self.assertFalse(app._vlm_line.display)                          # the start-up lines are not drawn, only problems
                self.assertEqual([w for w in app.query(".note") if w.display], [])
                self.assertIn("loading", self._notes(app))
                self.assertNotIn("loaded", self._notes(app))
                cam.state = "ready"
                await pilot.pause(4.5)
                self.assertIn("Moondream2 VLM  loaded", self._notes(app))

    async def test_a_drone_that_goes_quiet_is_given_up(self):
        link = DryRunLink()
        link.age = lambda: 99
        app, agent = self._reconnecting_app(link)
        app.dry_run = False
        with mock.patch("ducale.devices.connect.find_drone", return_value=(None, {})), mock.patch("ducale.devices.connect.find_camera", return_value=None):
            async with app.run_test(size=(110, 40)) as pilot:
                await pilot.pause(1.0)
                self.assertIsInstance(agent.link, NoLink)
                self.assertIn("went quiet", self._notes(app))

    def test_a_plan_line_becomes_what_is_going_on(self):
        from ducale.tui.narration import ongoing
        for line, want in (("turn 90° right", "Turning 90° right"), ("move backwards 50 m", "Moving backwards 50 m"), ("take off to 5 m", "Taking off to 5 m"),
                           ("zoom camera to x2", "Zooming camera to x2"), ("face 180° (S)", "Facing 180° (S)"), ("go to altitude 12 m", "Going to altitude 12 m"),
                           ("set speed to 5 m/s", "Setting speed to 5 m/s"), ("read the battery", "Reading the battery"), ("hold position", "Holding position"),
                           ("return to launch", "Returning to launch"), ("stop tracking", "Stopping tracking"), ("look up with the camera (same zoom)", "Looking up with the camera (same zoom)"),
                           ("grab and encode the current view", "Grabbing and encoding the current view"), ("detect 'the man' in it", "Detecting 'the man' in it"),
                           ("vlm query: what is that", "Asking the VLM: what is that"), ("search for 'a car', turning right if needed", "Searching for 'a car', turning right if needed"),
                           ("land here", "Landing here"), ("compute where 'the man' is on the ground", "Computing where 'the man' is on the ground")):
            self.assertEqual(ongoing(line), want, line)

    async def test_the_working_and_mode_lines_use_the_colours_of_claude_code(self):
        from ducale.tui.turn import TurnView
        app, _ = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            v = TurnView("x")
            app._append(v)
            v.start()
            v.frame = 0
            t = v.working_text()
            styles = {str(sp.style) for sp in t.spans}
            self.assertIn("#d77757", styles)                                      # the orange of Claude's "Gusting…"
            self.assertIn("#999999", styles)                                      # the grey of its "(12s)"
            seen = set()
            for frame in range(0, 60):                                            # the lighter shimmer sweeps across the word and leaves it
                v.frame = frame
                seen.add(any(str(sp.style) == "#eb9f7f" for sp in v.working_text().spans))
            self.assertEqual(seen, {True, False})
            mode = app._mode_text()
            self.assertEqual([str(sp.style) for sp in mode.spans], ["#ffc107", "#999999"])        # "⏵⏵ auto mode on" in gold, the hints in grey
            self.assertTrue(mode.plain.startswith("⏵⏵ auto mode on (shift+tab to cycle)"))

    async def test_a_running_command_shows_the_pulsing_ducaling_line(self):
        app, _ = make_app(SlowLink())
        async with app.run_test(size=(110, 40)) as pilot:
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.5)
            self.assertTrue(app.busy)
            live = str(app.query_one("#working", Static).render())
            self.assertRegex(live, r"[·✢✳✶✻✽] Ducaling… \(\d+s\)")                 # the pulsing glyph, no token count
            self.assertNotIn("tokens", live)
            self.assertNotIn("Ducaling", app.transcript())                        # it is not in the transcript: it sits above the prompt
            self.assertEqual(app.query_one("#working").region.y + app.query_one("#working").region.height, app.query_one("#promptbox").region.y)
            await pilot.press("escape")
            await settle(app, pilot)
            await pilot.pause(0.4)
            self.assertEqual(str(app.query_one("#working", Static).render()), "")         # gone when the command ended

    async def test_manual_mode_asks_before_a_flight_action_and_runs_it_on_yes(self):
        app, link = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.press("shift+tab")
            self.assertTrue(app.agent.manual)
            self.assertIn("manual mode", str(app.query_one("#mode", Static).render()))
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.5)
            self.assertTrue(app.busy)
            self.assertIn("esc to interrupt", str(app.query_one("#mode", Static).render()))        # shown while a command runs
            self.assertIn("Run this plan?", app.transcript())
            self.assertEqual(link.sent, [])                         # nothing ran yet
            await pilot.press("y")
            await settle(app, pilot)
            self.assertTrue(link.s.airborne)
            self.assertNotIn("Run this plan?", app.transcript())
            await pilot.press("shift+tab")
            idle = str(app.query_one("#mode", Static).render())
            self.assertEqual(idle, "⏵⏵ auto mode on (shift+tab to cycle)")                  # nothing to interrupt
            app.busy = True
            self.assertEqual(str(app._mode_text()), "⏵⏵ auto mode on (shift+tab to cycle) · esc to interrupt")
            app.busy = False
            self.assertEqual(app._mode_text().spans[0].style, AUTO_GOLD)

    async def test_manual_mode_declined_with_n_or_escape_runs_nothing(self):
        for key in ("n", "escape"):
            app, link = make_app()
            async with app.run_test(size=(110, 40)) as pilot:
                await pilot.press("shift+tab")
                app.query_one(Input).value = "take off"
                await pilot.press("enter")
                await pilot.pause(0.5)
                await pilot.press(key)
                await settle(app, pilot)
                self.assertIn("cancelled", app.transcript())
            self.assertFalse(link.s.airborne)
            self.assertEqual(link.sent, [])

    async def test_manual_mode_does_not_ask_for_a_camera_command(self):
        app, _ = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.press("shift+tab")
            await submit(app, pilot, "zoom")
            self.assertNotIn("Run this plan?", app.transcript())
            self.assertIn("zoom", app.transcript())

    async def test_the_window_opens_before_the_model_is_loaded(self):
        import threading
        gate = threading.Event()

        def slow_load():
            gate.wait(10)
            return Model()
        link = DryRunLink()
        agent = Agent(None, link, Executor(link, DryRunCamera()), Limits())
        app = DucaleApp(agent, None, None, dry_run=True, who=(lambda m: "Qwen" if m is None else "Qwen ready", "me"), load_model=slow_load)
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause(0.3)
            self.assertTrue(app.loading)
            self.assertIn("loading model", str(app.query_one("#status", Static).render()))
            self.assertIn("(loading", str(app.query_one("#top", Static).render()))
            app.query_one(Input).value = "take off"
            await pilot.press("enter")
            await pilot.pause(0.2)
            self.assertIn("still loading", " | ".join(str(w.render()) for w in app.query(".note")))
            self.assertFalse(app.busy)
            self.assertEqual(link.sent, [])
            gate.set()
            await pilot.pause(0.6)
            self.assertFalse(app.loading)
            notes = " | ".join(str(w.render()) for w in app.query(".note"))
            self.assertIn("loaded", notes)
            self.assertNotIn("loaded in", notes)                    # no load time: with the model served by the Jetson it only says how long it took to connect
            await submit(app, pilot, "take off")
            self.assertTrue(link.s.airborne)

    async def test_a_model_that_fails_to_load_says_so_and_keeps_the_window(self):
        def boom():
            raise RuntimeError("no GPU memory")
        link = DryRunLink()
        app = DucaleApp(Agent(None, link, Executor(link, None), Limits()), None, None, dry_run=True, load_model=boom)
        async with app.run_test(size=(110, 40)) as pilot:
            for _ in range(100):                                 # importing transformers takes a moment the first time
                await pilot.pause(0.1)
                if not app.loading:
                    break
            self.assertIn("did not load  no GPU memory", " | ".join(str(w.render()) for w in app.query(".note")))
            self.assertTrue(any("did not load" in str(w.render()) and w.display for w in app.query(".note")))      # a problem is drawn
            self.assertTrue(app.is_running)

    async def test_help_and_quit(self):
        app, _ = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await submit(app, pilot, "/help")
            await pilot.pause(0.1)
            await submit(app, pilot, "/quit")
            await pilot.pause(0.2)
        self.assertFalse(app.is_running)


if __name__ == "__main__":
    unittest.main()


class ElsewhereCamera(DryRunCamera):
    """The target is not in the current view: the first detection finds nothing, the one on the whole view finds it."""

    def __init__(self):
        super().__init__()
        self.asked = 0

    def detect(self, target, image_id):
        self.asked += 1
        if self.asked == 1:
            self.last_curl = self.curl("/vlm/detect", {"target": target, "image_id": image_id})
            return {"target": "flowers", "found": 0, "boxes": []}
        return super().detect(target, image_id)


@unittest.skipIf(DucaleApp is None, "textual not installed")
class TuiWholeView(unittest.IsolatedAsyncioTestCase):
    async def test_the_plan_grows_when_the_target_is_not_in_the_current_view(self):
        app, link = make_app(camera=ElsewhereCamera())
        async with app.run_test(size=(120, 40)) as pilot:
            await submit(app, pilot, "flowers")
            text = app.transcript()
        for line in ("Grab and encode the current view", "No 'flowers' in the current view: looking in the whole field of view",
                     "Look in the whole field of view", "Detect 'the flowers' in the whole view", "Zoom the camera on 'the flowers'"):
            self.assertIn(line, text)
        self.assertIn("looking in the whole field of view", text)


@unittest.skipIf(DucaleApp is None, "textual not installed")
class TuiTracking(unittest.IsolatedAsyncioTestCase):
    async def test_the_status_bar_and_the_transcript_show_that_the_camera_follows_something(self):
        import asyncio
        app, link = make_app()
        async with app.run_test(size=(120, 40)) as pilot:
            await asyncio.to_thread(app.executor.track_event, {"kind": "started", "target": "the car", "text": "tracking 'the car' with csrt"})
            await pilot.pause(0.3)
            self.assertIn("tracking the car", str(app.query_one("#status", Static).render()))
            notes = lambda: "\n".join(str(w.render()) for w in app.query(".note"))      # status lines are not part of a turn
            self.assertIn("tracking 'the car' with csrt", notes())
            await asyncio.to_thread(app.executor.track_event, {"kind": "lost", "target": "the car", "text": "lost 'the car' (no match)"})
            await pilot.pause(0.3)
            self.assertNotIn("tracking the car", str(app.query_one("#status", Static).render()))
            self.assertIn("lost 'the car'", notes())


@unittest.skipIf(DucaleApp is None, "textual not installed")
class TuiExamples(unittest.IsolatedAsyncioTestCase):
    async def test_the_running_turn_shows_transient_grey_steps_that_disappear_at_the_end(self):
        from ducale import events as ev
        from ducale.tui.turn import TurnView
        app, _ = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            v = TurnView("take off")
            app._append(v)
            await pilot.pause(0.2)
            self._turn(v, ev, TurnView)

    def _turn(self, v, ev, TurnView):
        v.start()
        v.apply(ev.ModelOutput(raw='{"calls":[]}'))
        v.apply(ev.Plan(steps=["take off to 15 m"]))
        v.apply(ev.StepStarted(index=1, total=1, text="take off to 15 m"))
        v.add_trace(["COMMAND_LONG MAV_CMD_NAV_TAKEOFF"])
        live = v.build().plain
        self.assertNotIn("safety check passed", live)           # the plan being valid says nothing the pilot needs
        for want in ("Taking off to 15 m…",
                     "· sent COMMAND_LONG MAV_CMD_NAV_TAKEOFF"):
            self.assertIn(want, live)
        self.assertNotIn("alt ", live)                          # no altitude or flight mode next to the step: the status bar has them
        self.assertLessEqual(live.count("\n  · "), TurnView.ACTIVITY_LINES + 1)
        v.apply(ev.StepFinished(index=1, total=1, result="at 10.0 m"))
        v.finish()
        done = v.build().plain
        self.assertNotIn("Taking off to 15 m…", done)             # nothing transient is left
        self.assertNotIn("· sent", done)
        self.assertIn("I took off and climbed to 10.0 m", done)          # the persistent result stays, as a sentence

    async def test_the_screen_starts_without_a_hint_and_the_prompt_sits_between_two_rules(self):
        app, _ = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.1)
            self.assertEqual(len(app.query("#log > *")), 0)
            self.assertEqual(str(app.query_one("#chevron", Static).render()).strip(), "❯")
            self.assertEqual(app.query_one("#chevron", Static).styles.color.hex.lower(), "#ffffff")      # the chevron of the prompt is white
            box = app.query_one("#promptbox")
            self.assertEqual(box.styles.border_top[0], "solid")
            self.assertEqual(box.styles.border_bottom[0], "solid")
            self.assertEqual(app.query_one("#prompt", Input).styles.border_top[0], "")
            self.assertEqual(app.query_one("#header").region.y, 1)           # a blank line above the header
            self.assertLess(app.query_one("#status").region.y, 4)            # the vehicle status is in the top-right corner
            self.assertGreater(app.query_one("#status").region.x, app.query_one("#top").region.x + 20)
            self.assertEqual(app.screen.styles.background.ansi, -1)          # the terminal's own background, not Textual's

    async def test_the_header_hint_is_english_examples_and_examples_lists_more_that_all_work(self):
        from ducale.tui.app import EXAMPLES, HELP
        self.assertIn("zoom on the car", HELP)
        self.assertNotIn("fleurs", HELP)
        self.assertIn("/examples", HELP)
        app, _ = make_app()
        async with app.run_test(size=(140, 50)) as pilot:
            await submit(app, pilot, "/examples")
            await pilot.pause(0.1)
            notes = "\n".join(str(w.render()) for w in app.query(".note"))
        self.assertIn("look for the person", notes)
        self.assertIn("orbit around the table", notes)
        self.assertIn("look up", notes)
        for word in ("fly", "telemetry", "camera", "ask", "find", "circle", "chains"):
            self.assertIn(f"  {word} ", EXAMPLES)
        import re
        french = {"sur", "le", "la", "les", "de", "du", "des", "un", "une", "et", "puis", "autour", "vers", "fais", "zoome", "regarde", "cherche", "suis", "quelle", "est"}
        for word in re.findall(r"[a-zà-ÿ']+", EXAMPLES.lower()):
            self.assertNotIn(word, french, word)                                                   # English only
