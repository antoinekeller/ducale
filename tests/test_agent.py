"""The agent's event stream (ducale/agent.py, ducale/events.py): what is yielded, in which order, for each situation,
and the JSON-lines session log. The text a user sees is pinned by tests/test_chat_golden.py."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale import events as ev
from ducale.agent import Agent
from ducale.devices.camera import DryRunCamera
from ducale.errors import CameraError
from ducale.executor import Executor
from ducale.devices.link import DryRunLink, NoLink
from ducale.safety import Limits


class Model:
    def __init__(self, table):
        self.table, self.calls = table, 0

    def translate(self, text):
        self.calls += 1
        if text == "boom":
            raise RuntimeError("LLM endpoint down")
        return self.table[text]


TABLE = {"zoom": "zoom 2", "chain": "takeoff;zoomon the tree", "far": "mv 100 0 0", "ask": "ask zoom", "hello": "no scope",
         "bad": "fly 3", "fly": "takeoff", "two": "zoom 2;zoom 3"}


class BrokenCamera(DryRunCamera):
    def set_zoom(self, level):
        raise CameraError("camera API unreachable")

    zoom_on = set_zoom

    def encode(self, source="full"):                  # the first stage of zoom_on in a plan
        return self.set_zoom(0)


class CtrlCCamera(DryRunCamera):
    def set_zoom(self, level):
        raise KeyboardInterrupt

    zoom_on = set_zoom

    def encode(self, source="full"):                  # the first stage of zoom_on in a plan
        return self.set_zoom(0)


def agent(link=None, camera=None, model=TABLE):
    link = link or DryRunLink(echo=False)
    return Agent(Model(model) if model is not None else None, link, Executor(link, camera or DryRunCamera()), Limits())


def kinds(a, line):
    return [type(e).__name__ for e in a.handle(line)]


class Events(unittest.TestCase):
    def test_a_successful_plan_is_a_prompt_the_model_a_plan_and_a_pair_per_step(self):
        self.assertEqual(kinds(agent(), "chain"),
                         ["Prompt", "ModelOutput", "Plan"] + ["StepStarted", "StepFinished"] * 4)      # take off + the 3 stages of the zoom

    def test_the_events_carry_the_data_a_front_end_needs(self):
        got = list(agent().handle("chain"))
        self.assertEqual((got[0].text, got[1].raw), ("chain", "takeoff;zoomon the tree"))
        self.assertEqual(got[2].steps, ["take off (default altitude)", "grab and encode the current view",
                                        "detect 'the tree' in it", "zoom the camera on 'the tree'"])
        self.assertEqual((got[3].index, got[3].total, got[3].text), (1, 4, "take off (default altitude)"))
        self.assertEqual((got[5].index, got[5].total, got[5].text), (2, 4, "grab and encode the current view"))
        self.assertIn("dry run", got[6].result)

    def test_nothing_runs_when_the_gate_the_model_or_camera_only_mode_says_no(self):
        self.assertEqual(kinds(agent(), "far"), ["Prompt", "ModelOutput", "Unsafe"])
        self.assertEqual(kinds(agent(), "bad"), ["Prompt", "ModelOutput", "Malformed"])
        self.assertEqual(kinds(agent(), "ask"), ["Prompt", "ModelOutput", "NotExecuted"])
        self.assertEqual(list(agent().handle("hello"))[-1].items, [("refuse", "out_of_scope")])
        self.assertEqual(kinds(agent(link=NoLink()), "fly"), ["Prompt", "ModelOutput", "NoVehicle"])
        link = DryRunLink(echo=False)
        list(agent(link=link).handle("far"))
        self.assertEqual(link.sent, [])                 # not one MAVLink message

    def test_no_camera_refuses_the_whole_plan_before_anything_moves(self):
        link = DryRunLink(echo=False)
        a = Agent(Model(TABLE), link, Executor(link, None), Limits())
        self.assertEqual([type(e).__name__ for e in a.handle("chain")], ["Prompt", "ModelOutput", "NoCamera"])
        self.assertEqual(list(a.handle("chain"))[-1].needs, ["zoom_on"])
        self.assertEqual(link.sent, [])                 # the takeoff in front of the zoom did not run either
        self.assertEqual(kinds(Agent(Model(TABLE), link, Executor(link, None), Limits()), "fly"),
                         ["Prompt", "ModelOutput", "Plan", "StepStarted", "StepFinished"])   # flight still works

    def test_a_failing_step_ends_the_plan(self):
        got = list(agent(camera=BrokenCamera()).handle("two"))
        self.assertEqual([type(e).__name__ for e in got], ["Prompt", "ModelOutput", "Plan", "StepStarted", "StepFailed"])
        self.assertEqual((got[-1].index, got[-1].total, got[-1].error), (1, 2, "camera API unreachable"))

    def test_ctrl_c_during_a_step_holds_the_vehicle(self):
        link = DryRunLink(echo=False)
        self.assertEqual(kinds(agent(link=link, camera=CtrlCCamera()), "zoom"),
                         ["Prompt", "ModelOutput", "Plan", "StepStarted", "Interrupted"])
        self.assertIn("sub=LOITER", link.sent[-1])

    def test_a_model_endpoint_failure_is_an_event_not_an_exception(self):
        a = agent(model={"boom": ""})
        got = list(a.handle("boom"))
        self.assertEqual([type(e).__name__ for e in got], ["Prompt", "Problem"])
        self.assertIn("LLM endpoint down", got[-1].message)

    def test_handle_is_lazy_so_a_front_end_sees_each_step_as_it_happens(self):
        m = Model(TABLE)
        link = DryRunLink(echo=False)
        a = Agent(m, link, Executor(link, DryRunCamera()), Limits())
        stream = a.handle("chain")
        self.assertEqual(m.calls, 0)                    # nothing happens until the first event is asked for
        next(stream)
        self.assertEqual(m.calls, 0)
        next(stream), next(stream)
        self.assertEqual(m.calls, 1)
        self.assertEqual(link.sent, [])                 # planned, not started
        for _ in range(3):
            next(stream)                                # StepStarted, then ... the takeoff has run once the result is out
        self.assertTrue(link.sent)

    def test_slash_commands_are_answered_by_the_agent(self):
        a = agent()
        self.assertEqual(kinds(a, "/state"), ["Prompt", "Notice"])
        self.assertEqual(list(a.handle("/nope"))[-1].text, "commands: /quit")
        self.assertEqual(list(agent(model=None).handle("zoom 2"))[-1].text, "--llm none: enter JSON")

    def test_hand_typed_json_skips_the_model(self):
        m = Model(TABLE)
        link = DryRunLink(echo=False)
        a = Agent(m, link, Executor(link, DryRunCamera()), Limits())
        list(a.handle('{"calls":[{"fn":"zoom","args":{"level":2}}]}'))
        self.assertEqual(m.calls, 0)


class ManualMode(unittest.TestCase):
    def test_manual_mode_asks_for_flight_actions_only_and_declines_without_an_answer(self):
        a = agent()
        a.manual = True
        self.assertEqual(kinds(a, "fly"), ["Prompt", "ModelOutput", "Plan", "Confirm", "Declined"])      # no confirm callback: decline
        self.assertEqual(a.link.sent, [])
        self.assertEqual(kinds(a, "zoom"), ["Prompt", "ModelOutput", "Plan", "StepStarted", "StepFinished"])
        a.confirm = lambda: True
        self.assertEqual(kinds(a, "fly"), ["Prompt", "ModelOutput", "Plan", "Confirm", "StepStarted", "StepFinished"])

    def test_auto_mode_never_asks(self):
        a = agent()
        a.confirm = lambda: self.fail("asked in auto mode")
        self.assertEqual(kinds(a, "fly"), ["Prompt", "ModelOutput", "Plan", "StepStarted", "StepFinished"])


class SessionLog(unittest.TestCase):
    def test_every_event_serialises_to_json_with_its_kind_and_a_timestamp(self):
        samples = [ev.Prompt("x"), ev.ModelOutput("zoom 2"), ev.Malformed("bad"), ev.NotExecuted([("clarify", "missing_zoom")]),
                   ev.NoVehicle(["land"]), ev.NoCamera(["zoom"]), ev.Unsafe(["step 1: no"]), ev.Plan(["a", "b"]), ev.StepStarted(1, 2, "a"),
                   ev.StepFinished(1, 2, "ok"), ev.StepFailed(1, 2, "boom"), ev.Interrupted(), ev.ManualTakeover('POSCTL'), ev.Problem("p"), ev.Notice("n"),
                   ev.Confirm(["a"]), ev.Declined()]
        kinds_seen = set()
        for e in samples:
            d = json.loads(json.dumps(e.to_dict()))
            self.assertIn("kind", d)
            self.assertIsInstance(d["t"], float)
            kinds_seen.add(d["kind"])
        self.assertEqual(len(kinds_seen), len(samples))             # one distinct kind per event class

    def test_the_log_is_the_event_stream_one_json_object_per_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            log, a = ev.EventLog(path), agent()
            for line in ("far", "chain"):
                for e in a.handle(line):
                    log.write(e)
            log.close()
            rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        self.assertEqual([r["kind"] for r in rows],
                         ["prompt", "model_output", "unsafe",
                          "prompt", "model_output", "plan"] + ["step_started", "step_finished"] * 4)
        self.assertEqual(rows[0]["text"], "far")
        self.assertIn("not flying", rows[2]["problems"][0])

    def test_every_log_line_has_a_wall_clock_time_even_when_the_event_has_none(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            log = ev.EventLog(path)
            log.write(ev.Plan(steps=["takeoff"]))
            log.close()
            row = json.loads(open(path, encoding="utf-8").read())
        self.assertIsInstance(row["t"], float)

    def test_default_log_is_a_dated_file_and_old_ones_are_pruned(self):
        with tempfile.TemporaryDirectory() as d:
            path = ev.default_log_path(now=1796932300, directory=os.path.join(d, "x"))
            self.assertTrue(path.endswith(".jsonl") and os.path.isdir(os.path.dirname(path)))
            old, new, other = (os.path.join(d, n) for n in ("old.jsonl", "new.jsonl", "keep.txt"))
            for f in (old, new, other):
                open(f, "w").close()
            os.utime(old, (1000, 1000))
            os.utime(other, (1000, 1000))
            self.assertEqual(ev.prune_logs(d, keep_days=30), 1)
            self.assertEqual(sorted(os.listdir(d)), ["keep.txt", "new.jsonl", "x"])

    def test_a_question_step_is_marked_as_an_answer_and_an_action_is_not(self):
        a = agent(model=None)
        done = [e for line in ('{"calls":[{"fn":"query","args":{"what":"battery"}}]}', '{"calls":[{"fn":"zoom","args":{"level":2}}]}')
                for e in a.handle(line) if isinstance(e, ev.StepFinished)]
        self.assertEqual([d.answer for d in done], [True, False])


class PilotTakeover(unittest.TestCase):
    """The pilot flips the RC mode switch while a step waits: nothing more is sent, the rest of the plan is dropped."""

    def test_a_mode_change_to_a_pilot_mode_ends_the_plan_without_a_hold(self):
        link = DryRunLink(echo=False)
        link.s.armed = link.s.airborne = True
        link.s.rel_alt, link.s.alt_amsl, link.s.mode = 5.0, 493.0, "AUTO.LOITER"
        polls = []

        def wait_until(pred, timeout, period=0.2):          # the vehicle never gets there; at the 3rd poll the pilot takes over
            for _ in range(5):
                polls.append(1)
                if len(polls) == 3:
                    link.s.mode = "POSCTL"
                if pred(link.s):
                    return True
            return False
        link.wait_until = wait_until
        link.reposition = lambda *a, **k: link.sent.append("reposition")   # the vehicle does not move
        sent = len(link.sent)
        got = list(Agent(Model({"go": "mv 5 0 0;zoom 2"}), link, Executor(link, DryRunCamera()), Limits()).handle("go"))
        self.assertEqual([type(e).__name__ for e in got][-2:], ["StepStarted", "ManualTakeover"])
        self.assertEqual(got[-1].mode, "POSCTL")
        self.assertEqual(len(link.sent), sent + 1)           # the reposition only: no hold, no second step

    def test_starting_in_a_pilot_mode_is_not_a_takeover(self):
        link = DryRunLink(echo=False)
        modes = iter(["POSCTL", "POSCTL", "AUTO.LOITER", "AUTO.LOITER"])

        def wait_until(pred, timeout, period=0.2):
            for m in modes:
                link.s.mode = m
                if pred(link.s):
                    return True
            return False
        link.wait_until = wait_until
        self.assertFalse(Executor(link).wait(lambda s: s.mode == "AUTO.LOITER", 5, "x"))   # returns None: no exception raised
        self.assertFalse(Executor.pilot_mode("AUTO.LOITER"))
        self.assertFalse(Executor.pilot_mode("POSCTL.ORBIT"))
        self.assertTrue(Executor.pilot_mode("POSCTL"))
        self.assertTrue(Executor.pilot_mode("ALTCTL"))

    def test_takeoff_reads_the_home_altitude_after_arming(self):
        link = DryRunLink(echo=False)
        arm = link.arm

        def arm_and_move_home(on):                           # PX4 resets the home altitude at arm: it moves by 2 m
            arm(on)
            link.s.alt_amsl += 2.0
        link.arm = arm_and_move_home
        Executor(link).run({"fn": "takeoff", "args": {"alt_m": 5.0}})
        self.assertAlmostEqual(link.s.rel_alt, 5.0)          # not 3.0 or 7.0

    def test_no_rc_signal_is_announced_before_a_takeoff(self):
        link = DryRunLink(echo=False)
        link.s.rc_ok = False
        got = list(Agent(Model({"fly": "takeoff"}), link, Executor(link, DryRunCamera()), Limits()).handle("fly"))
        notes = [e.text for e in got if isinstance(e, ev.Notice)]
        self.assertTrue(any("no RC signal" in n for n in notes), notes)
        link.s.rc_ok = True
        got = list(Agent(Model({"fly": "takeoff"}), DryRunLink(echo=False), Executor(link, DryRunCamera()), Limits()).handle("fly"))
        self.assertFalse([e for e in got if isinstance(e, ev.Notice)])


if __name__ == "__main__":
    unittest.main()


class StepProgress(unittest.TestCase):
    """What the TUI shows while a step runs: the tool of the step (StepStarted.fn) and how far along it is (Executor.progress)."""

    def test_a_step_names_its_tool(self):
        link = DryRunLink(echo=False)
        got = [e for e in Agent(Model({"go": "takeoff 5;zoom 2;vlm what is that"}), link, Executor(link, DryRunCamera()), Limits()).handle("go") if isinstance(e, ev.StepStarted)]
        self.assertEqual([e.fn for e in got], ["takeoff", "zoom", "ask_vlm"])

    def test_the_flying_stages_of_a_tool_with_stages_have_their_own_name(self):
        from ducale.agent import STAGE_FN
        self.assertEqual(dict(STAGE_FN), {"orbit around '": "orbit", "get closer to '": "approach"})
        link = DryRunLink(echo=False)
        ag = Agent(Model({"go": "circle the car"}), link, Executor(link, DryRunCamera()), Limits())
        ag._steps([{"fn": "orbit_object", "args": {"target": "the car"}}])
        self.assertEqual(ag._fn_of["orbit around 'the car'"], "orbit")
        self.assertEqual(ag._fn_of["grab and encode the current view"], "orbit_object")

    def test_progress_is_the_share_of_the_gap_that_is_gone(self):
        from ducale.executor import shrinking
        f = shrinking(lambda s: s)                          # the "state" is the remaining distance
        self.assertEqual([f(10.0), f(5.0), f(2.5), f(0.0)], [0.0, 0.5, 0.75, 1.0])

    def test_wait_reports_the_progress_and_ignores_an_unknown_one(self):
        link = DryRunLink(echo=False)
        ex = Executor(link)
        seen = []

        def wait_until(pred, timeout, period=0.2):
            for alt in (0.0, 2.5, 5.0):
                link.s.rel_alt = alt
                done = pred(link.s)
                seen.append(ex.progress)
                if done:
                    return True
            return False
        link.wait_until = wait_until
        ex.wait(lambda s: s.rel_alt >= 5.0, 5, "x", progress=lambda s: s.rel_alt / 5.0)
        self.assertEqual(seen, [0.0, 0.5, 1.0])
        ex.progress = None
        link.wait_until = lambda pred, timeout, period=0.2: pred(link.s)
        ex.wait(lambda s: True, 5, "x", progress=lambda s: float("nan"))
        self.assertIsNone(ex.progress)                       # NaN (no home position, no fix): unknown, not 100 %

    def test_the_progress_of_a_step_is_cleared_when_the_next_one_starts(self):
        link = DryRunLink(echo=False)
        ex = Executor(link, DryRunCamera())
        ex.progress = 0.9
        for e in Agent(Model({"go": "zoom 2;zoom 1"}), link, ex, Limits()).handle("go"):
            if isinstance(e, ev.StepStarted):
                self.assertIsNone(ex.progress)
