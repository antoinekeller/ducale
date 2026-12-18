"""The tool registry (ducale/registry.py, ducale/tools/): every tool is defined completely and consistently, so a new
tool cannot be added half-way. The checks are generic: they hold for every registered tool, present and future."""
import inspect
import os
import random
import re
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from ducale.language import decode, encode, parse, validate_calls
from ducale.devices.link import DryRunLink
from ducale.registry import CATEGORIES, TOOLS, VERBS, markdown_table, names
from ducale.safety import Limits, check_plan, describe


def example_calls(tool):
    return [(sentence, text, decode(text)["calls"][0]) for sentence, text in tool.examples]


class Registry(unittest.TestCase):
    def test_the_expected_tools_are_registered(self):
        self.assertEqual(list(TOOLS), ["disarm", "takeoff", "land", "rtl", "hover", "move_relative", "goto_gps",
                                       "orbit", "set_altitude", "rotate", "set_speed", "zoom", "look", "zoom_on", "track", "localize", "orbit_object", "closer", "search", "stop_track", "ask_vlm", "query", "clarify",
                                       "refuse"])

    def test_every_tool_is_defined_completely(self):
        for t in TOOLS.values():
            self.assertIn(t.category, CATEGORIES, t.name)
            self.assertTrue(t.summary, t.name)
            self.assertTrue(t.examples, f"{t.name} has no example")
            self.assertTrue(callable(t.describe) and callable(t.check), t.name)
            if t.category == "control":
                self.assertIsNone(t.run, f"{t.name} must never execute")
            else:
                self.assertTrue(callable(t.run), f"{t.name} has no run()")
                params = list(inspect.signature(t.run).parameters)[1:]          # first one is the executor
                self.assertEqual(params, [a.name for a in t.args], f"{t.name}: run() arguments differ from its Args")

    def test_the_vlm_question_is_written_vlm_and_the_old_word_see_is_still_read(self):
        call = {"fn": "ask_vlm", "args": {"question": "what is the man doing"}}
        self.assertEqual(encode([call]), "vlm what is the man doing")
        self.assertEqual(decode("vlm what is the man doing")["calls"], [call])
        self.assertEqual(decode("see what is the man doing")["calls"], [call])       # what the models up to v11 write
        self.assertIs(VERBS["see"], VERBS["vlm"])
        self.assertIn("vlm QUESTION", TOOLS["ask_vlm"].compact.usage)

    def test_verbs_are_unique_and_point_back_to_their_tool(self):
        seen = {}
        for t in TOOLS.values():
            for v in t.compact.verbs:
                self.assertNotIn(v, seen, f"verb {v!r} used by {t.name} and {seen.get(v)}")
                seen[v] = t.name
                self.assertIs(VERBS[v], t)
        self.assertEqual(set(seen), set(VERBS))

    def test_examples_decode_validate_and_encode_back_unchanged(self):
        for t in TOOLS.values():
            for sentence, text, call in example_calls(t):
                self.assertEqual(call["fn"], t.name, f"{sentence!r} -> {text!r}")
                self.assertEqual(validate_calls({"calls": [call]}), [], text)
                self.assertEqual(encode([call]), text, f"{t.name}: the example is not in canonical form")
                self.assertTrue(describe(call), text)

    def test_every_enumerated_argument_value_round_trips(self):
        for t in TOOLS.values():
            for a in t.args:
                if not isinstance(a.spec, list):
                    continue
                base = example_calls(t)[0][2]["args"]
                for value in a.spec:
                    call = {"fn": t.name, "args": {**base, a.name: value}}
                    self.assertEqual(decode(encode([call])), {"calls": [call]}, (t.name, a.name, value))

    def test_random_valid_calls_round_trip(self):
        rng = random.Random(7)

        def value(spec):
            if isinstance(spec, list):
                return rng.choice(spec)
            if spec is str:
                return rng.choice(["the shoes", "the red car", "l'arbre", "a-b"])
            if isinstance(spec, tuple):
                return None if rng.random() < 0.3 else round(rng.uniform(-500, 500), 2)
            return round(rng.uniform(-500, 500), 2)

        for _ in range(500):
            t = rng.choice(list(TOOLS.values()))
            call = {"fn": t.name, "args": {a.name: value(a.spec) for a in t.args}}
            self.assertEqual(validate_calls({"calls": [call]}), [])
            self.assertEqual(decode(encode([call])), {"calls": [call]}, call)

    def test_categories_decide_what_a_call_needs(self):
        for name in names("camera"):
            if TOOLS[name].needs_telemetry:                      # localize: a camera tool that reads the drone's position and attitude
                self.assertTrue(TOOLS[name].needs_vehicle and TOOLS[name].needs_gps and TOOLS[name].needs_camera, name)
            else:
                self.assertFalse(TOOLS[name].needs_vehicle or TOOLS[name].needs_gps, name)
        for name in names("flight"):
            self.assertTrue(TOOLS[name].needs_vehicle and TOOLS[name].needs_gps, name)
        self.assertTrue(TOOLS["query"].needs_vehicle and not TOOLS["query"].needs_gps)

    def test_the_gate_refuses_every_in_flight_tool_on_the_ground(self):
        ground = DryRunLink(echo=False).state()
        for t in TOOLS.values():
            if t.needs_airborne:
                call = example_calls(t)[0][2]
                problems = check_plan([call], ground, Limits())
                self.assertTrue(problems and "not flying" in problems[0], (t.name, problems))

    def test_an_unknown_function_is_refused_not_ignored(self):
        problems = check_plan([{"fn": "self_destruct", "args": {}}], DryRunLink(echo=False).state(), Limits())
        self.assertTrue(problems and "unknown function" in problems[0])

    def test_parse_accepts_compact_and_json_and_reports_problems(self):
        self.assertEqual(parse("zoom 2"), ([{"fn": "zoom", "args": {"level": 2}}], None))
        self.assertEqual(parse('{"calls":[{"fn":"land","args":{}}]}'), ([{"fn": "land", "args": {}}], None))
        self.assertEqual(parse("fly 3"), (None, "model output is malformed (unknown verb 'fly')"))
        self.assertEqual(parse('{"calls": ['), (None, parse('{"calls": [')[1]))
        self.assertTrue(parse('{"calls":[{"fn":"zoom","args":{"level":"x"}}]}')[1].startswith("model output fails the schema"))

    def test_the_docs_table_is_up_to_date(self):
        text = open(os.path.join(ROOT, "docs", "ducale.md"), encoding="utf-8").read()
        block = re.search(r"<!-- tools:begin -->\n(.*?)\n<!-- tools:end -->", text, re.S).group(1)
        self.assertEqual(block, markdown_table(), "docs/ducale.md is out of date: run `python3 scripts/gen_docs.py`")

    def test_the_docs_table_lists_every_tool(self):
        table = markdown_table()
        for t in TOOLS.values():
            self.assertIn(f"`{t.name}`", table)
            self.assertIn(f"`{t.compact.usage}`", table)


if __name__ == "__main__":
    unittest.main()
