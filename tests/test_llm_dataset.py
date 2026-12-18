"""The dataset generator for the drone-command model (models/generate_dataset.py): labels are valid by construction,
the splits do not leak, and the held-out nouns stay out of train."""
import hashlib
import json
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))

import generate_dataset as g
from ducale.commands import decode, encode, validate_calls


class Dataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(0)
        cls.train = g.make_split(rng, 600, "train")
        cls.test = g.make_split(rng, 300, "test", seen={r["prompt"] for r in cls.train})

    def test_every_label_is_valid_and_survives_the_compact_format(self):
        for r in self.train + self.test:
            self.assertEqual(validate_calls(r["label"]), [], r["prompt"])
            self.assertEqual(decode(encode(r["label"]["calls"])), r["label"], r["prompt"])

    def test_looking_left_or_right_is_a_turn_never_a_question_about_a_distance(self):
        import random
        rng = random.Random(3)
        seen = set()
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(60):
                    text, calls = g.gen_look(rng, lang, pool)
                    self.assertEqual([c["fn"] for c in calls], ["rotate"], text)
                    self.assertEqual(calls[0]["args"]["mode"], "relative")
                    seen.add((lang, pool, text))
        self.assertTrue(any(t.startswith("look ") for l, _, t in seen if l == "en"))
        self.assertTrue(any(t.startswith("regarde") for l, _, t in seen if l == "fr"))
        rng = random.Random(1)
        for _ in range(400):
            text, calls = g.gen_look(rng, "en", "train")
            if text in ("look left", "look to the left", "glance left"):
                self.assertEqual(calls[0]["args"]["yaw_deg"], -90, text)
        self.assertTrue(any("look" in r["prompt"] for r in self.train), "no look sentence in train")

    def test_questions_for_the_vlm_are_always_english_and_never_about_the_drone(self):
        import random
        rng = random.Random(11)
        questions = set()
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(300):
                    text, calls = g.gen_see(rng, lang, pool)
                    self.assertEqual([c["fn"] for c in calls], ["ask_vlm"], text)
                    q = calls[0]["args"]["question"]
                    self.assertTrue(q.isascii(), (text, q))                                     # French prompts give English questions
                    self.assertNotRegex(q, r"battery|altitude|gps|my position", text)         # the drone's own state is `query`
                    questions.add(q)
        self.assertGreater(len(questions), 60)
        self.assertIn("describe the scene", questions)
        self.assertTrue(any(q.startswith("how many ") for q in questions))
        self.assertTrue(any(q.startswith("what is the man doing") for q in questions))
        self.assertTrue(any(r["label"]["calls"][0]["fn"] == "ask_vlm" for r in self.train), "no question in train")

    def test_the_question_bank_english_is_copied_and_train_and_test_banks_do_not_overlap(self):
        import random
        train_q = {e[0] for e in g.SEE_BANK_TRAIN}
        test_q = {e[0] for e in g.SEE_BANK_TEST}
        self.assertFalse(train_q & test_q)
        rng = random.Random(2)
        for pool, bank in (("train", g.SEE_BANK_TRAIN), ("test", g.SEE_BANK_TEST)):
            for _ in range(200):
                prompt, question = g._bank_entry(rng, "en", pool)
                self.assertIn(prompt, [e[0] for e in bank])
                self.assertEqual(question, g._canon(prompt))                   # copied, with the question mark dropped
                self.assertNotIn("what's", question)
        self.assertEqual(g._canon("What's the shirt color?"), "What is the shirt color")

    def test_same_seed_same_data(self):
        a = g.make_split(random.Random(7), 50, "train")
        b = g.make_split(random.Random(7), 50, "train")
        self.assertEqual([r["prompt"] for r in a], [r["prompt"] for r in b])

    def test_no_prompt_is_in_both_splits(self):
        self.assertFalse({r["prompt"] for r in self.train} & {r["prompt"] for r in self.test})

    def test_zoom_targets_are_english_and_pass_the_safety_pattern(self):
        import re
        pattern = re.compile(r"^[a-z0-9][a-z0-9 '\-]*$")          # same rule as ducale/safety.py
        targets = [c["args"]["target"] for r in self.train + self.test for c in r["label"]["calls"] if c["fn"] == "zoom_on"]
        self.assertGreater(len(targets), 20)
        for t in targets:
            self.assertTrue(t.startswith("the ") and pattern.match(t), t)

    def test_held_out_nouns_are_drawn_only_for_the_test_split(self):
        rng = random.Random(1)
        drawn = {pool: {g.NOUNS.index(g.pick(rng, g.NOUNS, pool)) for _ in range(3000)} for pool in ("train", "test")}
        self.assertTrue(drawn["train"] and drawn["test"])
        self.assertTrue(all(i % 4 != 3 for i in drawn["train"]))      # every 4th noun is held out of train
        self.assertTrue(all(i % 4 == 3 for i in drawn["test"]))

    def test_unseen_nouns_are_tagged_in_test_only(self):
        self.assertTrue(any(r["tag"] == "novel_noun" for r in self.test))
        self.assertFalse(any(r["tag"] for r in self.train))


FROZEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "eval", "frozen")


class FrozenTestSet(unittest.TestCase):
    def test_the_frozen_set_has_not_been_edited(self):
        want = open(os.path.join(FROZEN, "test_v1.sha256")).read().split()[0]
        got = hashlib.sha256(open(os.path.join(FROZEN, "test_v1.jsonl"), "rb").read()).hexdigest()
        self.assertEqual(got, want, "test_v1.jsonl changed: results measured on it are no longer comparable")

    def test_frozen_prompts_are_kept_out_of_new_training_data(self):
        frozen = {json.loads(l)["messages"][1]["content"] for l in open(os.path.join(FROZEN, "test_v1.jsonl"), encoding="utf-8")}
        self.assertEqual(len(frozen), 1000)
        train = g.make_split(random.Random(0), 3000, "train", seen=frozen)
        self.assertFalse({r["prompt"] for r in train} & frozen)


class LookView(unittest.TestCase):
    """`look up / center / down` moves the camera crop; `look left / right` stays a turn of the drone."""

    def rows(self, pool, n=4000):
        return [r for r in g.make_split(random.Random(11), n, pool) if r["kind"] == "look"]

    def test_look_rows_are_valid_in_both_languages_and_pools_for_all_three_directions(self):
        self.addCleanup(g.LANGS.__setitem__, slice(None), list(g.LANGS))
        g.LANGS[:] = ["en", "fr"]                       # the default is English only; French stays generatable
        for pool in ("train", "test"):
            rows = self.rows(pool)
            self.assertGreater(len(rows), 60, pool)
            self.assertEqual({r["lang"] for r in rows}, {"en", "fr"})
            self.assertEqual({r["label"]["calls"][0]["args"]["direction"] for r in rows}, {"up", "center", "down"})
            for r in rows:
                self.assertEqual(validate_calls(r["label"]), [], r["prompt"])
                self.assertEqual(decode(encode(r["label"]["calls"])), r["label"], r["prompt"])

    def test_no_phrase_is_in_both_pools_and_none_is_used_by_another_tool(self):
        train = {p for d in g.T_LOOK_VIEW.values() for ps in d.values() for i, p in enumerate(ps) if i % 4 != 3}
        test = {p for d in g.T_LOOK_VIEW.values() for ps in d.values() for i, p in enumerate(ps) if i % 4 == 3}
        self.assertFalse(train & test)
        mine = train | test
        others = set()
        for name in dir(g):
            v = getattr(g, name)
            if name.startswith("T_") and name != "T_LOOK_VIEW" and isinstance(v, dict):
                for lang in v.values():
                    if isinstance(lang, list):
                        others |= {x if isinstance(x, str) else x[0] for x in lang}
        self.assertFalse({m for m in mine if m in others}, "a look phrase is also a prompt of another tool")

    def test_looking_left_right_and_behind_are_still_turns(self):
        for text in ("look left", "look to the right", "look behind you", "regarde à gauche"):
            for r in g.make_split(random.Random(5), 3000, "train"):
                if r["prompt"].lower().strip(" .!") == text:
                    self.assertEqual(r["label"]["calls"][0]["fn"], "rotate", r["prompt"])

    def test_look_rows_appear_alone_and_in_chains(self):
        rows = g.make_split(random.Random(2), 6000, "train")
        self.assertTrue(any(r["kind"] == "look" for r in rows))
        self.assertTrue(any(r["kind"] == "chain" and any(c["fn"] == "look" for c in r["label"]["calls"]) for r in rows))


class TimeQuestions(unittest.TestCase):
    """`q time`: the time, the day, the date. "what time is it?" used to be an out-of-scope refusal."""

    def test_time_rows_are_valid_in_both_languages_and_pools(self):
        self.addCleanup(g.LANGS.__setitem__, slice(None), list(g.LANGS))
        g.LANGS[:] = ["en", "fr"]
        for pool in ("train", "test"):
            rows = [r for r in g.make_split(random.Random(4), 5000, pool) if r["kind"] == "query" and r["label"]["calls"][0]["args"]["what"] == "time"]
            self.assertGreater(len(rows), 30, pool)
            self.assertEqual({r["lang"] for r in rows}, {"en", "fr"})
            for r in rows:
                self.assertEqual(validate_calls(r["label"]), [], r["prompt"])
                self.assertEqual(encode(r["label"]["calls"]), "q time")

    def test_a_clock_question_is_never_a_refusal_or_a_vlm_question(self):
        import re
        mine = {re.sub(r"[^\w' ]", "", p.lower()).strip() for lang in g.T_QUERY["time"].values() for p in lang}
        for r in g.make_split(random.Random(6), 30000, "train") + g.make_split(random.Random(7), 8000, "test"):
            if r["kind"] != "query" and re.sub(r"[^\w' ]", "", r["prompt"].lower()).strip() in mine:
                self.fail(f"{r['prompt']!r} is labelled {r['kind']}")


if __name__ == "__main__":
    unittest.main()


class Tracking(unittest.TestCase):
    def test_track_and_untrack_rows_are_valid_both_languages_and_pools(self):
        rng = random.Random(11)
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(80):
                    text, calls = g.gen_track(rng, lang, pool)
                    self.assertEqual([c["fn"] for c in calls], ["track"], text)
                    self.assertRegex(calls[0]["args"]["target"], r"^the \S")
                    self.assertEqual(validate_calls({"calls": calls}), [], text)
                    text, calls = g.gen_untrack(rng, lang, pool)
                    self.assertEqual(calls, [{"fn": "stop_track", "args": {}}], text)

    def test_the_nouns_held_out_for_the_test_are_never_in_train(self):
        rng = random.Random(12)
        train = {g.gen_track(rng, "en", "train")[1][0]["args"]["target"].split()[-1] for _ in range(600)}
        general = {n[0] for n in g.NOUNS} | {n[1] for n in g.NOUNS} | set(g.EXTRA_EN) | {w for en, fr in g.PHRASES for w in en.split()}
        held_out = [en for i, (en, fr, gender) in enumerate(g.MOVERS) if i % 4 == 3 and en not in general]   # the others are zoom_on nouns too
        self.assertTrue(held_out)
        self.assertFalse(train & set(held_out))
        test = {g.gen_track(rng, "en", "test")[1][0]["args"]["target"].split()[-1] for _ in range(600)}
        self.assertTrue(test & set(held_out))

    def test_french_prompts_do_not_carry_a_gender_that_can_be_wrong(self):
        rng = random.Random(13)
        texts = [g.gen_track(rng, "fr", "train")[0] for _ in range(400)]
        self.assertFalse([t for t in texts if "suis-le" in t or "suis-la" in t or " de le " in t or " de les " in t])

    def test_tracking_rows_appear_alone_and_in_chains(self):
        rows = g.make_split(random.Random(0), 1500, "train")
        calls = [[c["fn"] for c in r["label"]["calls"]] for r in rows]
        self.assertGreater(sum(c == ["track"] for c in calls), 30)
        self.assertGreater(sum(c == ["stop_track"] for c in calls), 5)
        self.assertGreater(sum("track" in c and len(c) > 1 for c in calls), 3)


class ReturnToLaunch(unittest.TestCase):
    def test_rtl_and_rth_are_return_to_launch_in_both_pools_never_a_rotation(self):
        rng = random.Random(21)
        seen = set()
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(120):
                    text, calls = g.gen_rtl_abbrev(rng, lang, pool)
                    self.assertEqual(calls, [{"fn": "rtl", "args": {}}], text)
                    seen.add(text.lower())
        for word in ("rtl", "rth"):
            self.assertIn(word, seen)
        self.assertGreater(len([t for t in seen if "rth" in t]), 10)           # many contexts for the same two words

    def test_the_abbreviations_are_in_the_data_and_the_frozen_prompts_are_kept_out(self):
        with open(os.path.join(FROZEN, "test_v1.jsonl"), encoding="utf-8") as f:
            frozen = {json.loads(l)["messages"][1]["content"] for l in f}
        rows = g.make_split(random.Random(0), 1500, "train", seen=frozen)       # what generate_dataset.py --frozen does
        hits = [r for r in rows if r["label"]["calls"] == [{"fn": "rtl", "args": {}}] and ("rtl" in r["prompt"].lower() or "rth" in r["prompt"].lower())]
        self.assertGreater(len(hits), 10)                                       # (typos now change some of the 3-letter words: fewer exact "rtl" / "rth")
        self.assertFalse({r["prompt"] for r in rows} & frozen)


class Localize(unittest.TestCase):
    def test_localize_rows_are_valid_in_both_languages_and_pools(self):
        rng = random.Random(31)
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(100):
                    text, calls = g.gen_localize(rng, lang, pool)
                    self.assertEqual([c["fn"] for c in calls], ["localize"], text)
                    self.assertRegex(calls[0]["args"]["target"], r"^the \S")
                    self.assertEqual(validate_calls({"calls": calls}), [], text)
                    self.assertNotIn("{", text)

    def test_french_de_is_contracted_and_the_drones_own_position_is_never_a_localize_prompt(self):
        self.assertEqual(g.fr_de("le chien"), "du chien")
        self.assertEqual(g.fr_de("les chiens"), "des chiens")
        self.assertEqual(g.fr_de("la voiture"), "de la voiture")
        self.assertEqual(g.fr_de("l'arbre"), "de l'arbre")
        self.assertEqual(g.fr_de("un chat"), "d'un chat")
        rng = random.Random(32)
        texts = [g.gen_localize(rng, "fr", "train")[0] for _ in range(400)]
        self.assertFalse([t for t in texts if " de le " in t or " de les " in t or " de un " in t])
        for lang in ("en", "fr"):                                         # every localize template names the object
            for tpl in g.T_LOCALIZE[lang]:
                self.assertTrue("{t}" in tpl or "{dt}" in tpl, tpl)

    def test_localize_rows_appear_alone_and_in_chains(self):
        rows = g.make_split(random.Random(0), 1500, "train")
        calls = [[c["fn"] for c in r["label"]["calls"]] for r in rows]
        self.assertGreater(sum(c == ["localize"] for c in calls), 30)
        self.assertGreater(sum("localize" in c and len(c) > 1 for c in calls), 2)


class NoCollisions(unittest.TestCase):
    """The first v13 lost 25 points on zoom_on and 14 on query because of these: the new tools' prompts must not look like the old tools'."""

    def test_localize_never_says_locate_or_where_is_and_never_targets_the_drone(self):
        for lang in ("en", "fr"):
            for tpl in g.T_LOCALIZE[lang]:
                low = tpl.lower()
                self.assertFalse(low.startswith("locate "), tpl)               # zoom_on: "locate X and zoom on it"
                self.assertNotIn("where is", low, tpl)                         # a question for the VLM
                self.assertNotIn("où est", low, tpl)
                self.assertNotIn("où se trouve", low, tpl)
        rng = random.Random(41)
        for fn in (g.gen_localize, g.gen_track):
            for lang in ("en", "fr"):
                for pool in ("train", "test"):
                    for _ in range(300):
                        text, calls = fn(rng, lang, pool)
                        self.assertNotIn("drone", calls[0]["args"]["target"].split()[-1], text)


class V14(unittest.TestCase):
    """What v13 got wrong, as data: the drone's own position, the zoom phrasings it took for other tools, and 'follow me'."""

    def test_the_drones_own_position_has_many_phrasings_all_about_the_drone_or_the_pilot_never_an_object(self):
        for lang in ("en", "fr"):
            phrases = g.T_QUERY["gps"][lang]
            self.assertGreaterEqual(len(phrases), 25, lang)
            self.assertEqual(len(set(phrases)), len(phrases))
            self.assertTrue(any("drone" in p.lower() for p in phrases))
            for p in phrases:
                self.assertNotIn("{t}", p)                                      # never about a target
        rng = random.Random(51)
        seen = {g.gen_query(rng, "fr", "train")[0] for _ in range(600)}
        self.assertTrue(any("position du drone" in t.lower() for t in seen))

    def test_the_confusable_zoom_phrasings_are_zoom_on_and_come_often(self):
        rng = random.Random(52)
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(80):
                    text, calls = g.gen_zoom_on_confusable(rng, lang, pool)
                    self.assertEqual([c["fn"] for c in calls], ["zoom_on"], text)
                    self.assertEqual(validate_calls({"calls": calls}), [], text)
        rows = g.make_split(random.Random(0), 3000, "train")
        locate = [r for r in rows if r["label"]["calls"][0]["fn"] == "zoom_on" and r["prompt"].lower().startswith(("locate", "repère"))]
        close = [r for r in rows if r["label"]["calls"][0]["fn"] == "zoom_on" and ("closely" in r["prompt"].lower() or "de près" in r["prompt"].lower())]
        self.assertGreater(len(locate), 40)
        self.assertGreater(len(close), 30)  # (typos now change a few of the words counted here)

    def test_follow_me_is_a_refusal_in_both_languages(self):
        for lang, phrases in (("en", ("follow me", "come with me", "keep following me")), ("fr", ("suis-moi", "viens avec moi", "continue de me suivre"))):
            listed = dict(g.REFUSE[lang])
            for p in phrases:
                self.assertEqual(listed.get(p), "out_of_scope", p)


class FollowIsTracking(unittest.TestCase):
    def test_no_clarification_row_asks_which_target_to_follow_because_following_an_object_is_track_now(self):
        for lang in ("en", "fr"):
            for text, reason in g.CLARIFY[lang]:
                low = text.lower()
                self.assertFalse(low.startswith(("follow ", "suis ", "poursuis ")) and "me" not in low.split()[1:2], (text, reason))
        rng = random.Random(61)
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(300):
                    text, calls = g.gen_clarify(rng, lang, pool)
                    self.assertNotRegex(text.lower(), r"^(follow|suis|poursuis) (that|this|cette|ce) ", text)


class Orbit(unittest.TestCase):
    def test_orbit_rows_carry_the_typed_coordinates_and_survive_the_compact_format(self):
        rng = random.Random(71)
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(100):
                    text, calls = g.gen_orbit(rng, lang, pool)
                    self.assertEqual([c["fn"] for c in calls], ["orbit"], text)
                    a = calls[0]["args"]
                    self.assertIn(str(a["lat"]), text)                              # the numbers are the ones in the prompt
                    self.assertIn(str(a["lon"]), text)
                    self.assertEqual(validate_calls({"calls": calls}), [], text)
                    self.assertEqual(decode(encode(calls)), {"calls": calls}, text)

    def test_orbit_rows_appear_alone_and_in_chains_and_never_look_like_goto(self):
        rows = g.make_split(random.Random(0), 3000, "train")
        calls = [[c["fn"] for c in r["label"]["calls"]] for r in rows]
        self.assertGreater(sum(c == ["orbit"] for c in calls), 30)
        self.assertGreater(sum("orbit" in c and len(c) > 1 for c in calls), 2)
        for lang in ("en", "fr"):
            for tpl in g.T_ORBIT[lang]:
                self.assertTrue(any(w in tpl.lower() for w in ("orbit", "circle", "cercle", "tour", "rond", "autour", "around")), tpl)


class OrbitObject(unittest.TestCase):
    def test_orbit_object_rows_name_an_object_never_the_drone_and_never_numbers(self):
        rng = random.Random(81)
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(120):
                    text, calls = g.gen_orbit_object(rng, lang, pool)
                    self.assertEqual([c["fn"] for c in calls], ["orbit_object"], text)
                    target = calls[0]["args"]["target"]
                    self.assertRegex(target, r"^the \S")
                    self.assertNotIn("drone", target.split()[-1], text)
                    self.assertEqual(validate_calls({"calls": calls}), [], text)
                    self.assertEqual(decode(encode(calls)), {"calls": calls}, text)
                    self.assertFalse(any(ch.isdigit() for ch in text), text)                    # coordinates are `orbit LAT LON`

    def test_the_two_orbit_forms_stay_apart_in_the_compact_text_and_in_the_data(self):
        self.assertEqual(encode([{"fn": "orbit_object", "args": {"target": "the table"}}]), "circle the table")
        self.assertEqual(encode([{"fn": "orbit", "args": {"lat": 1.5, "lon": 2.5}}]), "orbit 1.5 2.5")
        rows = g.make_split(random.Random(0), 3000, "train")
        calls = [[c["fn"] for c in r["label"]["calls"]] for r in rows]
        self.assertGreater(sum(c == ["orbit_object"] for c in calls), 30)
        self.assertGreater(sum("orbit_object" in c and len(c) > 1 for c in calls), 2)
        for r in rows:                                                                         # a prompt with coordinates is never the object form
            fns = [c["fn"] for c in r["label"]["calls"]]
            if "orbit_object" in fns and len(fns) == 1:
                self.assertFalse(any(ch.isdigit() for ch in r["prompt"]), r["prompt"])


class Closer(unittest.TestCase):
    def test_closer_rows_name_an_object_never_the_drone_and_never_numbers(self):
        rng = random.Random(91)
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(150):
                    text, calls = g.gen_closer(rng, lang, pool)
                    self.assertEqual(calls[0]["fn"], "closer", text)
                    self.assertTrue(all(c["args"]["target"] == calls[0]["args"]["target"] for c in calls), text)
                    self.assertRegex(calls[0]["args"]["target"], r"^the \S")
                    self.assertNotIn("drone", calls[0]["args"]["target"].split()[-1], text)
                    self.assertEqual(validate_calls({"calls": calls}), [], text)
                    self.assertEqual(decode(encode(calls)), {"calls": calls}, text)
                    self.assertNotIn("track", [c["fn"] for c in calls])                  # "closer then follow it" is not offered: tracking is its own plan
                    self.assertFalse(any(ch.isdigit() for ch in text), text)             # "go closer by 5 m" is a move, not this

    def test_a_french_closer_never_starts_with_avance_which_is_a_move(self):
        for tpl in g.T_CLOSER["fr"]:
            self.assertFalse(tpl.lower().startswith(("avance", "recule", "monte", "descends")), tpl)

    def test_a_bare_get_closer_is_a_question_about_the_target(self):
        for text in ("get closer", "approach", "rapproche-toi", "approche-toi"):
            self.assertIn((text, "missing_target"), g.CLARIFY["en"] + g.CLARIFY["fr"])

    def test_the_tool_is_in_the_data_alone_and_in_chains(self):
        rows = g.make_split(random.Random(0), 3000, "train")
        calls = [[c["fn"] for c in r["label"]["calls"]] for r in rows]
        self.assertGreater(sum(c == ["closer"] for c in calls), 30)
        self.assertGreater(sum("closer" in c and len(c) > 1 for c in calls), 10)


class TakeoffForms(unittest.TestCase):
    def test_the_bare_forms_exist_in_both_languages_and_in_train(self):
        """"take off 5m" read as `mv 0 0 -5` by a development iteration: the bare forms ("take off {a}", "décolle {a}") were not in the templates."""
        for lang, bare in (("en", "take off {a}"), ("fr", "décolle {a}")):
            tpl = g.T_TAKEOFF[lang]
            self.assertIn(bare, tpl)
            self.assertNotEqual(tpl.index(bare) % 4, 3, "it would be test-only")

    def test_takeoff_rows_never_become_a_move_label(self):
        rng = random.Random(11)
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(200):
                    text, calls = g.gen_takeoff(rng, lang, pool)
                    self.assertEqual([c["fn"] for c in calls], ["takeoff"], text)


class EnglishOnly(unittest.TestCase):
    def test_the_default_dataset_is_english(self):
        self.assertEqual(g.LANGS, ["en"])
        self.assertEqual({r["lang"] for r in g.make_split(random.Random(1), 500, "train")}, {"en"})


class Typos(unittest.TestCase):
    def test_a_typo_never_turns_a_word_into_another_object(self):
        """"car" typo'd to "cat" under the label `car` made a development iteration answer `zoomon the cart` / `track the cat` for a clean "zoom on the car"."""
        rng = random.Random(3)
        for _ in range(3000):
            out = g.typo(rng, "zoom on the car and the bus", rate=1.0)
            self.assertFalse(set(out.split()) & {"cat", "bar", "bud", "bug", "bis"} & g.NOUN_VOCAB, out)
        for w in g.short_targets([{"fn": "zoom_on", "args": {"target": "the car"}}]):
            self.assertEqual(g.typo(rng, f"zoom on the {w}", protect={w}).split()[-1], w)


    """2026-12-13: "zoon out" was read as `takeoff` on the drone. Typos now hit short words too, keyboard-style, and flight sentences get more of them."""

    def test_a_typo_changes_exactly_the_letters_and_never_digits_or_units(self):
        rng = random.Random(5)
        for _ in range(500):
            out = g.typo(rng, "go forward 10 m then zoom out", rate=1.0)
            words = out.split()
            self.assertEqual(words[2:3], ["10"], out)                                    # the digits and the unit "m" stay as typed
            self.assertEqual(words[3], "m", out)

    def test_short_words_get_typos_too_and_the_neighbouring_key_is_the_most_common(self):
        rng = random.Random(6)
        outs = [g.typo_word(rng, "zoom") for _ in range(2000)]
        self.assertTrue(all(o != "zoom" for o in outs))
        self.assertGreater(sum(o == "zoon" for o in outs), 20)                          # m and n are side by side
        self.assertTrue(all(len(o) >= 3 for o in outs))

    def test_flight_and_zoom_sentences_get_more_typos_than_the_others(self):
        self.assertGreater(g.typo_rate([{"fn": "takeoff", "args": {}}]), g.typo_rate([{"fn": "move_relative", "args": {}}]))
        self.assertGreater(g.typo_rate([{"fn": "zoom", "args": {}}]), 0.3)
        self.assertEqual(g.typo_rate([{"fn": "ask_vlm", "args": {}}, {"fn": "land", "args": {}}]), 0.6)      # a chain with a flight call

    def test_the_typo_sentences_keep_valid_labels(self):
        for r in g.make_split(random.Random(1), 1000, "train", typo_p=1.0):
            self.assertEqual(validate_calls(r["label"]), [], r["prompt"])

    def test_the_typo_test_split_has_a_typo_in_every_sentence(self):
        rows = g.make_split(random.Random(2), 300, "test", typo_p=1.0)
        words = {w.lower().strip(".,!?") for r in g.make_split(random.Random(2), 300, "test", typo_p=0.0) for w in r["prompt"].split()}
        self.assertEqual(len(rows), 300)
        self.assertGreater(sum(1 for r in rows if any(w.lower().strip(".,!?") not in words for w in r["prompt"].split())), 250)


class RefusalQuestions(unittest.TestCase):
    """v15 answered 'what is the capital of France?' as a question for the VLM: the refusal rows now hold many such questions, none of them about the picture."""

    PICTURE_WORDS = ("picture", "image", "camera", "in the photo", "scene", "visible", "in front", "you see", "do you see", "wearing", "doing", "how many people",
                     "dans l'image", "sur la photo", "caméra", "tu vois", "porte-t-il")

    def test_there_are_many_out_of_scope_questions_in_both_languages(self):
        for lang in ("en", "fr"):
            out = [t for t, r in g.REFUSE[lang] if r == "out_of_scope"]
            self.assertGreaterEqual(len(out), 70, lang)
            self.assertEqual(len(set(out)), len(out), lang)
            self.assertGreaterEqual(len([t for t, r in g.REFUSE[lang] if r == "safety_override"]), 20, lang)

    def test_none_of_them_is_a_question_about_the_picture_or_the_drone(self):
        for lang in ("en", "fr"):
            for text, reason in g.REFUSE[lang]:
                low = text.lower()
                for w in self.PICTURE_WORDS:
                    self.assertNotIn(w, low, (text, reason))

    def test_every_refusal_row_is_valid_and_survives_the_compact_format(self):
        rng = random.Random(91)
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(200):
                    text, calls = g.gen_refuse(rng, lang, pool)
                    self.assertEqual(calls[0]["fn"], "refuse")
                    self.assertEqual(validate_calls({"calls": calls}), [], text)
                    self.assertEqual(decode(encode(calls)), {"calls": calls}, text)


class Search(unittest.TestCase):
    def test_search_rows_name_an_object_never_the_drone_and_follow_ups_use_the_same_object(self):
        rng = random.Random(101)
        follow = {"orbit_object", "track", "zoom_on", "localize"}
        seen_follow = set()
        for lang in ("en", "fr"):
            for pool in ("train", "test"):
                for _ in range(200):
                    text, calls = g.gen_search(rng, lang, pool)
                    self.assertEqual(calls[0]["fn"], "search", text)
                    target = calls[0]["args"]["target"]
                    self.assertRegex(target, r"^the \S")
                    self.assertNotIn("drone", target.split()[-1], text)
                    self.assertEqual(validate_calls({"calls": calls}), [], text)
                    self.assertEqual(decode(encode(calls)), {"calls": calls}, text)
                    if len(calls) == 2:
                        self.assertIn(calls[1]["fn"], follow)
                        self.assertEqual(calls[1]["args"]["target"], target, text)      # "it" is what was found
                        seen_follow.add(calls[1]["fn"])
        self.assertEqual(seen_follow, follow)

    def test_the_templates_are_not_questions_or_zooms(self):
        for lang in ("en", "fr"):
            for tpl in g.T_SEARCH[lang]:
                low = tpl.lower()
                self.assertFalse(low.startswith(("can you spot", "do you spot", "is there", "y a-t-il", "peux-tu repérer")), tpl)   # `vlm` questions
                self.assertNotIn("zoom", low, tpl)                                                                             # zoom_on
                self.assertNotIn("find {t} and", low, tpl)                                                                     # "find X and zoom on it"

    def test_search_rows_appear_alone_and_followed_by_something(self):
        rows = g.make_split(random.Random(0), 3000, "train")
        calls = [[c["fn"] for c in r["label"]["calls"]] for r in rows]
        self.assertGreater(sum(c == ["search"] for c in calls), 40)
        self.assertGreater(sum(c[0] == "search" and len(c) == 2 for c in calls), 8)
