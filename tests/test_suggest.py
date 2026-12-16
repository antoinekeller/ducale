import unittest
from types import SimpleNamespace as S

from ducale.tui.suggest import suggest


def st(airborne=True, battery=80):
    return S(airborne=airborne, battery_pct=battery)


def call(fn, target=None):
    return {"fn": fn, "args": {"target": target} if target else {}}


class Suggest(unittest.TestCase):
    def test_no_state_no_suggestion(self):
        self.assertIsNone(suggest(None))

    def test_on_the_ground_start_with_takeoff(self):
        self.assertEqual(suggest(st(False)), "take off 5m")

    def test_nothing_after_landing_or_a_flight_on_the_ground(self):
        self.assertIsNone(suggest(st(False), [call("land")]))
        self.assertIsNone(suggest(st(True), [call("takeoff"), call("land")]))
        self.assertIsNone(suggest(st(False), [call("zoom")]))

    def test_airborne_default(self):
        self.assertEqual(suggest(st()), "describe the scene")
        self.assertEqual(suggest(st(), [call("takeoff")]), "describe the scene")
        self.assertEqual(suggest(st(), [call("move_relative")]), "describe the scene")

    def test_low_battery_goes_home(self):
        self.assertEqual(suggest(st(battery=20), [call("zoom")]), "return to home")
        self.assertEqual(suggest(st(battery=-1), [call("takeoff")]), "describe the scene")
        self.assertNotEqual(suggest(st(battery=20), [call("rtl")]), "return to home")

    def test_object_chain(self):
        self.assertEqual(suggest(st(), [call("zoom_on", "the man")]), "track the man")
        self.assertEqual(suggest(st(), [call("localize", "the car")]), "orbit around the car")
        self.assertEqual(suggest(st(), [call("track", "the man")]), "get closer to the man")
        self.assertEqual(suggest(st(), [call("closer", "the man")]), "orbit around the man")
        self.assertEqual(suggest(st(), [call("search", "the car")]), "zoom on the car")
        self.assertEqual(suggest(st(), [call("orbit_object", "the car")]), "return to home")

    def test_after_a_vlm_answer(self):
        self.assertEqual(suggest(st(), [{"fn": "ask_vlm", "args": {"question": "what is this"}}]), "zoom x2")

    def test_never_what_was_just_typed(self):
        self.assertIsNone(suggest(st(False), [], "Take off 5m"))
        self.assertIsNone(suggest(st(), [call("takeoff")], "describe the scene"))

    def test_after_rtl_nothing(self):
        self.assertIsNone(suggest(st(), [call("rtl")]))


if __name__ == "__main__":
    unittest.main()
