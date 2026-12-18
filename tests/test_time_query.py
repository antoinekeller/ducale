"""`q time`: the clock of the machine ducale runs on, in English, with the day and the date; no vehicle needed."""
import datetime
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ducale.commands import decode
from ducale.devices.link import NoLink
from ducale.tools.telemetry import _query_run, clock_text


class Executor:
    link = NoLink()


class Clock(unittest.TestCase):
    def test_the_text_has_the_time_the_day_and_the_date_in_english(self):
        now = datetime.datetime(2026, 11, 23, 17, 5, tzinfo=datetime.timezone(datetime.timedelta(hours=1), "CET"))
        self.assertEqual(clock_text(now), "17:05, Monday 23 November 2026 (CET)")
        self.assertEqual(clock_text(now.replace(month=3, day=1)), "17:05, Sunday 1 March 2026 (CET)")

    def test_it_is_answered_with_no_vehicle_connected(self):
        out = _query_run(Executor(), "time")
        self.assertRegex(out, r"^\d\d:\d\d, (Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday) \d{1,2} [A-Z][a-z]+ \d{4} \(.+\)$")

    def test_the_compact_form(self):
        self.assertEqual(decode("q time")["calls"], [{"fn": "query", "args": {"what": "time"}}])


if __name__ == "__main__":
    unittest.main()
