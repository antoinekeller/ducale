"""Telemetry: answered from the autopilot's state, never by the model."""
import datetime
import math

from .compact import word
from ..errors import ExecError
from ..geo.geometry import ne_between
from ..registry import Arg, Tool, register

QUERY_WHAT = ["gps", "altitude", "battery", "speed", "heading", "flight_mode", "home_distance", "armed", "time"]
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def clock_text(now):
    """'17:32, Monday 23 November 2026 (CET)': English names written here, not by strftime (that follows the machine's locale)."""
    return f"{now:%H:%M}, {DAYS[now.weekday()]} {now.day} {MONTHS[now.month - 1]} {now.year} ({now.tzname()})"


def _query_run(ex, what):
    if what == "time":                       # the clock of the machine ducale runs on (the laptop, or the Jetson, whose clock is only right with a network or a GPS time): no vehicle needed
        return clock_text(datetime.datetime.now().astimezone())
    s = ex.link.state()
    if what == "gps":
        fix = "" if s.gps_fix >= 3 else f" (WARNING: fix type {s.gps_fix})"
        return f"GPS {s.lat:.6f}, {s.lon:.6f}, {s.sats} satellites{fix}"
    if what == "altitude":
        return f"{s.rel_alt:.1f} m above home ({s.alt_amsl:.1f} m AMSL)"
    if what == "battery":
        pct = "unknown" if s.battery_pct < 0 else f"{s.battery_pct}%"
        return f"battery {pct}" + ("" if math.isnan(s.battery_v) else f", {s.battery_v:.1f} V")
    if what == "speed":
        return f"{s.groundspeed:.1f} m/s ground speed"
    if what == "heading":
        return f"{s.heading:.0f} deg ({COMPASS[int((s.heading + 22.5) % 360 // 45)]})"
    if what == "flight_mode":
        return s.mode
    if what == "armed":
        return "armed" if s.armed else "disarmed"
    if what == "home_distance":
        if math.isnan(s.home_lat):
            return "home position unknown"
        n, e = ne_between(s.home_lat, s.home_lon, s.lat, s.lon)
        return f"{math.hypot(n, e):.0f} m from home"
    raise ExecError(f"unknown query {what!r}")


register(Tool("query", "telemetry", "ask the autopilot", (Arg("what", QUERY_WHAT),),
              word("q", "what", "q WHAT"), lambda a: "read " + {"gps": "the GPS position", "altitude": "the altitude", "battery": "the battery", "speed": "the ground speed", "heading": "the heading", "flight_mode": "the flight mode", "home_distance": "the distance to home", "armed": "the armed state", "time": "the time"}.get(a["what"], a["what"]), run=_query_run,
              notes="WHAT is one of " + ", ".join(f"`{w}`" for w in QUERY_WHAT) + "; answered from telemetry (`time` is the clock of the machine ducale runs on, with the date and the day, and needs no vehicle)",
              examples=(("what is my altitude?", "q altitude"), ("what's the battery level?", "q battery"),
                        ("what time is it?", "q time"), ("quel jour on est ?", "q time"))))
