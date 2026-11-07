"""Telemetry: answered from the autopilot's state, never by the model."""
import math

from ..compact import word
from ..errors import ExecError
from ..geometry import ne_between
from ..registry import Arg, Tool, register

QUERY_WHAT = ["gps", "altitude", "battery", "speed", "heading", "flight_mode", "home_distance", "armed"]
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def _query_run(ex, what):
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
              word("q", "what", "q WHAT"), lambda a: f"read {a['what']}", run=_query_run,
              notes="WHAT is one of " + ", ".join(f"`{w}`" for w in QUERY_WHAT) + "; answered from telemetry",
              examples=(("what is my altitude?", "q altitude"), ("what's the battery level?", "q battery"))))
