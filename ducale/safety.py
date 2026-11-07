"""Deterministic safety gate between the LLM and the autopilot.

check_plan() replays the whole call list on a predicted vehicle state, so a chain like "take off to 10 m then go
forward 100 m" is judged on the state each step will actually see. It is all-or-nothing: one violation rejects the
entire plan. Altitudes are metres above home. The per-tool rules are the check() functions in ducale/tools/; this
module holds the limits, the predicted state and the loop.
"""
import math
from dataclasses import dataclass

from .geometry import ne_between
from .registry import TOOLS


@dataclass
class Limits:
    max_calls: int = 5
    max_move_m: float = 50.0     # per move_relative, per axis group
    geofence_m: float = 150.0    # horizontal radius around home
    min_alt_m: float = 2.0       # lowest altitude for in-flight commands (land is the way down)
    max_alt_m: float = 120.0
    max_speed_mps: float = 12.0
    min_speed_mps: float = 0.5
    min_zoom: float = 1.0        # camera API range (VIEW_ZOOM_MAX defaults to 6 on the Jetson)
    max_zoom: float = 6.0


class Sim:
    """The vehicle as the plan would leave it after each step."""

    def __init__(self, st):
        self.armed, self.airborne = st.armed, st.airborne
        self.z, self.heading = st.rel_alt, st.heading
        self.home = (st.home_lat, st.home_lon)
        if math.isnan(self.home[0]):
            self.home = (st.lat, st.lon)
        self.n, self.e = ne_between(*self.home, st.lat, st.lon)
        self.home_known = not math.isnan(st.home_lat)
        self.takeoff_alt = st.takeoff_alt

    def apply(self, call, lim):
        """Update the predicted state; return an error string or None."""
        tool = TOOLS.get(call["fn"])
        if tool is None:
            return f"unknown function {call['fn']!r}"
        if tool.needs_airborne and not self.airborne:
            return "the drone is not flying"
        return tool.check(self, call["args"], lim)

    def go(self, n, e, z, lim):
        """Move the predicted position if the target is inside the altitude band and the geofence."""
        if not self.home_known:
            return "home position unknown, cannot enforce the geofence"
        if not lim.min_alt_m <= z <= lim.max_alt_m:
            return f"target altitude {z:.1f} m outside {lim.min_alt_m:g}-{lim.max_alt_m:g} m"
        if math.hypot(n, e) > lim.geofence_m:
            return f"target is {math.hypot(n, e):.0f} m from home, geofence is {lim.geofence_m:g} m"
        self.n, self.e, self.z = n, e, z
        return None


def check_plan(calls, st, lim=None):
    """Return a list of problems; an empty list means the plan may run."""
    lim = lim or Limits()
    problems = []
    if len(calls) > lim.max_calls:
        problems.append(f"{len(calls)} steps requested, the limit is {lim.max_calls}")
        return problems
    if any(c["fn"] in TOOLS and TOOLS[c["fn"]].needs_gps for c in calls) and st.gps_fix < 3:
        problems.append(f"no 3D GPS fix (fix type {st.gps_fix})")
    sim = Sim(st)
    for i, c in enumerate(calls, 1):
        err = sim.apply(c, lim)
        if err:
            problems.append(f"step {i} ({c['fn']}): {err}")
            break  # later steps depend on this one
    return problems


def describe(call):
    """One line for the plan, e.g. 'move forward 10 m, right 0 m, up 0 m'."""
    tool = TOOLS.get(call["fn"])
    return tool.describe(call["args"]) if tool else call["fn"]
