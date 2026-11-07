"""Deterministic safety gate between the LLM and the autopilot.

check_plan() replays the whole call list on a predicted vehicle state, so a chain like
"take off to 10 m then go forward 100 m" is judged on the state each step will
actually see. It is all-or-nothing: one violation rejects the entire plan.
Altitudes are metres above home.
"""
import math
import re
from dataclasses import dataclass

from drone_link import angle_diff, body_to_ne, ne_between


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


CAMERA_FNS = {"zoom", "zoom_on"}
TARGET_RE = re.compile(r"^[a-z0-9][a-z0-9 '\-]*$")  # plain English noun phrase, as the vision API wants
FLIGHT_FNS = {"move_relative", "goto_gps", "set_altitude", "rotate", "hover", "land", "rtl"}


class _Sim:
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
        fn, a = call["fn"], call["args"]
        if fn in FLIGHT_FNS and fn != "land" and not self.airborne:
            return "the drone is not flying"
        if fn == "arm":
            if self.armed:
                return "already armed"
            self.armed = True
        elif fn == "disarm":
            if self.airborne:
                return "refusing to disarm in flight"
            self.armed = False
        elif fn == "takeoff":
            if self.airborne:
                return "already flying"
            alt = self.takeoff_alt if a["alt_m"] is None else a["alt_m"]
            if not lim.min_alt_m <= alt <= lim.max_alt_m:
                return f"takeoff altitude {alt:g} m outside {lim.min_alt_m:g}-{lim.max_alt_m:g} m"
            self.armed = self.airborne = True
            self.z = alt
        elif fn == "land":
            if not self.airborne:
                return "the drone is not flying"
            self.airborne = self.armed = False
            self.z = 0.0
        elif fn == "rtl":
            self.airborne = self.armed = False
            self.n = self.e = self.z = 0.0
        elif fn == "move_relative":
            f, r, u = a["forward_m"], a["right_m"], a["up_m"]
            if math.hypot(f, r) > lim.max_move_m or abs(u) > lim.max_move_m:
                return f"move of {max(math.hypot(f, r), abs(u)):g} m exceeds the {lim.max_move_m:g} m limit"
            dn, de = body_to_ne(f, r, self.heading)
            return self._go(self.n + dn, self.e + de, self.z + u, lim)
        elif fn == "goto_gps":
            if not (-90 <= a["lat"] <= 90 and -180 <= a["lon"] <= 180):
                return "invalid coordinates"
            n, e = ne_between(*self.home, a["lat"], a["lon"])
            return self._go(n, e, self.z if a["alt_m"] is None else a["alt_m"], lim)
        elif fn == "set_altitude":
            return self._go(self.n, self.e, a["alt_m"], lim)
        elif fn == "rotate":
            if abs(a["yaw_deg"]) > 360:
                return "rotation larger than 360 degrees"
            self.heading = (self.heading + a["yaw_deg"]) % 360 if a["mode"] == "relative" else a["yaw_deg"] % 360
        elif fn == "zoom":
            if not lim.min_zoom <= a["level"] <= lim.max_zoom:
                return f"zoom x{a['level']:g} outside x{lim.min_zoom:g}-x{lim.max_zoom:g}"
        elif fn == "zoom_on":
            t = a["target"].strip()
            if not t or len(t) > 100:
                return "zoom target must be 1-100 characters"
            if not TARGET_RE.match(t):
                return f"zoom target {t!r} is not a plain English noun phrase"
        elif fn == "set_speed":
            if not lim.min_speed_mps <= a["mps"] <= lim.max_speed_mps:
                return f"speed {a['mps']:g} m/s outside {lim.min_speed_mps:g}-{lim.max_speed_mps:g} m/s"
        return None

    def _go(self, n, e, z, lim):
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
    if any(c["fn"] != "query" and c["fn"] not in CAMERA_FNS for c in calls) and st.gps_fix < 3:
        problems.append(f"no 3D GPS fix (fix type {st.gps_fix})")
    sim = _Sim(st)
    for i, c in enumerate(calls, 1):
        err = sim.apply(c, lim)
        if err:
            problems.append(f"step {i} ({c['fn']}): {err}")
            break  # later steps depend on this one
    return problems


def describe(call):
    fn, a = call["fn"], call["args"]
    if fn == "move_relative":
        return f"move forward {a['forward_m']:g} m, right {a['right_m']:g} m, up {a['up_m']:g} m"
    if fn == "goto_gps":
        alt = "current altitude" if a["alt_m"] is None else f"{a['alt_m']:g} m"
        return f"go to {a['lat']:.6f}, {a['lon']:.6f} at {alt}"
    if fn == "rotate":
        return (f"rotate {a['yaw_deg']:+g} degrees" if a["mode"] == "relative"
                else f"face heading {a['yaw_deg']:g} degrees")
    if fn == "takeoff":
        return "take off (default altitude)" if a["alt_m"] is None else f"take off to {a['alt_m']:g} m"
    if fn == "set_altitude":
        return f"go to altitude {a['alt_m']:g} m"
    if fn == "zoom":
        return f"zoom camera to x{a['level']:g}"
    if fn == "zoom_on":
        return f"zoom camera on '{a['target']}'"
    if fn == "set_speed":
        return f"set speed to {a['mps']:g} m/s"
    if fn == "query":
        return f"read {a['what']}"
    return {"arm": "arm motors", "disarm": "disarm motors", "land": "land here",
            "rtl": "return to launch", "hover": "hold position"}.get(fn, fn)


__all__ = ["Limits", "check_plan", "describe", "angle_diff"]
