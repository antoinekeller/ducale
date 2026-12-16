"""Flight tools: the vehicle moves. Altitudes the user speaks of are metres above home.

Each tool's check() runs on the safety gate's predicted state (see safety.Sim) and returns an error text or None;
run() gets the Executor (link, camera, speed, wait(), go()) and returns the line shown as the step's result."""
import math
import time

from ..compact import fmt, need, noargs, num, numbers, optional_number
from ..errors import ExecError
from ..executor import shrinking
from ..geometry import NAN, angle_diff, body_to_ne, ne_between, offset_latlon
from ..registry import Arg, Compact, Tool, register

M = "m"


# -- arm (no tool of its own: takeoff arms) / disarm
def _arm_run(ex):
    ex.link.arm(True)
    ex.wait(lambda s: s.armed, 5, "did not arm")
    return "armed"


def _disarm_check(sim, a, lim):
    if sim.airborne:
        return "refusing to disarm in flight"
    sim.armed = False


def _disarm_run(ex):
    ex.link.arm(False)
    ex.wait(lambda s: not s.armed, 5, "did not disarm")
    return "disarmed"


# -- takeoff / land / rtl / hover
def _takeoff_check(sim, a, lim):
    if sim.airborne:
        return "already flying"
    alt = sim.takeoff_alt if a["alt_m"] is None else a["alt_m"]
    sim.armed = sim.airborne = True
    sim.z = alt


def _takeoff_run(ex, alt_m):
    s = ex.link.state()
    if alt_m is None:
        alt_m = s.takeoff_alt  # PX4 MIS_TAKEOFF_ALT
    if not s.armed:
        _arm_run(ex)
        ex.link.wait_until(lambda s: False, 0.6)   # PX4 sets the home altitude at arm: read it after, not before (it moved by up to 2.4 m)
        s = ex.link.state()
    ex.link.takeoff(s.home_amsl + alt_m)
    ex.wait(lambda s: s.rel_alt >= alt_m - 0.5 and abs(s.vz) < 0.5, 20 + alt_m, "takeoff did not reach altitude",
            progress=lambda s: s.rel_alt / alt_m if alt_m > 0 else 0.0)
    return f"at {ex.link.state().rel_alt:.1f} m"


def _land_check(sim, a, lim):
    if not sim.airborne:
        return "the drone is not flying"
    sim.airborne = sim.armed = False
    sim.z = 0.0


def _land_run(ex):
    ex.link.land()
    ex.wait(lambda s: not s.armed, 120, "landing did not complete", progress=shrinking(lambda s: s.rel_alt))
    return "landed"


def _rtl_check(sim, a, lim):
    sim.airborne = sim.armed = False
    sim.n = sim.e = sim.z = 0.0


def _rtl_run(ex):
    ex.link.rtl()
    ex.wait(lambda s: not s.armed, 300, "return-to-launch did not complete",
            progress=shrinking(lambda s: math.hypot(*ne_between(s.home_lat, s.home_lon, s.lat, s.lon)) + s.rel_alt))
    return "landed at home"


def _hover_run(ex):
    ex.link.hold()
    return "holding position"


# -- motion (all via DO_REPOSITION, then wait for arrival)
def _move_check(sim, a, lim):
    f, r, u = a["forward_m"], a["right_m"], a["up_m"]
    dn, de = body_to_ne(f, r, sim.heading)
    return sim.go(sim.n + dn, sim.e + de, sim.z + u, lim)


def hold_yaw(heading_deg):
    """The yaw to send with a reposition so that the drone KEEPS its heading while it moves (radians, -pi..pi, from north). Without it
    (yaw NaN) PX4 points the nose along the way it goes: 'go right 20 m' would turn the drone to face right."""
    return math.radians(heading_deg if heading_deg <= 180 else heading_deg - 360)


def compass(deg):
    """The compass point of a heading: N, NE, E..."""
    from .telemetry import COMPASS
    return COMPASS[int((deg + 22.5) % 360 // 45)]


def moved_text(forward_m, right_m, up_m):
    """What a move did, in words: "backwards 50 m", "left 10 m", "forward 10 m and up 5 m"."""
    parts = [f"{word} {abs(v):g} m" for v, word in ((forward_m, "forward" if forward_m > 0 else "backwards"), (right_m, "right" if right_m > 0 else "left"),
                                                    (up_m, "up" if up_m > 0 else "down")) if abs(v) > 1e-9]
    return " and ".join(parts) if len(parts) < 3 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _move_run(ex, forward_m, right_m, up_m):
    """A translation only: the heading is held (see hold_yaw), whichever way the drone goes."""
    s = ex.link.state()
    n, e = body_to_ne(forward_m, right_m, s.heading)
    lat, lon = offset_latlon(s.lat, s.lon, n, e)
    ex.go(lat, lon, s.alt_amsl + up_m, yaw_rad=hold_yaw(s.heading))
    return f"moved {moved_text(forward_m, right_m, up_m)}"


def _goto_check(sim, a, lim):
    if not (-90 <= a["lat"] <= 90 and -180 <= a["lon"] <= 180):
        return "invalid coordinates"
    n, e = ne_between(*sim.home, a["lat"], a["lon"])
    return sim.go(n, e, sim.z if a["alt_m"] is None else a["alt_m"], lim)


def _goto_run(ex, lat, lon, alt_m):
    s = ex.link.state()
    ex.go(lat, lon, s.alt_amsl if alt_m is None else s.home_amsl + alt_m)
    return f"flew to {lat:.6f}, {lon:.6f}" + ("" if alt_m is None else f" at {alt_m:g} m")


def _goto_compact():
    def decode(v, rest):
        need(v, rest, 3)
        return {"lat": num(rest[0]), "lon": num(rest[1]), "alt_m": None if rest[2] == "-" else num(rest[2])}

    def encode(a):
        alt = "-" if a["alt_m"] is None else fmt(a["alt_m"])
        return f"goto {fmt(a['lat'])} {fmt(a['lon'])} {alt}"
    return Compact(("goto",), "goto LAT LON ALT", encode, decode)


# -- orbit around a GPS position: the radius is the drone's own distance from it, so that it is on the circle at once
MIN_ORBIT_RADIUS = 3.0         # m: when the drone is (almost) over the centre, it flies out to this radius
MAX_ORBIT_RADIUS = 1000.0      # m: a centre farther than this is a typo, not an orbit (it would be a circle of kilometres)
ORBIT_LAPS = 1                 # laps flown before the orbit is ended (the drone then holds its position); 0 = go on until stopped
ORBIT_SPEED = 5.0              # m/s tangential, the default
ORBIT_MAX_ACCEL = 3.0          # m/s2 sideways the circle may ask for (v^2 / radius): a small circle gets a lower speed, v = sqrt(3 x radius), 0.5 m/s at least


def orbit_radius_speed(distance_m):
    """The radius and the tangential speed of an orbit that starts where the drone is, `distance_m` from the centre: 5 m/s, or less when the
    circle is too small for it (below a radius of 8.3 m the sideways acceleration would pass 3 m/s2)."""
    radius = max(distance_m, MIN_ORBIT_RADIUS)
    return radius, min(ORBIT_SPEED, max(0.5, math.sqrt(ORBIT_MAX_ACCEL * radius)))


def _orbit_check(sim, a, lim):
    if not (-90 <= a["lat"] <= 90 and -180 <= a["lon"] <= 180):
        return "invalid coordinates"
    if not sim.home_known:
        return "home position unknown, cannot predict the position"
    cn, ce = ne_between(*sim.home, a["lat"], a["lon"])
    distance = math.hypot(cn - sim.n, ce - sim.e)
    if distance > MAX_ORBIT_RADIUS:
        return (f"the centre is {distance:.0f} m from the drone: an orbit through where it is would be a circle that wide "
                f"(limit {MAX_ORBIT_RADIUS:.0f} m), check the coordinates")
    return None


class LapCounter:
    """The angle travelled around the centre, from the drone's positions: feed it each position, ask whether the laps are done.
    The bearing from the centre to the drone grows when the circle is clockwise; the sum is of the signed steps (each wrapped to -pi..pi), so it
    does not jump at north and a position that jitters back does not count twice."""

    def __init__(self, lat, lon, laps=ORBIT_LAPS):
        self.lat, self.lon, self.laps, self.prev, self.total = lat, lon, laps, None, 0.0

    def feed(self, st):
        north, east = ne_between(self.lat, self.lon, st.lat, st.lon)
        angle = math.atan2(east, north)
        if self.prev is not None:
            self.total += (angle - self.prev + math.pi) % (2 * math.pi) - math.pi
        self.prev = angle
        return self.done()

    def done(self):
        return self.laps > 0 and abs(self.total) >= 2 * math.pi * self.laps - 0.05      # 0.05 rad (3 degrees): the poll may be a step late

    @property
    def fraction(self):
        return min(1.0, abs(self.total) / (2 * math.pi * self.laps)) if self.laps else 0.0


def _orbit_run(ex, lat, lon):
    return _orbit_fly(ex, lat, lon, ORBIT_LAPS)


def _orbit_fly(ex, lat, lon, laps):
    """Start the orbit, wait until the drone is on the circle, then stay in this step for the laps (one by default), and end the orbit by holding
    position. The step is done only then: while the drone circles, the plan shows it running (and Esc ends it, holding the vehicle)."""
    t0 = time.time()
    s = ex.link.state()
    north, east = ne_between(lat, lon, s.lat, s.lon)                    # from the centre to the drone
    distance = math.hypot(north, east)
    radius, speed = orbit_radius_speed(distance)
    ex.link.orbit(lat, lon, s.alt_amsl, radius, speed)

    def on_the_circle(st):
        n, e = ne_between(lat, lon, st.lat, st.lon)
        return st.mode.endswith("ORBIT") and abs(math.hypot(n, e) - radius) <= max(3.0, 0.3 * radius)

    ex.wait(on_the_circle, 15 + 2 * abs(radius - distance) / speed, "did not enter the orbit")
    how = (f"radius {radius:.0f} m{' (the drone was ' + format(distance, '.0f') + ' m from it)' if radius - distance > 0.5 else ''}, "
           f"{speed:.1f} m/s clockwise, {s.rel_alt:.0f} m up, nose to the centre")
    if getattr(ex.link, "simulated", False) or not laps:
        if laps and getattr(ex.link, "simulated", False):
            ex.link.hold()
            return f"orbit around {lat:.6f}, {lon:.6f}: {how}; dry run: the {laps} lap{'s' if laps > 1 else ''} not flown, then hold"
        return f"orbiting {lat:.6f}, {lon:.6f}: {how}; `hover` (or Esc) stops it"
    counter = LapCounter(lat, lon, laps)
    lap_s = 2 * math.pi * radius / speed
    try:
        ex.wait(counter.feed, laps * lap_s * 1.5 + 20, f"did not complete {'the lap' if laps == 1 else str(laps) + ' laps'}", progress=lambda s: counter.fraction)
    except ExecError:
        ex.link.hold()                                                  # it is not circling as it should: do not leave it orbiting
        raise
    ex.link.hold()                                                      # the laps are flown: end the orbit where the drone is
    return (f"orbited {lat:.6f}, {lon:.6f}: {laps} lap{'s' if laps > 1 else ''} in {time.time() - t0:.0f} s ({how}); holding position")


def _orbit_compact():
    def fmt6(x):
        t = f"{x:.6f}".rstrip("0").rstrip(".")
        return "0" if t in ("", "-0") else t

    def decode(v, rest):
        need(v, rest, 2)
        return {"lat": num(rest[0]), "lon": num(rest[1])}
    return Compact(("orbit",), "orbit LAT LON", lambda a: f"orbit {fmt6(a['lat'])} {fmt6(a['lon'])}", decode)


# Get closer to an object (the last step of `closer TARGET`): halve the horizontal distance and the height, facing it.
CLOSER_FRACTION = 0.5        # the share of the horizontal distance and of the height that is kept
CLOSER_MIN_HEIGHT = 5.0      # m above home: it never descends below this (and never climbs: a drone already lower keeps its height)
CLOSER_MAX_DISTANCE = 100.0  # m: an object placed farther than this is not flown toward: at that range the flat-ground position is too uncertain (the orbit has its own, wider limit)
CLOSER_MIN_STANDOFF = 3.0    # m: it never comes nearer to the object than this (a drone already nearer does not move sideways at all)


def closer_target(north, east, height):
    """Where to fly to get closer to something `north`, `east` metres away (from the drone, horizontally) when the drone is `height` m up:
    -> (move_north, move_east, new_height, distance_before, distance_after). Half the horizontal distance (but not nearer than CLOSER_MIN_STANDOFF)
    and half the height (but not below CLOSER_MIN_HEIGHT, and never up)."""
    d = math.hypot(north, east)
    d_new = d if d <= CLOSER_MIN_STANDOFF else max(d * CLOSER_FRACTION, CLOSER_MIN_STANDOFF)
    k = (d - d_new) / d if d > 1e-6 else 0.0
    h_new = max(height * CLOSER_FRACTION, min(height, CLOSER_MIN_HEIGHT))
    return north * k, east * k, h_new, d, d_new


def _alt_check(sim, a, lim):
    return sim.go(sim.n, sim.e, a["alt_m"], lim)


def _alt_run(ex, alt_m):
    s = ex.link.state()
    ex.go(s.lat, s.lon, s.home_amsl + alt_m, yaw_rad=hold_yaw(s.heading))
    return f"altitude changed to {alt_m:g} m"


def _rotate_check(sim, a, lim):
    if abs(a["yaw_deg"]) > 360:
        return "rotation larger than 360 degrees"
    sim.heading = (sim.heading + a["yaw_deg"]) % 360 if a["mode"] == "relative" else a["yaw_deg"] % 360


def _rotate_run(ex, yaw_deg, mode):
    s = ex.link.state()
    target = (s.heading + yaw_deg) % 360 if mode == "relative" else yaw_deg % 360
    yaw_rad = math.radians(target if target <= 180 else target - 360)  # PX4 wants [-pi, pi]
    ex.link.reposition(s.lat, s.lon, s.alt_amsl, yaw_rad, ex.speed)
    ex.wait(lambda s: angle_diff(s.heading, target) < 5, 20, "did not reach the heading", progress=shrinking(lambda s: angle_diff(s.heading, target)))
    return f"heading {target:.0f} deg ({compass(target)})"


def _rotate_compact():
    def decode(v, rest):
        need(v, rest, 1)
        return {"yaw_deg": num(rest[0]), "mode": "relative" if v == "rot" else "absolute"}

    def encode(a):
        return f"{'rot' if a['mode'] == 'relative' else 'face'} {fmt(a['yaw_deg'])}"
    return Compact(("rot", "face"), "rot DEG / face DEG", encode, decode)


def _speed_check(sim, a, lim):
    if not lim.min_speed_mps <= a["mps"] <= lim.max_speed_mps:
        return f"speed {a['mps']:g} m/s outside {lim.min_speed_mps:g}-{lim.max_speed_mps:g} m/s"


def _speed_run(ex, mps):
    ex.speed = mps
    ex.link.set_speed(mps)
    return f"speed {mps:g} m/s"


register(Tool("disarm", "flight", "disarm the motors", (), noargs("disarm"), lambda a: "disarm motors",
              run=_disarm_run, check=_disarm_check, notes="refused in flight", examples=(("disarm", "disarm"),)))
register(Tool("takeoff", "flight", "take off", (Arg("alt_m", (float, type(None)), M),),
              optional_number("takeoff", "alt_m", "takeoff [A]"),
              lambda a: "take off (default altitude)" if a["alt_m"] is None else f"take off to {a['alt_m']:g} m",
              run=_takeoff_run, check=_takeoff_check,
              notes="no number: PX4's own `MIS_TAKEOFF_ALT`, read at connect (2.5 m by default)",
              examples=(("take off", "takeoff"), ("take off to 15 m", "takeoff 15"))))
register(Tool("land", "flight", "land here", (), noargs("land"), lambda a: "land here",
              run=_land_run, check=_land_check, examples=(("land", "land"),)))
register(Tool("rtl", "flight", "return to launch", (), noargs("rtl"), lambda a: "return to launch",
              run=_rtl_run, check=_rtl_check, needs_airborne=True, examples=(("come back home", "rtl"),)))
register(Tool("hover", "flight", "hold position", (), noargs("hover"), lambda a: "hold position",
              run=_hover_run, needs_airborne=True, examples=(("stop", "hover"),)))
register(Tool("move_relative", "flight", "move relative to the vehicle, metres",
              (Arg("forward_m", float, M), Arg("right_m", float, M), Arg("up_m", float, M)),
              numbers("mv", ("forward_m", "right_m", "up_m"), "mv F R U"),
              lambda a: f"move {moved_text(a['forward_m'], a['right_m'], a['up_m']) or 'nowhere'}",
              run=_move_run, check=_move_check, needs_airborne=True,
              notes="forward, right and up in the body frame, e.g. `mv 10 0 0`",
              examples=(("go forward by 10m", "mv 10 0 0"), ("recule de 3 m", "mv -3 0 0"))))
register(Tool("goto_gps", "flight", "go to a GPS position",
              (Arg("lat", float, "deg"), Arg("lon", float, "deg"), Arg("alt_m", (float, type(None)), M)),
              _goto_compact(),
              lambda a: f"go to {a['lat']:.6f}, {a['lon']:.6f} at "
                        f"{'current altitude' if a['alt_m'] is None else format(a['alt_m'], 'g') + ' m'}",
              run=_goto_run, check=_goto_check, needs_airborne=True,
              notes="`-` as the altitude keeps the current one",
              examples=(("go to 47.39774, 8.54559", "goto 47.39774 8.54559 -"),)))
register(Tool("orbit", "flight", "circle around a GPS position, at the current altitude, starting from where the drone is",
              (Arg("lat", float, "deg"), Arg("lon", float, "deg")), _orbit_compact(),
              lambda a: f"orbit around {a['lat']:.6f}, {a['lon']:.6f}",
              run=_orbit_run, check=_orbit_check, needs_airborne=True,
              notes="MAV_CMD_DO_ORBIT: the radius is the drone's distance from the centre (at least 3 m), so it is on the circle at once; same altitude; "
                    "clockwise; nose to the centre. The step lasts for ONE full lap (the drone's positions are followed), then the drone holds its position; "
                    "Esc during the lap stops it at once (holding)",
              examples=(("orbit around 37.411670, -121.998513", "orbit 37.41167 -121.998513"),)))
register(Tool("set_altitude", "flight", "go to altitude A, metres above home", (Arg("alt_m", float, M),),
              numbers("alt", ("alt_m",), "alt A"), lambda a: f"go to altitude {a['alt_m']:g} m",
              run=_alt_run, check=_alt_check, needs_airborne=True, examples=(("climb to 30 m", "alt 30"),)))
register(Tool("rotate", "flight", "turn, relative or to an absolute heading",
              (Arg("yaw_deg", float, "deg"), Arg("mode", ["relative", "absolute"])),
              _rotate_compact(),
              lambda a: (f"turn {abs(a['yaw_deg']):g}° {'right' if a['yaw_deg'] >= 0 else 'left'}" if a["mode"] == "relative"
                         else f"face {a['yaw_deg']:g}° ({compass(a['yaw_deg'])})"),
              run=_rotate_run, check=_rotate_check, needs_airborne=True,
              notes="`rot`: positive is clockwise; `face`: 0 = north, 90 = east",
              examples=(("turn right 90 degrees", "rot 90"), ("face east", "face 90"))))
register(Tool("set_speed", "flight", "set the speed, m/s", (Arg("mps", float, "m/s"),),
              numbers("speed", ("mps",), "speed S"), lambda a: f"set speed to {a['mps']:g} m/s",
              run=_speed_run, check=_speed_check, examples=(("fly at 5 m/s", "speed 5"),)))
