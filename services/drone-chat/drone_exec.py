"""Executes validated calls on a link (MavLink or DryRunLink): one handler per schema function.

Handlers send the command, then wait for the vehicle to actually get there, and
raise ExecError if it does not. Callers must run drone_safety.check_plan first.
"""
import math

from drone_camera import CameraError
from drone_link import NAN, angle_diff, body_to_ne, ne_between, offset_latlon


class ExecError(Exception):
    pass


COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


class Executor:
    def __init__(self, link, camera=None):
        self.link = link
        self.camera = camera
        self.speed = -1.0  # -1: autopilot default cruise speed

    def run(self, call):
        return getattr(self, "_" + call["fn"])(**call["args"])

    def _wait(self, pred, timeout, what):
        if not self.link.wait_until(pred, timeout):
            raise ExecError(f"{what} (timed out after {timeout:.0f}s)")

    # -- mode / state changes
    def _arm(self):
        self.link.arm(True)
        self._wait(lambda s: s.armed, 5, "did not arm")
        return "armed"

    def _disarm(self):
        self.link.arm(False)
        self._wait(lambda s: not s.armed, 5, "did not disarm")
        return "disarmed"

    def _takeoff(self, alt_m):
        s = self.link.state()
        if alt_m is None:
            alt_m = s.takeoff_alt  # PX4 MIS_TAKEOFF_ALT
        if not s.armed:
            self._arm()
        self.link.takeoff(s.home_amsl + alt_m)
        self._wait(lambda s: s.rel_alt >= alt_m - 0.5 and abs(s.vz) < 0.5, 20 + alt_m, "takeoff did not reach altitude")
        return f"at {self.link.state().rel_alt:.1f} m"

    def _land(self):
        self.link.land()
        self._wait(lambda s: not s.armed, 120, "landing did not complete")
        return "landed"

    def _rtl(self):
        self.link.rtl()
        self._wait(lambda s: not s.armed, 300, "return-to-launch did not complete")
        return "landed at home"

    def _hover(self):
        self.link.hold()
        return "holding position"

    def _set_speed(self, mps):
        self.speed = mps
        self.link.set_speed(mps)
        return f"speed {mps:g} m/s"

    # -- motion (all via DO_REPOSITION, then wait for arrival)
    def _go(self, lat, lon, amsl, yaw_rad=NAN):
        s = self.link.state()
        north, east = ne_between(s.lat, s.lon, lat, lon)
        dist = math.sqrt(north ** 2 + east ** 2 + (amsl - s.alt_amsl) ** 2)
        self.link.reposition(lat, lon, amsl, yaw_rad, self.speed)

        def arrived(s):
            n, e = ne_between(lat, lon, s.lat, s.lon)
            return (math.hypot(n, e) < 0.8 and abs(s.alt_amsl - amsl) < 0.5
                    and s.groundspeed < 0.4 and abs(s.vz) < 0.4)  # there AND settled

        self._wait(arrived, 15 + 2 * dist / (self.speed if self.speed > 0 else 3.0), "did not reach the target")
        return "arrived"

    def _move_relative(self, forward_m, right_m, up_m):
        s = self.link.state()
        n, e = body_to_ne(forward_m, right_m, s.heading)
        lat, lon = offset_latlon(s.lat, s.lon, n, e)
        return self._go(lat, lon, s.alt_amsl + up_m)

    def _goto_gps(self, lat, lon, alt_m):
        s = self.link.state()
        return self._go(lat, lon, s.alt_amsl if alt_m is None else s.home_amsl + alt_m)

    def _set_altitude(self, alt_m):
        s = self.link.state()
        return self._go(s.lat, s.lon, s.home_amsl + alt_m)

    def _rotate(self, yaw_deg, mode):
        s = self.link.state()
        target = (s.heading + yaw_deg) % 360 if mode == "relative" else yaw_deg % 360
        yaw_rad = math.radians(target if target <= 180 else target - 360)  # PX4 wants [-pi, pi]
        self.link.reposition(s.lat, s.lon, s.alt_amsl, yaw_rad, self.speed)
        self._wait(lambda s: angle_diff(s.heading, target) < 5, 20, "did not reach the heading")
        return f"heading {target:.0f} deg"

    # -- camera (Jetson video API); no vehicle state involved
    def _camera(self):
        if self.camera is None:
            raise ExecError("no camera API configured (use --camera URL)")
        return self.camera

    def _zoom(self, level):
        cam = self._camera()
        try:
            got = cam.set_zoom(level)
        except CameraError as e:
            raise ExecError(str(e)) from None
        return f"zoom x{got:g}\n      $ {cam.last_curl}"

    def _zoom_on(self, target):
        cam = self._camera()
        try:
            res = cam.zoom_on(target)
        except CameraError as e:
            raise ExecError(str(e)) from None
        if res.get("dry_run"):
            return f"dry run, not sent\n      $ {cam.last_curl}"
        found = res.get("found", 0)
        view = res.get("view", {})
        where = f" (zoom x{view['zoom']:g})" if "zoom" in view else ""
        return f"found {found} '{res.get('target', target)}', zoomed{where}\n      $ {cam.last_curl}"

    # -- telemetry, answered from the autopilot, never from the LLM
    def _query(self, what):
        s = self.link.state()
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
