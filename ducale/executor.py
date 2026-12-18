"""Executes validated calls on a link (MavLink or DryRunLink): the run() function of each tool in ducale/tools/.

A tool's run() sends the command, then waits for the vehicle to actually get there, and raises ExecError if it does
not. Callers must run ducale.safety.check_plan first. The Executor is what a run() function sees: the link, the camera,
the current cruise speed, and the helpers wait() and go().
"""
import math
import threading

from .errors import ExecError, PilotTookOver, StopRequested
from .geo.geometry import NAN, ne_between
from .registry import TOOLS


def shrinking(measure):
    """A progress function for a step that closes a gap (distance, angle, height): the share of the first measured gap that is gone."""
    first = []

    def fraction(state):
        v = measure(state)
        if not first:
            first.append(max(v, 1e-9))
        return 1.0 - v / first[0]
    return fraction


class Executor:
    def __init__(self, link, camera=None):
        self.link = link
        self.camera = camera
        self.speed = -1.0  # -1: autopilot default cruise speed
        self.progress = None             # how far the running step is, 0..1 (None: unknown); set by ex.wait(progress=...), reset when a step starts
        self.on_progress = None          # called with the vehicle state on every poll while a step waits (runs in the step's thread)
        self.tracking = None             # the running RemoteFollower (ducale/devices/camera.py), when the camera is following an object
        self.recorder = None             # the frame recorder of a tracking plan that is being built
        self.on_track = None             # called with {"kind": started|lost|stopped|error, "text", "target"} from the tracker's thread
        self._stop = threading.Event()

    def track_event(self, info):
        """The tracker says something (it started, lost the object, stopped, failed); a tracker that ended is forgotten."""
        if info.get("kind") in ("lost", "error", "stopped") and self.tracking is not None and self.tracking.target == info.get("target"):
            self.tracking = None
        if self.on_track:
            try:
                self.on_track(info)
            except Exception:
                pass

    def stop_tracking(self, reason="stopped"):
        """Stop following (any camera command that moves the view does this first). Returns the target that was followed, or None."""
        rec, self.recorder = self.recorder, None
        if rec is not None:
            rec.stop()
        follower, self.tracking = self.tracking, None
        if follower is None:
            return None
        follower.stop(reason)
        return follower.target

    def stop(self):
        """Ask the step that is waiting (from any thread) to give up; the agent then holds the vehicle."""
        self._stop.set()

    def clear_stop(self):
        self._stop.clear()

    def run(self, call):
        tool = TOOLS[call["fn"]]
        if tool.run is None:
            raise ExecError(f"{tool.name} is not an action")
        return tool.run(self, **call["args"])

    @staticmethod
    def pilot_mode(mode):
        """A flight mode the pilot flies in: sticks control the vehicle (not AUTO, not OFFBOARD, not the orbit that DO_ORBIT starts)."""
        return mode.split(".")[0] in ("MANUAL", "ALTCTL", "POSCTL", "STABILIZED", "ACRO") and not mode.endswith(".ORBIT")

    def wait(self, pred, timeout, what, progress=None):
        """Poll until pred(state); `progress(state)` -> 0..1 says how far along the step is (shown by the TUI as a percentage)."""
        seen = []                                  # the previous poll's mode: only a CHANGE into a pilot mode is a takeover

        def check(state):
            if self._stop.is_set():
                raise StopRequested
            if seen and seen[0] != state.mode and self.pilot_mode(state.mode) and not self.pilot_mode(seen[0]):
                raise PilotTookOver(state.mode)
            seen[:] = [state.mode]
            done = pred(state)
            if progress:
                f = progress(state)
                if math.isfinite(f):                       # NaN: no home position, no GPS... unknown, not 100 %
                    self.progress = max(0.0, min(1.0, f))
            if self.on_progress:
                self.on_progress(state)
            return done

        if not self.link.wait_until(check, timeout):
            raise ExecError(f"{what} (timed out after {timeout:.0f}s)")

    def go(self, lat, lon, amsl, yaw_rad=NAN):
        """Fly to a position (DO_REPOSITION), then wait until the vehicle is there and settled."""
        s = self.link.state()
        north, east = ne_between(s.lat, s.lon, lat, lon)
        dist = math.sqrt(north ** 2 + east ** 2 + (amsl - s.alt_amsl) ** 2)
        self.link.reposition(lat, lon, amsl, yaw_rad, self.speed)

        def arrived(s):
            n, e = ne_between(lat, lon, s.lat, s.lon)
            return (math.hypot(n, e) < 0.8 and abs(s.alt_amsl - amsl) < 0.5
                    and s.groundspeed < 0.4 and abs(s.vz) < 0.4)  # there AND settled

        self.wait(arrived, 15 + 2 * dist / (self.speed if self.speed > 0 else 3.0), "did not reach the target",
                  progress=shrinking(lambda s: math.sqrt(sum(x * x for x in (*ne_between(lat, lon, s.lat, s.lon), s.alt_amsl - amsl)))))
        return "arrived"

    def require_camera(self):
        if self.camera is None:
            raise ExecError("no camera API configured (use --camera URL)")
        return self.camera
