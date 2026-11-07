"""Executes validated calls on a link (MavLink or DryRunLink): the run() function of each tool in ducale/tools/.

A tool's run() sends the command, then waits for the vehicle to actually get there, and raises ExecError if it does
not. Callers must run ducale.safety.check_plan first. The Executor is what a run() function sees: the link, the camera,
the current cruise speed, and the helpers wait() and go().
"""
import math

from .errors import ExecError
from .geometry import NAN, ne_between
from .registry import TOOLS


class Executor:
    def __init__(self, link, camera=None):
        self.link = link
        self.camera = camera
        self.speed = -1.0  # -1: autopilot default cruise speed

    def run(self, call):
        tool = TOOLS[call["fn"]]
        if tool.run is None:
            raise ExecError(f"{tool.name} is not an action")
        return tool.run(self, **call["args"])

    def wait(self, pred, timeout, what):
        if not self.link.wait_until(pred, timeout):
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

        self.wait(arrived, 15 + 2 * dist / (self.speed if self.speed > 0 else 3.0), "did not reach the target")
        return "arrived"

    def require_camera(self):
        if self.camera is None:
            raise ExecError("no camera API configured (use --camera URL)")
        return self.camera
