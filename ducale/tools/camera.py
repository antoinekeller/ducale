"""Camera tools: the Jetson's video API. They need no vehicle and no GPS fix."""
import re

from ..compact import numbers, text
from ..errors import CameraError, ExecError
from ..registry import Arg, Tool, register

TARGET_RE = re.compile(r"^[a-z0-9][a-z0-9 '\-]*$")  # plain English noun phrase, as the vision API wants


def _zoom_check(sim, a, lim):
    if not lim.min_zoom <= a["level"] <= lim.max_zoom:
        return f"zoom x{a['level']:g} outside x{lim.min_zoom:g}-x{lim.max_zoom:g}"


def _zoom_run(ex, level):
    cam = ex.require_camera()
    try:
        got = cam.set_zoom(level)
    except CameraError as e:
        raise ExecError(str(e)) from None
    return f"zoom x{got:g}\n      $ {cam.last_curl}"


def _zoom_on_check(sim, a, lim):
    t = a["target"].strip()
    if not t or len(t) > 100:
        return "zoom target must be 1-100 characters"
    if not TARGET_RE.match(t):
        return f"zoom target {t!r} is not a plain English noun phrase"


def _zoom_on_run(ex, target):
    cam = ex.require_camera()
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


register(Tool("zoom", "camera", "camera zoom level", (Arg("level", float, "x"),),
              numbers("zoom", ("level",), "zoom N"), lambda a: f"zoom camera to x{a['level']:g}",
              run=_zoom_run, check=_zoom_check,
              notes='1 = the whole sensor; "zoom out" is `zoom 1`; the range is the camera API\'s, x1 to x6',
              examples=(("zoom x2", "zoom 2"), ("zoom out", "zoom 1"))))
register(Tool("zoom_on", "camera", "find TARGET with the VLM and zoom on it", (Arg("target", str),),
              text("zoomon", "zoom_on", "target", "zoomon TARGET"), lambda a: f"zoom camera on '{a['target']}'",
              run=_zoom_on_run, check=_zoom_on_check,
              notes="TARGET is an **English** noun phrase, always `the ...`; French prompts are translated by the model. "
                    "Nothing found: the camera view is not moved",
              examples=(("zoom on the shoes", "zoomon the shoes"), ("zoom sur les fleurs", "zoomon the flowers"))))
