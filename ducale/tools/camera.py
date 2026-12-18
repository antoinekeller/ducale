"""Camera tools that act on the camera itself: zoom and look. They need no vehicle and no GPS fix. (The tools that find something with the VLM
are in vision.py.)"""
from ..geo import zoom as zm
from .compact import numbers, word
from ..errors import CameraError, ExecError
from ..registry import Arg, Tool, register


def _zoom_check(sim, a, lim):
    if not lim.min_zoom <= a["level"] <= lim.max_zoom:
        return f"zoom x{a['level']:g} outside x{lim.min_zoom:g}-x{lim.max_zoom:g}"


def request_line(cam):
    """The curl line of the request just made. Only a dry run shows it: it is all a dry run has to show, while a real run shows what happened
    (the request is an implementation detail that the user does not need to read)."""
    return f"\n      $ {cam.last_curl}" if getattr(cam, "is_dry_run", False) else ""


def _zoom_run(ex, level):
    cam = ex.require_camera()
    ex.stop_tracking("another camera command")
    got = camera_call(cam.set_zoom, level)
    return f"zoom x{got:g}{request_line(cam)}"


LOOK_WHERE = ["up", "center", "down"]


def _look_run(ex, direction):
    cam = ex.require_camera()
    ex.stop_tracking("another camera command")
    v = camera_call(cam.view)
    cx, cy, zoom = zm.look_view((v["cx"], v["cy"], v["zoom"]), direction)
    if abs(cy - v["cy"]) < 1.0:
        if zoom < 1.001:
            return "zoom x1 is the whole field of view, there is nothing to look up or down at: zoom in first"
        return f"already looking {direction} (zoom x{zoom:.3g})"
    res = camera_call(cam.set_view, cx, cy, zoom, zm.DURATION)
    camera_call(cam.settle)
    return f"{'dry run, not sent' if res.get('dry_run') else f'looking {direction}'} (zoom x{zoom:.3g}, the same){request_line(cam)}"



def camera_call(fn, *args):
    try:
        return fn(*args)
    except CameraError as e:
        raise ExecError(str(e)) from None



register(Tool("zoom", "camera", "camera zoom level", (Arg("level", float, "x"),),
              numbers("zoom", ("level",), "zoom N"), lambda a: f"zoom camera to x{a['level']:g}",
              run=_zoom_run, check=_zoom_check,
              notes='1 = the whole sensor; "zoom out" is `zoom 1`; the range is the camera API\'s, x1 to x6',
              examples=(("zoom x2", "zoom 2"), ("zoom out", "zoom 1"))))
register(Tool("look", "camera", "move the camera crop to the top, the middle or the bottom of the frame, same zoom", (Arg("direction", LOOK_WHERE),),
              word("look", "direction", "look up / center / down"), lambda a: f"look {a['direction']} with the camera (same zoom)",
              run=_look_run,
              notes="Only the video crop moves (the drone does not): `up` puts it at the top edge of the sensor, `down` at the bottom edge, `center` in the middle, "
                    "keeping the zoom and the horizontal position. At x1 the crop is the whole frame, so there is nothing to move. `look left` / `look right` "
                    "are a turn of the drone (`rot`), not this",
              examples=(("look up", "look up"), ("look down", "look down"), ("regarde en bas", "look down"), ("look center", "look center"))))
