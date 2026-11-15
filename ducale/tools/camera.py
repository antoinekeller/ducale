"""Camera tools: the Jetson's video API. They need no vehicle and no GPS fix."""
import re

from .. import zoom as zm
from ..compact import numbers, text
from ..errors import CameraError, ExecError
from ..registry import Arg, Tool, register

# What the VLM is asked to find: anything the user can name (USB, Eiffel tower, "red 2CV", accents). Only what would break the
# compact wire format (';' separates calls) or a JSON body (quote, backslash, control characters) is refused.
QUESTION_RE = re.compile(r'^[^\W_][^;\x00-\x1f\x7f]*$')          # any question; only ';' (the call separator) and control characters are out
TARGET_RE = re.compile(r'^[^\W_][^;"\\\x00-\x1f\x7f]*$')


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
        return f"zoom target {t!r} must start with a letter or a digit and not contain ; \" \\ or control characters"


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


def _cam(fn, *args):
    try:
        return fn(*args)
    except CameraError as e:
        raise ExecError(str(e)) from None


def _zoom_on_stages(a):
    """zoom_on as a plan of its own: encode the frame, detect the target, fly wide, look closer, detect again, zoom. The camera API's
    POST /zoom_on does the same in one call; here every part is a request and a step (the geometry is in ducale/zoom.py)."""
    target = a["target"]

    def shown(ex, res, text):
        """The step's result line, then the request that was made (a dry run says it did not send it)."""
        return f"{'dry run, not sent' if res.get('dry_run') else text}\n      $ {ex.camera.last_curl}"

    def took(res):
        t = (res.get("timings_s") or {}).get("encode")
        return f"encoded in {t:.1f} s" if isinstance(t, (int, float)) else "encoded"

    def box_list(res):
        return [(b["x0"], b["y0"], b["x1"], b["y1"]) for b in res.get("boxes", [])]

    def grab(ex, st):
        res = _cam(ex.require_camera().encode, "full")
        st["image_id"], st["timings"] = res["image_id"], dict(res.get("timings_s") or {})
        return shown(ex, res, took(res))

    def detect(ex, st):
        res = _cam(ex.require_camera().detect, target, st["image_id"])
        boxes = box_list(res)
        st["noun"] = res.get("target", target)
        if not boxes:
            raise ExecError(f"no '{st['noun']}' found: the view was not moved")
        st["timings"]["detect"] = (res.get("timings_s") or {}).get("detect", 1.0)
        st["chosen"] = zm.enclosing(boxes)
        st["final"] = zm.view_for_box(st["chosen"])
        return shown(ex, res, f"found {len(boxes)} '{st['noun']}'")

    def wide(ex, st):
        view = zm.wide_view_for_box(st["chosen"])
        st["wide"] = view
        res = _cam(ex.require_camera().set_view, *view, zm.coarse_move_duration(st["timings"]))
        return shown(ex, res, f"flying to a wider view (zoom x{view[2]:.1f})")

    def closer(ex, st):
        cx, cy, z = st["wide"]
        try:
            res = ex.require_camera().encode({"cx": round(cx, 1), "cy": round(cy, 1), "zoom": round(z, 4)})
        except CameraError as e:                           # the first box is good enough: carry on with it
            st["refine_error"] = str(e)
            return f"skipped, the first position is kept ({e})"
        st["image_id"] = res["image_id"]
        return shown(ex, res, took(res))

    def again(ex, st):
        if st.get("refine_error"):
            return "skipped"
        try:
            res = ex.require_camera().detect(target, st["image_id"])
        except CameraError as e:
            return f"skipped, the first position is kept ({e})"
        boxes = box_list(res)
        better = zm.refine_choice(st["chosen"], boxes) if boxes else None
        if better is not None:
            st["final"] = zm.view_for_box(better)
            return shown(ex, res, f"found {len(boxes)}, position refined")
        return shown(ex, res, "kept the first position (nothing found in the closer view)" if not boxes
                     else "kept the first position (nothing overlaps it)")

    def zoom(ex, st):
        cam = ex.require_camera()
        res = _cam(cam.set_view, *st["final"], zm.DURATION)
        _cam(cam.settle)
        return shown(ex, res, f"zoomed on '{st['noun']}' (zoom x{st['final'][2]:.3f})")

    return [("grab and encode the camera image", grab), (f"detect '{target}' in it", detect),
            ("move the camera to a wider view", wide), ("encode the closer view", closer),
            (f"detect '{target}' again in the closer view", again), (f"zoom the camera on '{target}'", zoom)]


def _ask_vlm_check(sim, a, lim):
    q = a["question"].strip()
    if not q or len(q) > 300:
        return "the question must be 1-300 characters"
    if not QUESTION_RE.match(q):
        return "the question must start with a letter or a digit and not contain ; or control characters"


def _ask_vlm_run(ex, question):
    cam = ex.require_camera()
    try:
        res = cam.query(question)
    except CameraError as e:
        raise ExecError(str(e)) from None
    if res.get("dry_run"):
        return f"dry run, not sent\n      $ {cam.last_curl}"
    lines = [res.get("answer", "").strip() or "(no answer)"]
    timing = _timing_line(res.get("timings_s"))
    if timing:
        lines.append(timing)                               # where the time went: snapshot, image encoding, the question
    lines.append(f"$ {cam.last_curl}")
    return "\n      ".join(lines)


def _timing_line(timings):
    """{'snapshot': .1, 'encode': 1.8, 'query': 1.1, 'total': 3.1} -> 'snapshot 0.1 s · encode 1.8 s · query 1.1 s · total 3.1 s'"""
    if not isinstance(timings, dict):
        return ""
    parts = [f"{k} {timings[k]:.1f} s" for k in ("snapshot", "encode", "query", "total")
             if isinstance(timings.get(k), (int, float)) and not isinstance(timings.get(k), bool)]
    return " · ".join(parts)


register(Tool("zoom", "camera", "camera zoom level", (Arg("level", float, "x"),),
              numbers("zoom", ("level",), "zoom N"), lambda a: f"zoom camera to x{a['level']:g}",
              run=_zoom_run, check=_zoom_check,
              notes='1 = the whole sensor; "zoom out" is `zoom 1`; the range is the camera API\'s, x1 to x6',
              examples=(("zoom x2", "zoom 2"), ("zoom out", "zoom 1"))))
register(Tool("zoom_on", "camera", "find TARGET with the VLM and zoom on it", (Arg("target", str),),
              text("zoomon", "zoom_on", "target", "zoomon TARGET"), lambda a: f"zoom camera on '{a['target']}'",
              run=_zoom_on_run, check=_zoom_on_check, stages=_zoom_on_stages,
              notes="TARGET is an **English** noun phrase, always `the ...`; French prompts are translated by the model. "
                    "Nothing found: the camera view is not moved",
              examples=(("zoom on the shoes", "zoomon the shoes"), ("zoom sur les fleurs", "zoomon the flowers"))))
register(Tool("ask_vlm", "camera", "ask the VLM a question about what the camera sees", (Arg("question", str),),
              text("see", "ask_vlm", "question", "see QUESTION"), lambda a: f"vlm query: {a['question']}",
              run=_ask_vlm_run, check=_ask_vlm_check,
              notes="QUESTION is **English** (the VLM is English only; French prompts are translated by the model); the answer is one "
                    "short sentence about the live image. Not for the drone's own state: that is `q`",
              examples=(("describe the scene", "see describe the scene"), ("what is the man doing?", "see what is the man doing"),
                        ("combien y a-t-il de chaises ?", "see how many chairs are there"))))
