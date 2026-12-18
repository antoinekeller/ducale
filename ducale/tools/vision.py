"""Tools that find something with the VLM and act on it: zoom on it, track it, say where it is on the ground, orbit it, get closer, search for it
(turning the drone), and the plain question to the VLM. The first six are plans of steps (encode the view, detect the target, then the action),
built by _zoom_stages and _search_stages; the stage functions of a plan share one `st` dict."""
import math
import re
import time
from functools import partial

from ..geo import zoom as zm
from .camera import camera_call, request_line
from .compact import noargs, text
from ..errors import CameraError, ExecError
from ..geo.geometry import ne_between, offset_latlon
from ..registry import Arg, Compact, Tool, register

# What the VLM is asked to find: anything the user can name (USB, Eiffel tower, "red 2CV", accents). Only what would break the
# compact wire format (';' separates calls) or a JSON body (quote, backslash, control characters) is refused.
QUESTION_RE = re.compile(r'^[^\W_][^;\x00-\x1f\x7f]*$')          # any question; only ';' (the call separator) and control characters are out
TARGET_RE = re.compile(r'^[^\W_][^;"\\\x00-\x1f\x7f]*$')


def _zoom_on_check(sim, a, lim):
    t = a["target"].strip()
    if not t or len(t) > 100:
        return "zoom target must be 1-100 characters"
    if not TARGET_RE.match(t):
        return f"zoom target {t!r} must start with a letter or a digit and not contain ; \" \\ or control characters"



def _zoom(ex, st):
    cam = ex.require_camera()
    res = camera_call(cam.set_view, *st["final"], zm.DURATION)
    camera_call(cam.settle)
    return _shown(ex, res, f"zoomed on '{st['noun']}' (zoom x{st['final'][2]:.3f})")


def _follow(ex, st):
    cam = ex.require_camera()
    if cam.is_dry_run:
        return f"dry run, not sent\n      (the camera would zoom on '{st['noun']}' and follow it with an OpenCV tracker)"
    try:                                                      # the tracker runs in the video service, on the pipeline's own frames
        res = cam.track_start(st["noun"], st["box"], time.time() - st["t_encode"], st["final"][2], st["final"][:2], zm.DURATION)
    except CameraError as e:
        ex.stop_tracking("could not start")
        raise ExecError(str(e)) from None
    from ..devices.camera import RemoteFollower
    st["recorder"].adopted = True
    ex.tracking, ex.recorder = RemoteFollower(cam, st["noun"], res.get("tracker", "?"), ex.track_event).start(), None
    ex.track_event({"kind": "started", "target": st["noun"], "text": f"tracking '{st['noun']}' with {res.get('tracker', '?')}"})
    return (f"following '{st['noun']}' with {res.get('tracker', '?')} on the camera's own frames (caught up on {res.get('caught_up', 0)} "
            "pictures); zooming on it, and the camera crop now moves with it")


def _where(ex, st):
    from ..geo import geolocate
    pose, model = st["pose"], geolocate.load_model()
    rows, problems = [], []
    for box in sorted(st["boxes"], key=lambda b: -_area(b))[:5]:      # the five biggest: the nearest, mostly
        try:                                                  # the pixel where it touches the ground: the middle of the box's bottom edge
            y = box[3] if model.get("object_point", "bottom") == "bottom" else (box[1] + box[3]) / 2          # ("center": the middle of the box)
            rows.append(geolocate.locate(((box[0] + box[2]) / 2, y), pose, model))
        except ValueError as e:
            problems.append(str(e))
    if not rows:
        raise ExecError(problems[0])
    rows.sort(key=lambda r: r["distance_m"])
    noun = st["noun"]
    st["center"] = (rows[0]["lat"], rows[0]["lon"])           # (for an orbit: the nearest match)
    head = geolocate.describe(rows[0], f"'{noun}'" if len(rows) == 1 else f"nearest '{noun}'")
    extra = [f"{i}: {geolocate.describe(r)}" for i, r in enumerate(rows[1:], 2)]
    if problems:
        extra.append(f"({len(problems)} more not placed: {problems[0]})")
    r = rows[0]                                               # what the answer was made of, to check it by eye: where the pixel looks, relative to the nose
    side = "right" if r["azimuth_deg"] >= 0 else "left"
    why = (f"(pixel {r['pixel'][0]:.0f},{r['pixel'][1]:.0f} looks {abs(r['azimuth_deg']):.0f}° to the {side} of the nose and {r['depression_deg']:.0f}° below the horizon; "
           f"drone heading {pose.heading:.0f}°, roll {pose.roll:+.1f}°, pitch {pose.pitch:+.1f}°)")
    return "\n      ".join([head] + extra + [why, f"(flat ground at the height of home, drone {pose.rel_alt:.1f} m up, camera tilted down {model['mount']['pitch_down_deg']:g}°)"])


def _circle(ex, st):
    from .flight import MAX_ORBIT_RADIUS, _orbit_run
    lat, lon = st["center"]
    s = ex.link.state()
    n, e = ne_between(s.lat, s.lon, lat, lon)
    if math.hypot(n, e) > MAX_ORBIT_RADIUS:                   # (the gate cannot know it: the centre was found just now)
        raise ExecError(f"'{st['noun']}' is placed {math.hypot(n, e):.0f} m away: an orbit through where the drone is would be a circle that wide "
                        f"(limit {MAX_ORBIT_RADIUS:.0f} m), the position is probably wrong")
    return _orbit_run(ex, lat, lon)


def _closer_plan(ex, st):
    """What `closer` would do from where the drone is now: (s, dn, de, h_new, d, d_new, bearing). Raises when nothing may fly (too far, already as close as allowed)."""
    from .flight import CLOSER_MAX_DISTANCE, CLOSER_MIN_HEIGHT, CLOSER_MIN_STANDOFF, closer_target
    lat, lon = st["center"]
    s = ex.link.state()
    n, e = ne_between(s.lat, s.lon, lat, lon)                 # from the drone to the object
    if math.hypot(n, e) > CLOSER_MAX_DISTANCE:                # (the gate cannot know it: the position was computed just now)
        raise ExecError(f"'{st['noun']}' is placed {math.hypot(n, e):.0f} m away (limit {CLOSER_MAX_DISTANCE:.0f} m), the position is probably wrong: not moving")
    dn, de, h_new, d, d_new = closer_target(n, e, s.rel_alt)
    if math.hypot(dn, de) < 0.5 and abs(s.rel_alt - h_new) < 0.5:
        raise ExecError(f"already as close as allowed to '{st['noun']}' ({d:.0f} m away, {s.rel_alt:.0f} m up; "
                        f"never nearer than {CLOSER_MIN_STANDOFF:g} m or lower than {CLOSER_MIN_HEIGHT:g} m)")
    return s, dn, de, h_new, d, d_new, math.degrees(math.atan2(e, n)) % 360


def _face_it(ex, st):
    """First turn the nose onto the object, on the spot, so that it is in front of the camera before the drone moves (the checks come first: nothing turns if nothing will fly)."""
    from .flight import CLOSER_MIN_STANDOFF, _rotate_run
    s, dn, de, h_new, d, d_new, bearing = _closer_plan(ex, st)
    if d <= CLOSER_MIN_STANDOFF:                              # (a bearing from under it means nothing)
        return f"'{st['noun']}' is within {CLOSER_MIN_STANDOFF:g} m: not turning"
    return f"{_rotate_run(ex, bearing, 'absolute')}, facing '{st['noun']}'"


def _approach(ex, st):
    from .flight import CLOSER_MIN_STANDOFF, hold_yaw
    s, dn, de, h_new, d, d_new, bearing = _closer_plan(ex, st)
    new_lat, new_lon = offset_latlon(s.lat, s.lon, dn, de)
    yaw = bearing if d > CLOSER_MIN_STANDOFF else s.heading   # the nose is already on it (face_it); it stays there while the drone moves
    ex.go(new_lat, new_lon, s.home_amsl + h_new, yaw_rad=hold_yaw(yaw))
    return (f"closer to '{st['noun']}': {d:.0f} m -> {d_new:.0f} m away, {s.rel_alt:.0f} m -> {h_new:.0f} m up, facing it")


def _shown(ex, res, text):
    """The step's result line, then the request that was made (a dry run says it did not send it)."""
    return f"{'dry run, not sent' if res.get('dry_run') else text}{request_line(ex.camera)}"


def _encoded(ex, st, source):
    """Encode a picture of the camera (source "view" or "full") and keep its id for the detect step."""
    res = camera_call(ex.require_camera().encode, source)
    st["image_id"] = res["image_id"]
    t = (res.get("timings_s") or {}).get("encode")
    return _shown(ex, res, f"encoded in {t:.1f} s" if isinstance(t, (int, float)) else "encoded")


def _boxes(res):
    return [(b["x0"], b["y0"], b["x1"], b["y1"]) for b in res.get("boxes", [])]


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _zoom_stages(a, mode="zoom"):
    """The stages of zoom_on (encode what the stream shows, detect the target, zoom on it): every part is a request and a step (the geometry is in
    ducale/geo/zoom.py). mode "track" is the plan of `track`: the same two first steps (on the largest match, not on every match), then
    a third that starts following the object and zooms on it as the tracker's first move (ducale/onboard/tracker.py: the tracker looks at the whole
    field of view, so the zoom changes nothing for it, and starting it right after the VLM's answer leaves the least to catch up on); a recorder takes pictures from before the encode request so that the
    tracker can catch up with the object, which moved while the VLM was working. mode "localize" is the plan of `localize`: the same search,
    but instead of zooming a last step computes where each match is on the ground (ducale/geo/geolocate.py): the camera does not move.
    mode "orbit" is `circle the table`: the same, then one more step that orbits around the nearest match's position (the drone flies one lap)."""
    target = a["target"]
    tracking = mode == "track"
    locating = mode in ("localize", "orbit", "closer")

    def look(ex, st, source):
        """Encode a picture of the camera (the current view, or the whole field of view) and remember when, for the tracker's catch-up."""
        ex.require_camera()
        st["t_encode"] = time.time()
        if locating:
            st["pose"] = ex.link.state()                          # where the drone is and how it is turned when the picture is taken
        return _encoded(ex, st, source)

    def grab(ex, st):
        cam = ex.require_camera()
        if not locating:                                          # (localizing, or orbiting, does not move the view: a tracking in progress goes on)
            ex.stop_tracking("another camera command")            # the view is about to move: anything following must let go
        if tracking and not cam.is_dry_run:
            from ..devices.camera import RemoteRecorder
            try:
                cam.track_prepare()                               # the video service collects frames from now on (and says now if it cannot track)
                ex.recorder = st["recorder"] = RemoteRecorder(cam)
            except CameraError as e:                              # (no OpenCV there, camera down...): say it before the VLM's seconds
                if "HTTP 404" in str(e):
                    raise ExecError("the video service has no /track (it is older than the on-board tracker): redeploy it with scripts/deploy.sh video") from None
                raise
        return look(ex, st, "view")                               # what the video stream shows now

    def look_whole(ex, st):
        return look(ex, st, "full")                               # the whole field of view, without moving the camera

    def detect(ex, st, whole=False):
        res = camera_call(ex.require_camera().detect, target, st["image_id"])
        boxes = _boxes(res)
        st["noun"] = res.get("target", target)
        if not boxes and not whole:                               # not in what the stream shows: look in the whole field of view
            st["insert"] = [("look in the whole field of view", look_whole),
                            (f"detect '{target}' in the whole view", lambda ex, st: detect(ex, st, whole=True))]
            return f"no '{st['noun']}' in the current view: looking in the whole field of view{request_line(ex.camera)}"
        if not boxes:
            ex.stop_tracking("nothing found")                     # the recorder of a track plan is of no use any more
            raise ExecError(f"no '{st['noun']}' found, in the current view or in the whole field of view: the view was not moved")
        st["boxes"] = boxes
        if locating:                                              # every match gets a position
            st["box"], st["final"] = None, None
            return _shown(ex, res, f"found {len(boxes)} '{st['noun']}'")
        if tracking:                                              # one object to follow: the biggest match
            st["box"] = max(boxes, key=_area)
            note = ", following the largest" if len(boxes) > 1 else ""
        else:
            st["box"] = zm.enclosing(boxes)                       # every match, in one box
            note = ""
        st["final"] = zm.view_for_box(st["box"])
        return _shown(ex, res, f"found {len(boxes)} '{st['noun']}'{note}")

    stages = [("grab and encode the current view", grab), (f"detect '{target}' in it", detect)]
    if locating:
        stages.append((f"compute where '{target}' is on the ground", _where))
        if mode == "orbit":
            stages.append((f"orbit around '{target}'", _circle))
        elif mode == "closer":
            stages += [(f"turn to face '{target}'", _face_it), (f"get closer to '{target}'", _approach)]
    elif tracking:                                                # the tracker does the zoom, as its first move: it starts on the VLM's box at once
        stages.append((f"start tracking '{target}' and zoom on it", _follow))
    else:
        stages.append((f"zoom the camera on '{target}'", _zoom))
    return stages


def _run_stages(ex, stages):
    """A tool with stages outside a plan (a call made by hand): the stages one after the other, including the ones a stage adds (the search in the whole view)."""
    state, queue, out = {}, list(stages), None
    while queue:
        _, run = queue.pop(0)
        out = run(ex, state)
        queue[0:0] = state.pop("insert", None) or []
    return out


def _runner(stages):
    """The `run` of a tool with stages: the same steps, one after the other."""
    def run(ex, target):
        return _run_stages(ex, stages({"target": target}))
    return run


_zoom_on_stages = partial(_zoom_stages, mode="zoom")
_track_stages = partial(_zoom_stages, mode="track")
_localize_stages = partial(_zoom_stages, mode="localize")
_orbit_object_stages = partial(_zoom_stages, mode="orbit")
_closer_stages = partial(_zoom_stages, mode="closer")


SEARCH_VIEWS = 4              # looks in a search: at the starting heading and after each 90 degrees to the right: the whole circle (the camera sees about 112 degrees)
SEARCH_TURN_DEG = 90.0


def _search_stages(a):
    """`search the person`: look in the whole field of view; if the object is not there, turn right 90 degrees and look again, up to four views; stop as soon as it
    is found (then turn the nose onto it, always); if it never is, turn back to the starting heading and say so. The plan grows as it goes (the steps added after each miss)."""
    target = a["target"]

    def look(ex, st):
        ex.require_camera()
        if "views" not in st:                                     # the first look: where the search started, and nothing may be following while the drone turns
            st["views"], st["heading0"] = 0, ex.link.state().heading
            ex.stop_tracking("searching")
        return _encoded(ex, st, "full")                           # the whole field of view, whatever the zoom

    def turn(ex, st):
        from .flight import _rotate_run
        return _rotate_run(ex, SEARCH_TURN_DEG, "relative")

    def face(ex, st):
        from .flight import _rotate_run
        res = _rotate_run(ex, st["az"], "relative")              # the object's direction from the nose, measured when it was seen: the drone has not moved since
        return f"{res}, facing '{st['noun']}'"

    def back(ex, st):
        from .flight import _rotate_run
        _rotate_run(ex, st["heading0"], "absolute")
        raise ExecError(f"'{st['noun']}' was not found in the whole circle ({SEARCH_VIEWS} views, {SEARCH_TURN_DEG:g} degrees apart): "
                        f"turned back to the starting heading, {st['heading0']:.0f} degrees")

    def detect(ex, st):
        from ..geo import geolocate
        res = camera_call(ex.require_camera().detect, target, st["image_id"])
        boxes = _boxes(res)
        st["noun"] = res.get("target", target)
        st["views"] += 1
        if boxes:                                                 # found: stop looking, then turn the nose onto it (a step of its own)
            box = max(boxes, key=_area)
            az = geolocate.azimuth_of(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
            heading = ex.link.state().heading
            side = "right" if az >= 0 else "left"
            st["az"] = az
            st["insert"] = [(f"turn {side} {abs(az):.0f}° to face '{st['noun']}'", face)]
            return _shown(ex, res, f"found {len(boxes)} '{st['noun']}' {abs(az):.0f}° to the {side} of the nose, heading {heading:.0f}° "
                                  f"(view {st['views']} of {SEARCH_VIEWS}): turning to face it")
        if st["views"] < SEARCH_VIEWS:
            st["insert"] = [(f"turn right {SEARCH_TURN_DEG:g}°", turn), ("grab and encode the whole field of view", look),
                            (f"detect '{target}' in it", detect)]
            return _shown(ex, res, f"no '{st['noun']}' in view {st['views']} of {SEARCH_VIEWS}: turning right {SEARCH_TURN_DEG:g}° to look again")
        st["insert"] = [("turn back to the starting heading", back)]
        return _shown(ex, res, f"no '{st['noun']}' in view {st['views']} of {SEARCH_VIEWS}: not in the whole circle")

    return [("grab and encode the whole field of view", look), (f"detect '{target}' in it", detect)]


_zoom_on_run, _track_run, _localize_run, _orbit_object_run, _closer_run, _search_run = (
    _runner(f) for f in (_zoom_on_stages, _track_stages, _localize_stages, _orbit_object_stages, _closer_stages, _search_stages))



def _stop_track_run(ex):
    target = ex.stop_tracking("asked to stop")
    return f"stopped tracking '{target}'" if target else "was not tracking anything"


def _ask_vlm_check(sim, a, lim):
    q = a["question"].strip()
    if not q or len(q) > 300:
        return "the question must be 1-300 characters"
    if not QUESTION_RE.match(q):
        return "the question must start with a letter or a digit and not contain ; or control characters"


def _ask_vlm_run(ex, question):
    cam = ex.require_camera()
    res = camera_call(cam.query, question)
    if res.get("dry_run"):
        return f"dry run, not sent{request_line(cam)}"
    lines = [res.get("answer", "").strip() or "(no answer)"]
    timing = _timing_line(res.get("timings_s"))
    if timing:
        lines.append(timing)                               # where the time went: image encoding, the question
    if getattr(cam, "is_dry_run", False):
        lines.append(f"$ {cam.last_curl}")
    return "\n      ".join(lines)


def _timing_line(timings):
    """{'snapshot': .1, 'encode': 1.8, 'query': 1.1, 'total': 3.1} -> 'encode 1.8 s · query 1.1 s · total 3.1 s' (the snapshot, 0.1 s, is only in the total)"""
    if not isinstance(timings, dict):
        return ""
    parts = [f"{k} {timings[k]:.1f} s" for k in ("encode", "query", "total")
             if isinstance(timings.get(k), (int, float)) and not isinstance(timings.get(k), bool)]
    return " · ".join(parts)


register(Tool("zoom_on", "camera", "find TARGET with the VLM and zoom on it", (Arg("target", str),),
              text("zoomon", "zoom_on", "target", "zoomon TARGET"), lambda a: f"zoom camera on '{a['target']}'",
              run=_zoom_on_run, check=_zoom_on_check, stages=_zoom_on_stages,
              notes="TARGET is an **English** noun phrase, always `the ...`; French prompts are no longer trained (v22 is English only). "
                    "Nothing found: the camera view is not moved",
              examples=(("zoom on the shoes", "zoomon the shoes"), ("zoom sur les fleurs", "zoomon the flowers"))))
register(Tool("track", "camera", "find TARGET with the VLM, zoom on it, and keep the camera crop on it as it moves", (Arg("target", str),),
              text("track", "track", "target", "track TARGET"), lambda a: f"track '{a['target']}' with the camera",
              run=_track_run, check=_zoom_on_check, stages=_track_stages,
              notes="TARGET is an **English** noun phrase, always `the ...` (French prompts are no longer trained). Follows the "
                    "largest match with an OpenCV tracker until `untrack`, another camera command, or the object is lost. It moves the "
                    "camera crop only, never the drone",
              examples=(("track the person", "track the person"), ("suis la voiture", "track the car"),
                        ("follow the bike", "track the bike"))))
register(Tool("localize", "camera", "find TARGET with the VLM and compute its GPS position (flat ground, camera tilted 20 degrees down)",
              (Arg("target", str),), text("localize", "localize", "target", "localize TARGET"),
              lambda a: f"locate '{a['target']}' on the ground", run=_localize_run, check=_zoom_on_check, stages=_localize_stages,
              needs_airborne=True, needs_telemetry=True,
              notes="TARGET is an **English** noun phrase, always `the ...`. The position comes from the pixel where the object touches the ground (the "
                    "middle of the bottom edge of its box), the camera's intrinsics and mount (`ducale/geo/camera_model.json`), the drone's GNSS position, "
                    "height above home and attitude, assuming a flat ground at home's height. The camera does not move. Several matches: the nearest "
                    "and up to four more, each with its distance, bearing and an uncertainty (about a metre or two close to the drone, more toward "
                    "the horizon)",
              examples=(("localize the person", "localize the person"), ("what is the person GPS", "localize the person"),
                        ("donne la position GPS de la voiture", "localize the car"))))
register(Tool("orbit_object", "camera", "find TARGET with the VLM, compute its GPS position, and orbit it for one lap",
              (Arg("target", str),), text("circle", "orbit_object", "target", "circle TARGET"),
              lambda a: f"orbit around '{a['target']}'", run=_orbit_object_run, check=_zoom_on_check, stages=_orbit_object_stages,
              needs_airborne=True, needs_telemetry=True, moves_vehicle=True,
              notes="TARGET is an **English** noun phrase, always `the ...`. Encodes the current view (the whole field of view if it is not there), "
                    "finds the object, computes its position on a flat ground like `localize` (camera 20 degrees down, drone height above home), then orbits around the "
                    "nearest match: the radius is the drone's distance from it, same altitude, one lap, then it holds. Not found, or not placeable: nothing flies. "
                    "`orbit LAT LON` is the same orbit around coordinates you give",
              examples=(("orbit around the table", "circle the table"), ("fais le tour de la voiture", "circle the car"),
                        ("circle around the person", "circle the person"))))
register(Tool("closer", "camera", "find TARGET with the VLM, compute its GPS position, and fly half the way to it (half the distance, half the height)",
              (Arg("target", str),), text("closer", "closer", "target", "closer TARGET"),
              lambda a: f"get closer to '{a['target']}' (half the distance and the height)", run=_closer_run, check=_zoom_on_check, stages=_closer_stages,
              needs_airborne=True, needs_telemetry=True, moves_vehicle=True,
              notes="TARGET is an **English** noun phrase, always `the ...`. Finds the object and computes its position like `localize`, then flies to the point "
                    "half way (half the horizontal distance), at half the height, turning to face the object. Limits: never lower than 5 m above home (a "
                    "drone that is already lower keeps its height, it never climbs) and never nearer than 3 m to the object. Not found, not placeable, or "
                    "already as close as allowed: nothing flies. The distance depends on the position estimate (flat ground, a metre or two of error)",
              examples=(("get closer to the man", "closer the man"), ("rapproche-toi de la voiture", "closer the car"),
                        ("approach the tree", "closer the tree"))))
register(Tool("search", "camera", "look for TARGET in the whole field of view, turning right 90 degrees up to three times; turn the nose onto it, or turn back",
              (Arg("target", str),), text("search", "search", "target", "search TARGET"),
              lambda a: f"search for '{a['target']}', turning right if needed", run=_search_run, check=_zoom_on_check, stages=_search_stages,
              needs_airborne=True, needs_telemetry=True, moves_vehicle=True,
              notes="TARGET is an **English** noun phrase, always `the ...`. Looks in the whole field of view (about 112 degrees wide); if the object is not there, "
                    "turns right 90 degrees in place and looks again, four views in all (the whole circle). Stops as soon as it finds the object, then turns the nose onto it (a last step). "
                    "Never found: turns back to the starting heading and the plan stops. The drone only turns, it never moves from its place. "
                    "For a question (\"is there a person?\") use `vlm`; for a position, `localize`",
              examples=(("look for the person", "search the person"), ("cherche la voiture", "search the car"),
                        ("search for the table", "search the table"))))
register(Tool("stop_track", "camera", "stop following the tracked object", (),
              noargs("untrack"), lambda a: "stop tracking", run=_stop_track_run,
              notes="Does nothing if nothing is being tracked. The camera stays where it is",
              examples=(("stop tracking", "untrack"), ("arrête le suivi", "untrack"))))


def _vlm_compact():
    """`vlm QUESTION`. The models up to v11 wrote `see QUESTION`: it is still understood (and never written), so they keep working until retrained."""
    c = text("vlm", "ask_vlm", "question", "vlm QUESTION")
    return Compact(("vlm", "see"), c.usage, c.encode, c.decode)


register(Tool("ask_vlm", "camera", "ask the VLM a question about what the camera sees", (Arg("question", str),),
              _vlm_compact(), lambda a: f"vlm query: {a['question']}",
              run=_ask_vlm_run, check=_ask_vlm_check,
              notes="QUESTION is **English** (the VLM is English only; French prompts are no longer trained); the answer is one "
                    "short sentence about what the video stream shows right now (the current crop). Not for the drone's own state: that is `q`",
              examples=(("describe the scene", "vlm describe the scene"), ("what is the man doing?", "vlm what is the man doing"),
                        ("combien y a-t-il de chaises ?", "vlm how many chairs are there"))))
