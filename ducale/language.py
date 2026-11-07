"""Function-calling schema for the drone command LLM, plus a strict validator.

The LLM output is always {"calls": [{"fn": ..., "args": {...}}, ...]}.
All values are SI (metres, m/s, degrees). Body-frame offsets: forward/right/up.
The validator is the first deterministic gate; flight-state, geofence and
range checks belong in the executor that sits after it.
"""

QUERY_WHAT = [
    "gps", "altitude", "battery", "speed", "heading",
    "flight_mode", "home_distance", "armed",
]
CLARIFY_REASONS = [
    "missing_distance", "missing_angle", "missing_altitude",
    "missing_speed", "missing_target", "missing_zoom", "ambiguous",
]
REFUSE_REASONS = ["out_of_scope", "safety_override"]

# fn -> {arg: type or tuple of allowed types / allowed values list}
SCHEMA = {
    "arm": {},
    "disarm": {},
    # alt_m None means "use the autopilot default (PX4 MIS_TAKEOFF_ALT)"
    "takeoff": {"alt_m": (float, type(None))},
    "land": {},
    "rtl": {},
    "hover": {},
    "move_relative": {"forward_m": float, "right_m": float, "up_m": float},
    # alt_m None means "keep current altitude"
    "goto_gps": {"lat": float, "lon": float, "alt_m": (float, type(None))},
    "set_altitude": {"alt_m": float},
    # mode "relative": positive = clockwise; "absolute": 0=north, 90=east
    "rotate": {"yaw_deg": float, "mode": ["relative", "absolute"]},
    "set_speed": {"mps": float},
    # camera (Jetson video API): zoom level 1 = whole sensor; zoom_on target is ENGLISH noun phrase
    "zoom": {"level": float},
    "zoom_on": {"target": str},
    "query": {"what": QUERY_WHAT},
    "clarify": {"reason": CLARIFY_REASONS},
    "refuse": {"reason": REFUSE_REASONS},
}


def _ok(value, spec):
    if isinstance(spec, list):
        return value in spec
    types = spec if isinstance(spec, tuple) else (spec,)
    if isinstance(value, bool):
        return False
    if float in types and isinstance(value, int):
        return True
    return isinstance(value, types)


def validate_calls(obj):
    """Return a list of error strings; empty means valid."""
    if not isinstance(obj, dict) or set(obj) != {"calls"}:
        return ["top level must be {'calls': [...]}"]
    calls = obj["calls"]
    if not isinstance(calls, list) or not calls:
        return ["'calls' must be a non-empty list"]
    errors = []
    for i, c in enumerate(calls):
        if not isinstance(c, dict) or set(c) != {"fn", "args"}:
            errors.append(f"call {i}: needs exactly fn and args")
            continue
        spec = SCHEMA.get(c["fn"])
        if spec is None:
            errors.append(f"call {i}: unknown fn {c['fn']!r}")
            continue
        args = c["args"]
        if not isinstance(args, dict) or set(args) != set(spec):
            errors.append(f"call {i}: args must be exactly {sorted(spec)}")
            continue
        for k, s in spec.items():
            if not _ok(args[k], s):
                errors.append(f"call {i}: bad {k}={args[k]!r}")
    return errors


# ---------------------------------------------------------------- compact wire format
# The model emits this instead of JSON (about 4x fewer tokens); decode() turns it back into
# the canonical {"calls": [...]} structure that validate_calls and the executor use.
#   takeoff 15;mv 10 0 0;rot -90      calls are separated by ';'
_NOARG = ["arm", "disarm", "land", "rtl", "hover"]
_ASK = {"missing_distance": "distance", "missing_angle": "angle", "missing_altitude": "altitude",
        "missing_speed": "speed", "missing_target": "target", "missing_zoom": "zoom",
        "ambiguous": "ambiguous"}
_NO = {"out_of_scope": "scope", "safety_override": "safety"}


def _fmt(x):
    s = f"{x:.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _num(tok):
    v = float(tok)
    return int(v) if v.is_integer() else v


def encode(calls):
    out = []
    for c in calls:
        fn, a = c["fn"], c["args"]
        if fn in _NOARG:
            out.append(fn)
        elif fn == "takeoff":
            out.append("takeoff" if a["alt_m"] is None else f"takeoff {_fmt(a['alt_m'])}")
        elif fn == "move_relative":
            out.append(f"mv {_fmt(a['forward_m'])} {_fmt(a['right_m'])} {_fmt(a['up_m'])}")
        elif fn == "goto_gps":
            alt = "-" if a["alt_m"] is None else _fmt(a["alt_m"])
            out.append(f"goto {_fmt(a['lat'])} {_fmt(a['lon'])} {alt}")
        elif fn == "set_altitude":
            out.append(f"alt {_fmt(a['alt_m'])}")
        elif fn == "rotate":
            out.append(f"{'rot' if a['mode'] == 'relative' else 'face'} {_fmt(a['yaw_deg'])}")
        elif fn == "set_speed":
            out.append(f"speed {_fmt(a['mps'])}")
        elif fn == "zoom":
            out.append(f"zoom {_fmt(a['level'])}")
        elif fn == "zoom_on":
            if ";" in a["target"] or "\n" in a["target"]:
                raise ValueError("zoom_on target cannot contain ';' or newlines")
            out.append(f"zoomon {a['target']}")
        elif fn == "query":
            out.append(f"q {a['what']}")
        elif fn == "clarify":
            out.append(f"ask {_ASK[a['reason']]}")
        elif fn == "refuse":
            out.append(f"no {_NO[a['reason']]}")
        else:
            raise ValueError(f"cannot encode {fn!r}")
    return ";".join(out)


def decode(text):
    """Compact text -> {"calls": [...]}. Raises ValueError on anything malformed."""
    calls = []
    for part in text.strip().split(";"):
        t = part.split()
        if not t:
            raise ValueError("empty call")
        verb, rest = t[0], t[1:]

        def need(n):
            if len(rest) != n:
                raise ValueError(f"{verb} takes {n} argument(s), got {len(rest)}")

        if verb in _NOARG:
            need(0)
            calls.append({"fn": verb, "args": {}})
        elif verb == "takeoff":
            if len(rest) > 1:
                raise ValueError(f"takeoff takes 0 or 1 argument(s), got {len(rest)}")
            calls.append({"fn": "takeoff", "args": {"alt_m": _num(rest[0]) if rest else None}})
        elif verb == "mv":
            need(3)
            f, r, u = (_num(x) for x in rest)
            calls.append({"fn": "move_relative", "args": {"forward_m": f, "right_m": r, "up_m": u}})
        elif verb == "goto":
            need(3)
            calls.append({"fn": "goto_gps", "args": {
                "lat": _num(rest[0]), "lon": _num(rest[1]), "alt_m": None if rest[2] == "-" else _num(rest[2])}})
        elif verb == "alt":
            need(1)
            calls.append({"fn": "set_altitude", "args": {"alt_m": _num(rest[0])}})
        elif verb in ("rot", "face"):
            need(1)
            calls.append({"fn": "rotate", "args": {
                "yaw_deg": _num(rest[0]), "mode": "relative" if verb == "rot" else "absolute"}})
        elif verb == "speed":
            need(1)
            calls.append({"fn": "set_speed", "args": {"mps": _num(rest[0])}})
        elif verb == "zoom":
            need(1)
            calls.append({"fn": "zoom", "args": {"level": _num(rest[0])}})
        elif verb == "zoomon":
            if not rest:
                raise ValueError("zoomon needs a target")
            calls.append({"fn": "zoom_on", "args": {"target": " ".join(rest)}})  # rest of the call, as text
        elif verb == "q":
            need(1)
            calls.append({"fn": "query", "args": {"what": rest[0]}})
        elif verb in ("ask", "no"):
            need(1)
            table = _ASK if verb == "ask" else _NO
            reason = {v: k for k, v in table.items()}.get(rest[0])
            if reason is None:
                raise ValueError(f"unknown {verb} reason {rest[0]!r}")
            calls.append({"fn": "clarify" if verb == "ask" else "refuse", "args": {"reason": reason}})
        else:
            raise ValueError(f"unknown verb {verb!r}")
    return {"calls": calls}
