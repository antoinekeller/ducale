"""The command language: validation of {"calls": [...]} and the compact text the model writes.

The LLM output is {"calls": [{"fn": ..., "args": {...}}, ...]}. All values are SI (metres, m/s, degrees); body-frame
offsets are forward/right/up. Which functions exist, their arguments and their compact spelling all come from the tool
registry (ducale/tools/); this module is the generic engine over it. The validator is the first deterministic gate;
flight-state, geofence and range checks belong to the safety gate that sits after it.

Compact format, calls separated by ';', about 4x fewer tokens than JSON:   takeoff 15;mv 10 0 0;rot -90
"""
import json

from .registry import TOOLS, VERBS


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
        tool = TOOLS.get(c["fn"])
        if tool is None:
            errors.append(f"call {i}: unknown fn {c['fn']!r}")
            continue
        spec = {a.name: a.spec for a in tool.args}
        args = c["args"]
        if not isinstance(args, dict) or set(args) != set(spec):
            errors.append(f"call {i}: args must be exactly {sorted(spec)}")
            continue
        for k, s in spec.items():
            if not _ok(args[k], s):
                errors.append(f"call {i}: bad {k}={args[k]!r}")
    return errors


def encode(calls):
    out = []
    for c in calls:
        tool = TOOLS.get(c["fn"])
        if tool is None:
            raise ValueError(f"cannot encode {c['fn']!r}")
        out.append(tool.compact.encode(c["args"]))
    return ";".join(out)


def decode(text):
    """Compact text -> {"calls": [...]}. Raises ValueError on anything malformed."""
    calls = []
    for part in text.strip().split(";"):
        t = part.split()
        if not t:
            raise ValueError("empty call")
        verb, rest = t[0], t[1:]
        tool = VERBS.get(verb)
        if tool is None:
            raise ValueError(f"unknown verb {verb!r}")
        calls.append({"fn": tool.name, "args": tool.compact.decode(verb, rest)})
    return {"calls": calls}


def parse(raw):
    """A model's answer -> (calls, error). Accepts the compact format, or JSON typed by hand."""
    try:
        obj = json.loads(raw) if raw.startswith("{") else decode(raw)
    except ValueError as e:  # JSONDecodeError is a ValueError
        return None, f"model output is malformed ({e})"
    errs = validate_calls(obj)
    return (None, "model output fails the schema: " + "; ".join(errs)) if errs else (obj["calls"], None)
