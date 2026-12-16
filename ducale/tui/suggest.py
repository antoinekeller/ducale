"""Prompt suggestions: what the pilot will most likely want to type next, from the vehicle state and the last calls.

Pure rules, no model. Every sentence is one the command model parses reliably. The TUI shows it as the grey
placeholder of the empty prompt; Tab accepts it, Enter never runs it.
"""

LOW_BATTERY = 30


def _target(call):
    t = (call.get("args") or {}).get("target")
    return t if isinstance(t, str) and t.strip() else None


def suggest(state, last_calls=(), last_prompt=""):
    """One sentence, or None. state: a link State or None; last_calls: the decoded calls of the last turn."""
    out = _rule(state, list(last_calls or ()))
    if out and out.strip().lower() == (last_prompt or "").strip().lower():
        return None                                    # never what was just typed
    return out


def _rule(state, calls):
    if state is None:
        return None
    fns = [c.get("fn") for c in calls]
    if "land" in fns or "disarm" in fns:
        return None
    airborne = bool(state.airborne)
    if not airborne:
        return "take off 5m" if not calls else None
    if 0 <= state.battery_pct < LOW_BATTERY and "rtl" not in fns:
        return "return to home"
    if not calls:
        return "describe the scene"
    last = calls[-1]
    fn, target = last.get("fn"), _target(last)
    if fn == "rtl":
        return None
    if fn == "zoom_on" and target:
        return f"track {target}"
    if fn == "localize" and target:
        return f"orbit around {target}"
    if fn == "track" and target:
        return f"get closer to {target}"
    if fn == "closer" and target:
        return f"orbit around {target}"
    if fn == "orbit_object":
        return "return to home"
    if fn == "search" and target:
        return f"zoom on {target}"
    if fn == "ask_vlm":
        return "zoom x2"
    return "describe the scene"
