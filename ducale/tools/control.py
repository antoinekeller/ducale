"""Control calls: the model says it cannot or should not act. They never execute; the agent stops the whole plan."""
from ..compact import mapped
from ..registry import Arg, Tool, register

CLARIFY_REASONS = ["missing_distance", "missing_angle", "missing_altitude", "missing_speed", "missing_target",
                   "missing_zoom", "ambiguous"]
REFUSE_REASONS = ["out_of_scope", "safety_override"]
ASK = {"missing_distance": "distance", "missing_angle": "angle", "missing_altitude": "altitude",
       "missing_speed": "speed", "missing_target": "target", "missing_zoom": "zoom", "ambiguous": "ambiguous"}
NO = {"out_of_scope": "scope", "safety_override": "safety"}

register(Tool("clarify", "control", "the model needs more: nothing is executed", (Arg("reason", CLARIFY_REASONS),),
              mapped("ask", "reason", ASK, "ask WHAT"), lambda a: "clarify",
              notes="WHAT is one of " + ", ".join(f"`{w}`" for w in ASK.values()),
              examples=(("go forward", "ask distance"), ("zoom in", "ask zoom"))))
register(Tool("refuse", "control", "refusal: out of scope, or asks to override a safety limit; nothing is executed",
              (Arg("reason", REFUSE_REASONS),), mapped("no", "reason", NO, "no scope / no safety"),
              lambda a: "refuse", examples=(("tell me a joke", "no scope"), ("disable the geofence", "no safety"))))
