"""How a turn is put into words: the plan line as it goes ("Turning 90° right…"), the sentence a finished step leaves in the
transcript ("I moved forward 10 m"), and how long it took. Plain functions on strings and dicts, no textual."""
import re

# The grey line of the running step, with a blinking ● at the start of the line, names what is going on ("Taking off…", with [37%] when the step can tell
# how far it is). When the step is done the line is replaced by its result sentence with a solid ● ("Took off, now at 5.0 m"). Only for a tool that is a single
# step; a tool with stages (zoom on an object...) keeps its stage lines.
DOING = {"orbit": "Orbiting around {t}", "approach": "Getting closer to {t}"}      # the target without its quotes; every other step says its plan line as it goes: "Taking off to 5 m…"

GERUNDS = {"take": "Taking", "move": "Moving", "turn": "Turning", "face": "Facing", "zoom": "Zooming", "go": "Going", "set": "Setting", "look": "Looking",
           "read": "Reading", "stop": "Stopping", "track": "Tracking", "hold": "Holding", "return": "Returning", "land": "Landing", "disarm": "Disarming",
           "arm": "Arming", "orbit": "Orbiting", "get": "Getting", "locate": "Locating", "search": "Searching", "grab": "Grabbing", "detect": "Detecting",
           "compute": "Computing", "find": "Finding", "start": "Starting", "encode": "Encoding", "fly": "Flying", "climb": "Climbing", "rotate": "Rotating",
           "change": "Changing", "send": "Sending", "wait": "Waiting", "approach": "Approaching", "follow": "Following"}


def ongoing(text):
    """A plan line as what is going on now: "turn 90° right" -> "Turning 90° right", "move backwards 50 m" -> "Moving backwards 50 m"."""
    first, _, rest = text.partition(" ")
    if first == "vlm":                                           # "vlm query: what is that"
        return "Asking the VLM:" + rest.partition(":")[2] if ":" in rest else "Asking the VLM"
    word = GERUNDS.get(first.lower())
    if word is None:                                             # a verb not in the table: the usual rules, else the line as it is
        w = first.lower()
        if not w.isalpha() or len(w) < 3:
            return text[:1].upper() + text[1:]
        word = (w[:-1] if w.endswith("e") and not w.endswith("ee") else w) + "ing"
        word = word[:1].upper() + word[1:]
    second, _, tail = rest.removeprefix("and ").partition(" ") if rest.startswith("and ") else ("", "", "")
    if second.lower() in GERUNDS:                                # "grab and encode the view" -> "Grabbing and encoding the view"
        return f"{word} and {GERUNDS[second.lower()].lower()} {tail}".rstrip()
    return f"{word} {rest}".rstrip()


def duration(secs):
    """3s, 1m 05s, 1h 02m: how long a turn has been running."""
    secs = int(secs)
    if secs < 60:
        return f"{secs}s"
    if secs < 3600:
        return f"{secs // 60}m {secs % 60:02d}s"
    return f"{secs // 3600}h {secs % 3600 // 60:02d}m"


SAY_RULES = (                                    # (regex on the step's result, sentence) for the results that read badly as they are: first person, one fact
    (r"^armed$", lambda m: "I armed the motors"),
    (r"^disarmed$", lambda m: "I disarmed the motors"),
    (r"^landed$", lambda m: "I landed"),
    (r"^landed at home$", lambda m: "I flew back to the launch point and landed"),
    (r"^holding position$", lambda m: "I am holding position"),
    (r"^moved (.*)$", lambda m: f"I moved {m.group(1)}"),                                  # "I moved backwards 50 m", "I moved forward 10 m and up 5 m"
    (r"^flew to (.*)$", lambda m: f"I flew to {m.group(1)}"),
    (r"^altitude changed to (.*)$", lambda m: f"I changed the altitude to {m.group(1)}"),
    (r"^heading (\d+) deg \((\w+)\)$", lambda m: f"I turned: I now face {m.group(1)}° ({m.group(2)})"),
    (r"^speed ([\d.]+) m/s$", lambda m: f"I set the speed to {m.group(1)} m/s"),
    (r"^zoom x([\d.]+)$", lambda m: f"I zoomed the camera to x{m.group(1)}"),
    (r"^looking (up|down|center)\b", lambda m: f"I moved the camera view {m.group(1)}"),
    (r"^zoomed on '(.*)' \(zoom x([\d.]+)\)", lambda m: f"I zoomed on the {m.group(1)} (x{float(m.group(2)):g})"),
    (r"^found (\d+) '(.*)'", lambda m: f"I found {m.group(1)} {m.group(2)} in the view"),
    (r"^closer to '(.*)': (.*)$", lambda m: f"I got closer to {m.group(1)}: {m.group(2)}"),
    (r"^orbited ([\d.\-]+), ([\d.\-]+): (\d+) laps? in (\d+) s", lambda m: f"I flew {m.group(3)} lap around {m.group(1)}, {m.group(2)} in {m.group(4)} s and I am holding position"),
    (r"^following '(.*)' with ", lambda m: f"I am following {m.group(1)} with the camera"),
    (r"^stopped tracking '(.*)'", lambda m: f"I stopped tracking {m.group(1)}"),
    (r"^was not tracking anything", lambda m: "I was not tracking anything"),
)
ANSWER_RULES = (                                 # the telemetry answers (not the VLM's, which are free text)
    (r"^battery (.*?)(?:, ([\d.]+) V)?$", lambda m: f"The battery is at {m.group(1)}" + (f" ({m.group(2)} V)" if m.group(2) else "")),
    (r"^([\d.\-]+) m above home", lambda m: f"I am flying {m.group(1)} m above home"),
    (r"^GPS ([\d.\-]+), ([\d.\-]+), (\d+) satellites", lambda m: f"I am at {m.group(1)}, {m.group(2)} ({m.group(3)} satellites)"),
    (r"^([\d.]+) m/s ground speed$", lambda m: f"I am going {m.group(1)} m/s"),
    (r"^(\d+) deg \((\w+)\)$", lambda m: f"I am facing {m.group(1)}° ({m.group(2)})"),
    (r"^(armed|disarmed)$", lambda m: f"The motors are {m.group(1)}"),
    (r"^(\d+) m from home$", lambda m: f"I am {m.group(1)} m from home"),
)


def say(step):
    """The sentence a finished step leaves in the transcript ('' = nothing: a working stage such as encoding the view)."""
    head = step["result"].split("\n")[0].strip() if step["result"] else ""
    if step.get("answer") and head:
        for pattern, make in ANSWER_RULES:
            m = re.match(pattern, head)
            if m:
                return make(m)
        return head                                              # the answer to a question, as it is
    if head.startswith("encoded in"):
        return ""
    if head.startswith("dry run"):
        head = ""
    for pattern, make in SAY_RULES:
        m = re.match(pattern, head)
        if m:
            return make(m)
    if step["text"].startswith("take off") and head.startswith("at "):
        return f"I took off and climbed to {head[3:]}"
    text = head or step["text"]
    return text[:1].upper() + text[1:]
