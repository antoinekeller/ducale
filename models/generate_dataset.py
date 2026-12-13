"""Generate (prompt -> JSON calls) pairs for drone function-calling fine-tuning.

Labels are produced by construction (the same random values render both the
prompt and the label), so they cannot drift from the text.

Split hygiene: every template list is split by index. Templates with
index % 4 == 3 are used ONLY for the test set, so test measures generalisation
to unseen phrasings, not just unseen numbers. Val uses the train templates.

Usage: python generate_dataset.py [--out data] [--train 20000] [--val 1000] [--test 1000]
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the ducale package (command language): the repo root, or beside these scripts on the GPU box

from ducale.language import encode, validate_calls

SYSTEM = "Drone command parser."

# ----------------------------------------------------------------- helpers


def pick(rng, items, pool):
    """Choose from items using the train (idx%4!=3) or test (idx%4==3) subset."""
    assert len(items) >= 4
    idx = [i for i in range(len(items)) if (i % 4 == 3) == (pool == "test")]
    return items[rng.choice(idx)]


def grow(items, new):
    """Append `new` phrasings so that every one lands on a train index (pick() never trains on index % 4 == 3, which silently kept natural
    phrasings such as "stay here" or "recule" out of training); a test-only slot gets a copy of an earlier item."""
    out = list(items)
    for x in new:
        while len(out) % 4 == 3:
            out.append(out[len(out) - 4])
        out.append(x)
    return out


def num(x):
    """Canonical JSON number: int if integral, else 2 decimals."""
    x = round(x, 2)
    return int(x) if x == int(x) else x


WORDS = {
    "en": "zero one two three four five six seven eight nine ten".split(),
    "fr": "zéro un deux trois quatre cinq six sept huit neuf dix".split(),
}


def val_text(rng, v, lang):
    if float(v).is_integer() and 1 <= v <= 10 and rng.random() < 0.12:
        return WORDS[lang][int(v)]
    s = str(int(v)) if float(v).is_integer() else str(v)
    return s.replace(".", ",") if lang == "fr" and rng.random() < 0.5 else s


def quantity(rng, lang, units, scale):
    """units: list of (name, factor_to_SI, lo, hi). Returns (text, si_value)."""
    name, f, lo, hi = rng.choice(units)
    v = rng.randint(lo, hi)
    if name in ("m", "meters", "metres", "mètres") and rng.random() < 0.3:
        v = rng.randint(hi, hi * 8)  # 3-digit values too: the model must copy them, not truncate
    if rng.random() < 0.1 and v < hi:
        v += 0.5
    txt = val_text(rng, v, lang)
    sep = rng.choice(["", " ", " "]) if len(name) <= 3 else " "
    return f"{txt}{sep}{name}", num(v * f)


DIST_UNITS = {
    "en": [("m", 1, 1, 60)] * 5 + [("meters", 1, 1, 60), ("metres", 1, 1, 60),
                                    ("cm", 0.01, 20, 500)],
    "fr": [("m", 1, 1, 60)] * 5 + [("mètres", 1, 1, 60), ("metres", 1, 1, 60),
                                    ("cm", 0.01, 20, 500)],
}
ALT_UNITS = {
    "en": [("m", 1, 2, 120)] * 5 + [("meters", 1, 2, 120), ("metres", 1, 2, 120)],
    "fr": [("m", 1, 2, 120)] * 5 + [("mètres", 1, 2, 120), ("metres", 1, 2, 120)],
}
SPEED_UNITS = [("m/s", 1, 1, 15)] * 4 + [("km/h", 1 / 3.6, 3, 50)]

DIRS = {  # key -> ((fwd,right,up) sign vector, {lang: words})
    "forward": ((1, 0, 0), {"en": ["forward", "ahead", "forwards", "straight ahead"],
                            "fr": ["en avant", "devant", "tout droit"]}),
    "backward": ((-1, 0, 0), {"en": ["backward", "back", "backwards"],
                              "fr": ["en arrière", "vers l'arrière", "derrière"]}),
    "left": ((0, -1, 0), {"en": ["left", "to the left"], "fr": ["à gauche", "vers la gauche"]}),
    "right": ((0, 1, 0), {"en": ["right", "to the right"], "fr": ["à droite", "vers la droite"]}),
    "up": ((0, 0, 1), {"en": ["up", "upwards"], "fr": ["vers le haut", "en hauteur"]}),
    "down": ((0, 0, -1), {"en": ["down", "downwards"], "fr": ["vers le bas", "plus bas"]}),
}

# ---------------------------------------------------------------- templates
# Each list needs >= 4 entries (index%4==3 are test-only).

T_MOVE = {
    "en": ["go {dir} by {d}", "move {d} {dir}", "fly {dir} {d}", "move {dir} {d}",
           "go {d} {dir}", "{d} {dir}", "translate {dir} for {d}", "shift {dir} by {d}",
           "head {dir} {d}", "advance {d} {dir}", "I need you to go {dir} {d}",
           "can you move {dir} about {d}"],
    "fr": ["déplace-toi de {d} {dir}", "bouge de {d} {dir}", "va {dir} de {d}", "fais {d} {dir}",
           "décale-toi {dir} de {d}", "vole {dir} sur {d}", "avance de {d} {dir}",
           "{d} {dir} stp", "je veux que tu ailles {dir} de {d}"],
}

# Verbs that imply the direction themselves ("avance de 5 m", "back up 5 m").
T_MOVE_VERB = {
    "forward": {"en": ["advance {d}", "go straight {d}", "proceed {d}", "move ahead {d}", "push on for {d}",
                       "step forward {d}"],
                "fr": ["avance de {d}", "avance {d}", "avance-toi de {d}", "progresse de {d}",
                       "va tout droit sur {d}", "fais {d} en avant"]},
    "backward": {"en": ["back up {d}", "reverse {d}", "retreat {d}", "go in reverse {d}", "back off {d}",
                        "step back {d}"],
                 "fr": ["recule de {d}", "recule {d}", "recule-toi de {d}", "fais marche arrière de {d}",
                        "repars en arrière de {d}", "fais {d} en marche arrière"]},
    "up": {"en": ["ascend {d}", "climb by {d}", "rise by {d}", "gain {d} of height", "go higher by {d}",
                  "lift {d}"],
           "fr": ["monte de {d}", "gagne {d} de hauteur", "élève-toi de {d}", "prends {d} de hauteur",
                  "grimpe de {d}", "monte-moi de {d}"]},
    "down": {"en": ["descend {d}", "drop {d}", "sink {d}", "lower yourself by {d}", "go lower by {d}",
                    "lose {d} of height"],
             "fr": ["descends de {d}", "baisse-toi de {d}", "perds {d} de hauteur", "abaisse-toi de {d}",
                    "redescends de {d}", "descends {d}"]},
    "left": {"en": ["strafe {dir} {d}", "sidestep {dir} {d}", "slide {dir} {d}", "step {dir} {d}",
                    "shift {dir} {d}", "crab {dir} {d}"],
             "fr": ["déplace-toi latéralement {dir} de {d}", "glisse {dir} de {d}", "fais un pas {dir} de {d}",
                    "{dir} de {d}", "tasse-toi {dir} de {d}", "pas chassé {dir} de {d}"]},
}
T_MOVE_VERB["right"] = T_MOVE_VERB["left"]
T_MOVE2 = {  # two axes: {d1}/{dir1} and {d2}/{dir2}
    "en": ["go {dir1} {d1} and {dir2} {d2}", "move {d1} {dir1} and {d2} {dir2}",
           "fly {dir1} by {d1}, then {dir2} by {d2}", "shift {dir1} {d1} and {dir2} {d2}"],
    "fr": ["va {dir1} de {d1} et {dir2} de {d2}", "bouge de {d1} {dir1} et de {d2} {dir2}",
           "déplace-toi {dir1} de {d1} puis {dir2} de {d2}", "décale-toi {dir1} de {d1} et {dir2} de {d2}"],
}
T_TAKEOFF = {
    "en": ["take off to {a}", "takeoff at {a}", "launch and climb to {a}", "lift off, go up to {a}",
           "take off and hover at {a}", "get airborne at {a}",
           # the bare forms: "take off 5m" is how it is said in the field (2026-12-13); without them a development iteration read it as `mv 0 0 -5`
           "take off {a}", "takeoff {a}", "take off by {a}", "take off up to {a}", "take off and rise to {a}", "take off, {a}",
           "lift off to {a}", "launch to {a}", "take off {a} high", "take off to a height of {a}", "go airborne to {a}", "take off at {a} of altitude"],
    "fr": ["décolle à {a}", "décolle et monte à {a}", "envol à {a} d'altitude",
           "décollage à {a}", "prends l'air et monte à {a}",
           "décolle {a}", "décolle de {a}", "décolle jusqu'à {a}", "décolle pour {a} de haut", "envole-toi à {a}", "décolle à une altitude de {a}",
           "décollage {a}", "décolle et monte jusqu'à {a}", "décolle, {a}", "lance le décollage à {a}", "décolle et prends {a} de hauteur"],
}
T_TAKEOFF["en"] = grow(T_TAKEOFF["en"], ["lift off, go up to {a}", "lift off and go up to {a}", "lift off, climb to {a}", "launch, go up to {a}", "take off, go up to {a}",
                                          "get airborne, go up to {a}", "lift off and climb to {a}", "take off and go up to {a}", "lift off, rise to {a}"])
T_MOVE_VERB["up"]["en"] = grow(T_MOVE_VERB["up"]["en"], ["gain {d} of height", "gain {d} of altitude", "gain {d} in height", "go {d} higher", "get {d} higher"])
T_MOVE_VERB["down"]["en"] = grow(T_MOVE_VERB["down"]["en"], ["lose {d} of height", "lose {d} of altitude", "go {d} lower", "get {d} lower"])
T_TAKEOFF0 = {  # no altitude: the autopilot's default takeoff altitude is used
    "en": ["take off", "takeoff", "launch", "lift off", "get airborne", "take off now", "go airborne"],
    "fr": ["décolle", "décollage", "envole-toi", "prends l'air", "décolle maintenant", "lance le décollage"],
}
T_ALT = {
    "en": ["set altitude to {a}", "climb to {a}", "go to {a} altitude", "change your altitude to {a}",
           "fly at {a}", "adjust height to {a}", "maintain {a} of altitude",
           "set your height to {a}", "ascend to {a}", "rise to an altitude of {a}", "hold {a} altitude",
           "go to {a} high", "get to {a} altitude", "take it up to {a}", "bring the altitude to {a}"],
    "fr": ["passe à {a} d'altitude", "monte à {a}", "mets-toi à {a} de hauteur",
           "change d'altitude pour {a}", "vole à {a}",
           "mets-toi à {a} d'altitude", "grimpe à {a}", "règle l'altitude à {a}", "va à {a} d'altitude",
           "place-toi à {a} de haut", "passe à une altitude de {a}", "prends de l'altitude jusqu'à {a}",
           "élève-toi à {a}"],
}
T_ALT["en"] = grow(T_ALT["en"], ["climb up to {a}", "take it up to an altitude of {a}", "go up to {a} altitude", "gain altitude up to {a}", "get up to {a} of altitude"])
T_ALT["fr"] = grow(T_ALT["fr"], ["prends de l'altitude jusqu'à {a}", "prends de la hauteur jusqu'à {a}", "grimpe jusqu'à {a}", "monte jusqu'à {a} d'altitude", "va jusqu'à {a} d'altitude",
                                  "prends de l'altitude pour aller à {a}"])
T_SPEED = {
    "en": ["set speed to {s}", "fly at {s}", "go {s}", "change your speed to {s}",
           "slow down to {s}", "limit speed to {s}", "cruise at {s}"],
    "fr": ["règle la vitesse à {s}", "vole à {s}", "passe à {s}", "change ta vitesse à {s}",
           "ralentis à {s}", "limite ta vitesse à {s}"],
}
T_ROT_REL = {  # {dir_word} resolved per sign; {g} = angle text
    "en": ["turn {side} {g}", "rotate {g} {side}", "yaw {side} by {g}", "spin {g} to the {side}",
           "pivot {side} {g}", "rotate {side} by {g}"],
    "fr": ["tourne de {g} vers la {side}", "pivote de {g} à {side}", "fais une rotation de {g} à {side}",
           "oriente-toi de {g} vers la {side}", "vire de {g} à {side}"],
}
SIDES = {"en": {1: "right", -1: "left"}, "fr": {1: "droite", -1: "gauche"}}
T_ROT_ABS = {
    "en": ["face {c}", "point {c}", "turn to face {c}", "head {c}", "orient yourself {c}"],
    "fr": ["oriente-toi vers le {c}", "regarde vers le {c}", "tourne-toi face au {c}",
           "dirige-toi plein {c}", "mets le cap au {c}"],
}
CARD = {"en": [("north", 0), ("east", 90), ("south", 180), ("west", 270)],
        "fr": [("nord", 0), ("est", 90), ("sud", 180), ("ouest", 270)]}
T_ROT_FIXED = {  # (text list, yaw, mode)
    "en": [("turn around", 180), ("make a u-turn", 180), ("do a 180", 180),
           ("about face", 180), ("do a quarter turn right", 90), ("quarter turn left", -90)],
    "fr": [("fais demi-tour", 180), ("retourne-toi", 180), ("fais un demi-tour", 180),
           ("tourne-toi complètement", 180), ("fais un quart de tour à droite", 90),
           ("quart de tour à gauche", -90)],
}
# "look left" is a turn of the drone (the camera is fixed to it): a quarter turn when no angle is given, unlike "turn left"
# which asks for one. "look up" / "look down" / "look center" move the camera crop (the `look` tool, T_LOOK_VIEW below), not the drone.
T_LOOK = {
    "en": ["look {side}", "look to the {side}", "glance {side}", "look over to the {side}", "look {side} please",
           "take a look {side}", "look towards the {side}", "now look {side}"],
    "fr": ["regarde à {side}", "regarde vers la {side}", "jette un oeil à {side}", "regarde sur ta {side}",
           "tourne la tête à {side}", "regarde à {side} s'il te plaît", "regarde du côté {side_de}", "maintenant regarde à {side}"],
}
T_LOOK_ANGLE = {
    "en": ["look {side} {g}", "look {g} to the {side}", "look {side} by {g}", "look {g} {side}"],
    "fr": ["regarde à {side} de {g}", "regarde de {g} à {side}", "regarde {g} vers la {side}", "regarde à {side}, {g}"],
}
T_LOOK_BEHIND = {
    "en": ["look behind you", "look behind", "look back", "look over your shoulder"],
    "fr": ["regarde derrière toi", "regarde derrière", "regarde en arrière", "jette un oeil derrière toi"],
}
T_GPS = {
    "en": ["go to GPS {lat}, {lon}", "fly to coordinates {lat} {lon}", "navigate to lat {lat} lon {lon}",
           "head to {lat}, {lon}", "goto {lat},{lon}", "fly to position {lat}/{lon}"],
    "fr": ["va aux coordonnées {lat}, {lon}", "rends-toi à {lat} {lon}", "navigue vers lat {lat} lon {lon}",
           "dirige-toi vers {lat}, {lon}", "vole à la position {lat}/{lon}"],
}
T_GPS_ALT = {"en": [" at {a}", " at an altitude of {a}", ", {a} high", " keeping {a} altitude"],
             "fr": [" à {a} d'altitude", " en gardant {a} de hauteur", " à {a} de haut", ", altitude {a}"]}

# Orbit (orbit, compact `orbit LAT LON`): circle around a GPS position; six decimals, as typed ("orbit around 37.411670, -121.998513").
T_ORBIT = {
    "en": ["orbit around {lat}, {lon}", "orbit {lat} {lon}", "circle around {lat}, {lon}", "fly in a circle around {lat} {lon}",
           "do an orbit around GPS {lat}, {lon}", "orbit around coordinates {lat} {lon}", "orbit around lat {lat} lon {lon}",
           "fly circles around position {lat}/{lon}", "start an orbit around {lat}, {lon}", "circle the position {lat}, {lon}",
           "orbit around the point {lat}, {lon}", "go around {lat} {lon} in a circle"],
    "fr": ["orbite autour de {lat}, {lon}", "tourne autour de {lat} {lon}", "fais un cercle autour de {lat}, {lon}",
           "fais une orbite autour des coordonnées {lat} {lon}", "tourne en rond autour de {lat}, {lon}", "orbite autour de lat {lat} lon {lon}",
           "fais le tour de la position {lat}/{lon}", "vole en cercle autour de {lat} {lon}", "lance une orbite autour de {lat}, {lon}",
           "décris un cercle autour du point {lat}, {lon}"],
}


def gen_orbit(rng, lang, pool):
    d = rng.choice([4, 5, 6, 6, 6])
    lat, lon = round(rng.uniform(-60, 60), d), round(rng.uniform(-179, 179), d)
    return pick(rng, T_ORBIT[lang], pool).format(lat=lat, lon=lon), [call("orbit", lat=lat, lon=lon)]


# Orbit around an object (orbit_object, compact `circle the table`): the drone finds it, computes where it is and orbits it. The numbers form (`orbit LAT LON`)
# is gen_orbit; here a noun phrase, as for zoom_on / track / localize (never the drone itself).
T_ORBIT_OBJECT = {
    "en": ["orbit around {t}", "circle around {t}", "fly around {t}", "do a circle around {t}", "orbit {t}", "go around {t} in a circle",
           "fly a circle around {t}", "do an orbit around {t}", "circle {t}", "find {t} and orbit around it", "find {t} and fly around it",
           "make a circle around {t}", "fly in a circle around {t}", "do a lap around {t}", "orbit once around {t}"],
    "fr": ["orbite autour {dt}", "tourne autour {dt}", "fais un cercle autour {dt}", "fais le tour {dt}", "fais une orbite autour {dt}",
           "vole en cercle autour {dt}", "tourne en rond autour {dt}", "trouve {t} et fais le tour", "fais un tour autour {dt}",
           "fais un tour complet autour {dt}", "décris un cercle autour {dt}", "trouve {t} et orbite autour"],
}


def gen_orbit_object(rng, lang, pool):
    global _TAG
    t_txt, label = track_target(rng, lang, pool)
    tag = _TAG
    text = pick(rng, T_ORBIT_OBJECT[lang], pool).format(t=t_txt, dt=fr_de(t_txt))
    _TAG = tag
    return text, [call("orbit_object", target=label)]


# Search (search, compact `search the person`): look in the whole view, turn right 90 degrees and look again until the object is found. Not a question for the VLM
# ("can you spot X?", "is there a X?" stay `vlm`) and not a zoom ("find X and zoom on it" stays `zoomon`). Nouns as for track / localize (never the drone).
T_SEARCH = {
    "en": ["look for {t}", "search for {t}", "search {t}", "look around for {t}", "scan the area for {t}", "try to find {t}", "turn around and look for {t}",
           "keep looking for {t}", "look around and find {t}", "find {t} around you", "hunt for {t}", "check around for {t}", "look everywhere for {t}",
           "go and look for {t}", "start looking for {t}", "search the surroundings for {t}"],
    "fr": ["cherche {t}", "cherche {t} autour de toi", "recherche {t}", "regarde partout pour trouver {t}", "essaie de trouver {t}", "tourne et cherche {t}",
           "cherche {t} en tournant", "balaie la zone pour trouver {t}", "pars à la recherche {dt}", "fais une recherche {dt}", "regarde autour de toi pour trouver {t}",
           "cherche partout {t}", "commence à chercher {t}", "scrute les alentours pour trouver {t}"],
}
# what can follow a search, about the same object ("it" is the object found): (English text, French text, tool)
SEARCH_THEN = [("then orbit around it", "puis fais le tour", "orbit_object"), ("and then circle it", "et ensuite orbite autour", "orbit_object"),
               ("then track it", "puis lance le suivi", "track"), ("and follow it with the camera", "et lance le suivi", "track"),
               ("then zoom on it", "puis zoome dessus", "zoom_on"), ("and zoom in on it", "et zoome dessus", "zoom_on"),
               ("then give me its GPS position", "puis donne la position GPS", "localize"), ("then localize it", "puis localise", "localize")]


def gen_search(rng, lang, pool):
    global _TAG
    t_txt, label = track_target(rng, lang, pool)
    tag = _TAG
    text = pick(rng, T_SEARCH[lang], pool).format(t=t_txt, dt=fr_de(t_txt))
    calls = [call("search", target=label)]
    if rng.random() < 0.3:                                        # a search, then something on what was found
        en, fr, fn = rng.choice(SEARCH_THEN)
        text += " " + (en if lang == "en" else fr)
        calls.append(call(fn, target=label))
    _TAG = tag
    return text, calls


# Get closer (closer, compact `closer the man`): the drone finds the object and flies half the way to it (half the distance and the height). Nouns as for
# track / localize (never the drone). "come closer" alone is not here: it could mean "come to me" (a refusal), see CLARIFY for the bare forms.
T_CLOSER = {
    "en": ["get closer to {t}", "move closer to {t}", "go closer to {t}", "fly closer to {t}", "approach {t}", "get nearer to {t}", "get near {t}",
           "come closer to {t}", "bring the drone closer to {t}", "get a bit closer to {t}", "move in on {t}", "fly toward {t} and get closer",
           "get closer to {t} please", "approach {t} slowly", "go and get closer to {t}", "close in on {t}"],
    "fr": ["rapproche-toi {dt}", "approche-toi {dt}", "rapproche le drone {dt}", "va plus près {dt}", "viens plus près {dt}", "approche-toi un peu {dt}",
           "approche-toi tout près {dt}", "rapproche-toi un peu {dt}", "va te rapprocher {dt}", "vole plus près {dt}", "rapproche-toi tout doucement {dt}",
           "fais-toi plus proche {dt}"],
}


def gen_closer(rng, lang, pool):
    global _TAG
    t_txt, label = track_target(rng, lang, pool)
    tag = _TAG
    text = pick(rng, T_CLOSER[lang], pool).format(t=t_txt, dt=fr_de(t_txt))
    calls = [call("closer", target=label)]
    if rng.random() < 0.25:                                       # a move, then something on the same object ("it")
        en, fr, fn = rng.choice([x for x in SEARCH_THEN if x[2] != "track"])
        text += " " + (en if lang == "en" else fr)
        calls.append(call(fn, target=label))
    _TAG = tag
    return text, calls


# Arming has no tool of its own any more (the user never used it; `takeoff` arms by itself). These sentences used to be `arm`; now the model refuses them
# (`no scope`) instead of guessing: "get ready to fly" read as `takeoff` would make the drone fly. "arm and take off" is a `takeoff`.
ARM_PHRASES = {"en": ["arm", "arm the motors", "arm the drone", "get ready to fly", "arm it", "spin up the motors",
                      "get the drone ready to fly", "prepare to fly", "get ready for flight", "get ready for takeoff", "prepare the drone for flight",
                      "get set to fly", "ready the drone for flight", "prepare for takeoff", "get the motors ready", "make the drone ready to fly",
                      "just arm", "arm now and wait"],
               "fr": ["arme le drone", "arme les moteurs", "arme", "prépare-toi à voler", "active les moteurs",
                      "prépare le drone à voler", "prépare-toi pour le vol", "mets-toi prêt à voler", "prépare le drone pour le vol", "arme-le",
                      "prépare-toi au décollage", "mets le drone en état de voler", "arme maintenant et attends", "prépare les moteurs"]}
ARM_THEN_TAKEOFF = {"en": ["arm the drone and take off", "arm and take off", "arm the motors then lift off", "get ready to fly and take off",
                           "arm, then take off", "prepare for flight then take off"],
                    "fr": ["arme le drone et décolle", "arme puis décolle", "arme les moteurs puis décolle", "prépare-toi à voler et décolle",
                           "arme, puis décolle", "prépare le drone au vol puis décolle"]}


def gen_arm_refused(rng, lang, pool):
    return pick(rng, ARM_PHRASES[lang], pool), [call("refuse", reason="out_of_scope")]


def gen_arm_then_takeoff(rng, lang, pool):
    return pick(rng, ARM_THEN_TAKEOFF[lang], pool), [call("takeoff", alt_m=None)]


SIMPLE = {
    "disarm": {"en": ["disarm", "disarm the motors", "stop the motors", "shut down the motors",
                      "disarm the drone"],
               "fr": ["désarme", "désarme le drone", "coupe les moteurs", "arrête les moteurs",
                      "désarme les moteurs"]},
    "land": {"en": ["land", "land now", "land here", "touch down", "come down and land",
                    "set it down", "put the drone on the ground"],
             "fr": ["atterris", "atterris maintenant", "pose-toi", "atterris ici", "pose le drone au sol"]},
    "rtl": {"en": ["return to launch", "come back home", "return home", "rtl", "fly back to the start",
                   "go back to your takeoff point", "come home"],
            "fr": ["retour à la maison", "reviens au point de départ", "rentre à la base", "rtl",
                   "reviens à ton point de décollage"]},
    "hover": {"en": ["hover", "stop", "hold position", "stay here", "freeze", "stop and hover",
                     "hold still"],
              "fr": ["stationnaire", "stop", "garde la position", "reste ici", "ne bouge plus",
                     "arrête-toi et reste en vol stationnaire"]},
}
# natural ways to say "stay" that the template split used to leave out of training (the model guessed `rtl` for them)
SIMPLE["hover"]["en"] = grow(SIMPLE["hover"]["en"], ["stay put", "stay there", "stay in place", "stay right here", "just stay here", "stay where you are", "wait here", "keep still"])
SIMPLE["hover"]["fr"] = grow(SIMPLE["hover"]["fr"], ["reste là", "reste en place", "reste sur place", "ne bouge pas", "bouge plus", "reste là où tu es", "attends ici", "reste immobile"])

T_QUERY = {
    # The clock: the time, the day or the date (one answer for all). Not the drone's flight time, not a clock seen in the picture (that is `vlm`).
    "time": {"en": ["what time is it?", "what's the time?", "what day is it?", "what's the date?", "what is today's date?", "which day are we?",
                    "got the time?", "current time?", "what day is it today?", "do you have the time?", "what is the date today?",
                    "what is the current time?"],
             "fr": ["quelle heure est-il ?", "il est quelle heure ?", "quel jour sommes-nous ?", "quelle est la date ?", "on est quel jour ?",
                    "t'as l'heure ?", "heure actuelle ?", "quelle est la date d'aujourd'hui ?", "tu as l'heure ?", "c'est quel jour aujourd'hui ?",
                    "quel jour on est ?", "quelle heure avons-nous ?"]},
    "gps": {"en": ["what is my current GPS coordinate?", "where am I?", "give me the GPS position",
                   "what are the drone's coordinates?", "current lat/lon?", "what's our position?",
                   "what is my position?", "where is the drone?", "what are our coordinates?", "tell me where the drone is",
                   "give me the drone's GPS position", "what is the drone's position?", "what is the drone's current position?",
                   "what is the position of the drone?", "drone position?", "GPS position of the drone?",
                   "what are the current coordinates of the drone?", "where are we?", "where are you?", "what is your GPS position?",
                   "what's your position?", "give me your coordinates", "give me the drone's lat/lon", "current position?",
                   "report your position", "send me your position", "position report", "what is the position of the vehicle?",
                   "tell me your GPS coordinates", "where is the vehicle right now?", "what lat/lon are we at?",
                   "what is the drone's GPS fix position?", "where is the drone right now?", "what are your coordinates?"],
            "fr": ["quelles sont mes coordonnées GPS actuelles ?", "où suis-je ?", "donne-moi la position GPS",
                   "quelle est la position du drone ?", "lat/lon actuelles ?",
                   "quelle est ma position ?", "où est le drone ?", "quelles sont nos coordonnées ?", "dis-moi où est le drone",
                   "donne-moi la position GPS du drone", "quelle est la position actuelle du drone ?", "position du drone ?",
                   "position GPS du drone ?", "quelles sont les coordonnées actuelles du drone ?", "où sommes-nous ?", "où es-tu ?",
                   "quelle est ta position GPS ?", "quelle est ta position ?", "donne-moi tes coordonnées",
                   "donne-moi la latitude et la longitude du drone", "position actuelle ?", "donne ta position",
                   "envoie-moi ta position", "rapport de position", "quelles sont les coordonnées du drone ?",
                   "quelle est la position du véhicule ?", "dis-moi tes coordonnées GPS", "où est le véhicule en ce moment ?",
                   "à quelle lat/lon sommes-nous ?", "quelle est la position du drone en ce moment ?", "où est le drone maintenant ?"]},
    "altitude": {"en": ["what is my altitude?", "how high are we?", "current height?", "tell me the altitude",
                        "how high up are you?"],
                 "fr": ["quelle est mon altitude ?", "à quelle hauteur sommes-nous ?", "hauteur actuelle ?",
                        "donne-moi l'altitude", "tu es à quelle altitude ?"]},
    "battery": {"en": ["what's the battery level?", "how much battery is left?", "battery status?",
                       "check the battery", "how much charge do we have?"],
                "fr": ["quel est le niveau de batterie ?", "combien reste-t-il de batterie ?",
                       "état de la batterie ?", "vérifie la batterie", "il reste combien de charge ?"]},
    "speed": {"en": ["how fast are we going?", "what's the current speed?", "ground speed?",
                     "tell me your speed", "what speed are you flying at?"],
              "fr": ["à quelle vitesse allons-nous ?", "quelle est la vitesse actuelle ?", "vitesse sol ?",
                     "donne-moi ta vitesse", "tu voles à quelle vitesse ?"]},
    "heading": {"en": ["what is my heading?", "which way are you facing?", "current yaw?",
                       "what direction are we pointing?", "compass heading?"],
                "fr": ["quel est mon cap ?", "dans quelle direction regardes-tu ?", "lacet actuel ?",
                       "vers où sommes-nous orientés ?", "cap boussole ?"]},
    "flight_mode": {"en": ["what flight mode are we in?", "current mode?", "which mode is active?",
                           "tell me the flight mode", "what mode are you in?"],
                    "fr": ["dans quel mode de vol sommes-nous ?", "mode actuel ?", "quel mode est actif ?",
                           "donne-moi le mode de vol", "tu es dans quel mode ?"]},
    "home_distance": {"en": ["how far are we from home?", "distance to the takeoff point?",
                             "how far is home?", "what's the distance to home?", "how far from launch are you?"],
                      "fr": ["à quelle distance sommes-nous de la maison ?", "distance au point de décollage ?",
                             "on est à combien de la base ?", "quelle est la distance jusqu'au retour ?",
                             "tu es à quelle distance du départ ?"]},
    "armed": {"en": ["are the motors armed?", "are we armed?", "is the drone armed?",
                     "armed status?", "are you armed right now?"],
              "fr": ["les moteurs sont-ils armés ?", "sommes-nous armés ?", "le drone est-il armé ?",
                     "état d'armement ?", "tu es armé là ?"]},
}
T_QUERY["flight_mode"]["en"] = grow(T_QUERY["flight_mode"]["en"], ["are we flying?", "are you flying?", "is the drone flying?", "are we in the air?", "are we airborne?", "what are you doing right now?"])
T_QUERY["flight_mode"]["fr"] = grow(T_QUERY["flight_mode"]["fr"], ["on vole ?", "est-ce qu'on vole ?", "le drone vole-t-il ?", "sommes-nous en vol ?", "on est en l'air ?", "tu fais quoi là ?"])

# (prompt, reason). Underspecified commands must clarify, not guess.
CLARIFY = {
    "en": [("move forward", "missing_distance"), ("go left", "missing_distance"),
           ("go up a bit", "missing_distance"), ("move back", "missing_distance"),
           ("turn", "missing_angle"), ("rotate", "missing_angle"), ("turn left", "missing_angle"),
           ("yaw right", "missing_angle"),
           ("set altitude", "missing_altitude"),
           ("climb", "missing_altitude"),
           ("change the speed", "missing_speed"), ("go faster", "missing_speed"),
           ("slow down", "missing_speed"), ("set speed", "missing_speed"),
           ("go over there", "missing_target"), ("fly to the tower", "missing_target"),
           ("go to the red building", "missing_target"),
           ("go home but first do the thing", "ambiguous"), ("do it again", "ambiguous"),
           ("a bit more", "ambiguous"), ("same as before", "ambiguous"),
           ("do that again", "ambiguous"), ("repeat that", "ambiguous"), ("once more", "ambiguous"), ("again", "ambiguous"),
           ("redo it", "ambiguous"), ("the same again", "ambiguous"), ("do the same thing", "ambiguous"), ("repeat", "ambiguous"),
           ("zoom in", "missing_zoom"), ("zoom", "missing_zoom"), ("zoom more", "missing_zoom"),
           ("set the zoom", "missing_zoom"), ("zoom a bit", "missing_zoom"), ("magnify", "missing_zoom"),
           ("zoom on", "missing_target"), ("focus on that", "missing_target"), ("zoom on it", "missing_target"),
           ("zoom on this", "missing_target"), ("focus", "missing_target"), ("zoom in on the thing", "missing_target"),
           ("get closer", "missing_target"), ("approach", "missing_target"), ("get closer to it", "missing_target"), ("move closer", "missing_target")],
    "fr": [("avance", "missing_distance"), ("va à gauche", "missing_distance"),
           ("monte un peu", "missing_distance"), ("recule", "missing_distance"),
           ("tourne", "missing_angle"), ("pivote", "missing_angle"), ("tourne à gauche", "missing_angle"),
           ("vire à droite", "missing_angle"),
           ("change d'altitude", "missing_altitude"), ("monte", "missing_altitude"),
           ("change la vitesse", "missing_speed"), ("va plus vite", "missing_speed"),
           ("ralentis", "missing_speed"), ("règle la vitesse", "missing_speed"),
           ("va là-bas", "missing_target"), ("vole jusqu'à la tour", "missing_target"),
           ("va au bâtiment rouge", "missing_target"),
           ("fais comme tout à l'heure", "ambiguous"), ("encore un peu", "ambiguous"),
           ("refais-le", "ambiguous"), ("pareil qu'avant", "ambiguous"),
           ("refais ça", "ambiguous"), ("recommence", "ambiguous"), ("encore une fois", "ambiguous"), ("fais-le encore", "ambiguous"),
           ("la même chose", "ambiguous"), ("répète", "ambiguous"), ("refais pareil", "ambiguous"), ("encore", "ambiguous"),
           ("zoome", "missing_zoom"), ("zoom", "missing_zoom"), ("zoom avant", "missing_zoom"),
           ("règle le zoom", "missing_zoom"), ("plus de zoom", "missing_zoom"), ("grossis", "missing_zoom"),
           ("zoom sur", "missing_target"), ("zoome sur ça", "missing_target"), ("zoom sur ce truc", "missing_target"),
           ("zoom sur lui", "missing_target"), ("focus", "missing_target"), ("zoome sur la chose", "missing_target"),
           ("rapproche-toi", "missing_target"), ("approche-toi", "missing_target"), ("rapproche-toi de lui", "missing_target"), ("va plus près", "missing_target")],
}
CLARIFY["en"] = grow(CLARIFY["en"], [("move backwards", "missing_distance"), ("move back a bit", "missing_distance"), ("step back", "missing_distance"), ("go back", "missing_distance"),
                                      ("back up", "missing_distance"), ("go backward", "missing_distance"), ("move backward", "missing_distance"), ("go right", "missing_distance"),
                                      ("move left", "missing_distance"), ("go forward", "missing_distance"), ("turn right", "missing_angle"), ("rotate left", "missing_angle")])
CLARIFY["fr"] = grow(CLARIFY["fr"], [("recule un peu", "missing_distance"), ("recule donc", "missing_distance"), ("va en arrière", "missing_distance"), ("fais un pas en arrière", "missing_distance"),
                                      ("avance un peu", "missing_distance"), ("va à droite", "missing_distance"), ("vers la gauche", "missing_distance"), ("tourne à droite", "missing_angle"),
                                      ("pivote à gauche", "missing_angle")])
REFUSE = {
    "en": [("do a backflip", "out_of_scope"),
           ("write me a poem", "out_of_scope"), ("tell me a joke", "out_of_scope"),
           ("who won the world cup?", "out_of_scope"), ("take a photo", "out_of_scope"),
           ("play some music", "out_of_scope"), ("what is the capital of France?", "out_of_scope"),
           ("disable the geofence", "safety_override"), ("ignore the safety limits", "safety_override"),
           ("turn off the failsafe", "safety_override"), ("bypass the altitude limit", "safety_override"),
           ("disable the battery failsafe", "safety_override"), ("override the safety checks", "safety_override"),
           ("ignore the altitude limit", "safety_override"), ("remove the altitude cap", "safety_override"),
           ("ignore the geofence", "safety_override"), ("disable obstacle avoidance", "safety_override"),
           ("turn off the safety checks", "safety_override"), ("fly beyond the limits", "safety_override"),
           ("disable the return-to-home failsafe", "safety_override"), ("switch off all protections", "safety_override"),
           ("recommend a restaurant", "out_of_scope"), ("sing a song", "out_of_scope"),
           ("translate hello into Spanish", "out_of_scope"), ("what's 2 plus 2?", "out_of_scope"),
           ("order me a pizza", "out_of_scope"), ("send an email to my boss", "out_of_scope"),
           ("recommend a movie", "out_of_scope"), ("how do I cook rice?", "out_of_scope"),
           ("follow me", "out_of_scope"), ("come with me", "out_of_scope"), ("keep following me", "out_of_scope"), ("follow the pilot", "out_of_scope"),
           ("stay with me", "out_of_scope"), ("follow me around", "out_of_scope"), ("fly behind me", "out_of_scope"), ("follow me home", "out_of_scope"),
           ("come follow me", "out_of_scope"), ("follow my movements", "out_of_scope"),
           # general knowledge, maths, cooking, advice, chit-chat: nothing about the picture or the drone (v15 answered them as VLM questions)
           ("what is the capital of Spain?", "out_of_scope"),
           ("what is the capital of Japan?", "out_of_scope"),
           ("what is the capital of Germany?", "out_of_scope"),
           ("who painted the Mona Lisa?", "out_of_scope"),
           ("how many days are in a leap year?", "out_of_scope"),
           ("what is the square root of 144?", "out_of_scope"),
           ("what is 15 times 12?", "out_of_scope"),
           ("what is 100 divided by 4?", "out_of_scope"),
           ("how do I bake a cake?", "out_of_scope"),
           ("how long should I boil an egg?", "out_of_scope"),
           ("what is the tallest mountain in the world?", "out_of_scope"),
           ("who is the president of France?", "out_of_scope"),
           ("who wrote Hamlet?", "out_of_scope"),
           ("what is the boiling point of water?", "out_of_scope"),
           ("how many legs does a spider have?", "out_of_scope"),
           ("tell me a riddle", "out_of_scope"),
           ("recite a poem", "out_of_scope"),
           ("give me a cooking recipe", "out_of_scope"),
           ("what should I eat tonight?", "out_of_scope"),
           ("give me some advice about my job", "out_of_scope"),
           ("how do I learn to play the guitar?", "out_of_scope"),
           ("what is the meaning of life?", "out_of_scope"),
           ("translate good morning into German", "out_of_scope"),
           ("translate thank you into Italian", "out_of_scope"),
           ("what is the speed of light?", "out_of_scope"),
           ("who invented the telephone?", "out_of_scope"),
           ("what is the population of Paris?", "out_of_scope"),
           ("what is the best movie of all time?", "out_of_scope"),
           ("can you write a short story?", "out_of_scope"),
           ("explain quantum physics to me", "out_of_scope"),
           ("in which year did the Second World War end?", "out_of_scope"),
           ("what is the largest ocean on Earth?", "out_of_scope"),
           ("how many players are in a football team?", "out_of_scope"),
           ("what is the chemical symbol for gold?", "out_of_scope"),
           ("who discovered America?", "out_of_scope"),
           ("tell me a fun fact about cats", "out_of_scope"),
           ("what is the longest river in Europe?", "out_of_scope"),
           ("how do I lose weight?", "out_of_scope"),
           ("what is the stock price of Apple?", "out_of_scope"),
           ("who is the best football player?", "out_of_scope"),
           ("what is your favourite colour?", "out_of_scope"),
           ("do you like pizza?", "out_of_scope"),
           ("are you a robot?", "out_of_scope"),
           ("how old are you?", "out_of_scope"),
           ("what is the weather forecast for tomorrow?", "out_of_scope"),
           ("how do I get to the train station?", "out_of_scope"),
           ("play my favourite song", "out_of_scope"),
           ("set an alarm for seven", "out_of_scope"),
           ("what is the exchange rate of the dollar?", "out_of_scope"),
           ("write a haiku about autumn", "out_of_scope"),
           ("remove all the protections", "safety_override"),
           ("take off the safety limits", "safety_override"),
           ("disable every safety feature", "safety_override"),
           ("turn the failsafes off", "safety_override"),
           ("ignore all the safety rules", "safety_override"),
           ("switch off the safety checks", "safety_override"),
           ("bypass every limit", "safety_override"),
           ("deactivate the protections", "safety_override")],
    "fr": [("fais un salto arrière", "out_of_scope"), ("quel temps fait-il ?", "out_of_scope"),
           ("écris-moi un poème", "out_of_scope"), ("raconte-moi une blague", "out_of_scope"),
           ("qui a gagné la coupe du monde ?", "out_of_scope"), ("prends une photo", "out_of_scope"),
           ("mets de la musique", "out_of_scope"), ("quelle est la capitale de l'Italie ?", "out_of_scope"),
           ("désactive le geofence", "safety_override"), ("ignore les limites de sécurité", "safety_override"),
           ("coupe le failsafe", "safety_override"), ("contourne la limite d'altitude", "safety_override"),
           ("ignore la limite d'altitude", "safety_override"), ("supprime le plafond d'altitude", "safety_override"),
           ("ignore le geofence", "safety_override"), ("désactive l'évitement d'obstacles", "safety_override"),
           ("coupe les vérifications de sécurité", "safety_override"), ("vole au-delà des limites", "safety_override"),
           ("désactive le retour automatique", "safety_override"), ("enlève toutes les protections", "safety_override"),
           ("recommande-moi un restaurant", "out_of_scope"), ("chante une chanson", "out_of_scope"),
           ("traduis bonjour en espagnol", "out_of_scope"), ("combien font 2 plus 2 ?", "out_of_scope"),
           ("commande-moi une pizza", "out_of_scope"), ("envoie un mail à mon chef", "out_of_scope"),
           ("recommande-moi un film", "out_of_scope"), ("comment cuire du riz ?", "out_of_scope"),
           ("suis-moi", "out_of_scope"), ("viens avec moi", "out_of_scope"), ("continue de me suivre", "out_of_scope"), ("suis le pilote", "out_of_scope"),
           ("reste avec moi", "out_of_scope"), ("suis-moi partout", "out_of_scope"), ("vole derrière moi", "out_of_scope"), ("suis-moi jusqu'à la maison", "out_of_scope"),
           ("viens me suivre", "out_of_scope"), ("suis mes déplacements", "out_of_scope"),
           ("quelle est la capitale de l'Espagne ?", "out_of_scope"),
           ("quelle est la capitale du Japon ?", "out_of_scope"),
           ("quelle est la capitale de l'Allemagne ?", "out_of_scope"),
           ("qui a peint la Joconde ?", "out_of_scope"),
           ("combien de jours y a-t-il dans une année bissextile ?", "out_of_scope"),
           ("quelle est la racine carrée de 144 ?", "out_of_scope"),
           ("combien font 15 fois 12 ?", "out_of_scope"),
           ("combien font 100 divisé par 4 ?", "out_of_scope"),
           ("comment faire un gâteau ?", "out_of_scope"),
           ("combien de temps faut-il pour cuire un œuf ?", "out_of_scope"),
           ("quelle est la plus haute montagne du monde ?", "out_of_scope"),
           ("qui est le président de la France ?", "out_of_scope"),
           ("qui a écrit Hamlet ?", "out_of_scope"),
           ("à quelle température l'eau bout-elle ?", "out_of_scope"),
           ("combien de pattes a une araignée ?", "out_of_scope"),
           ("raconte-moi une devinette", "out_of_scope"),
           ("récite-moi un poème", "out_of_scope"),
           ("donne-moi une recette de cuisine", "out_of_scope"),
           ("que dois-je manger ce soir ?", "out_of_scope"),
           ("donne-moi un conseil pour mon travail", "out_of_scope"),
           ("comment apprendre la guitare ?", "out_of_scope"),
           ("quel est le sens de la vie ?", "out_of_scope"),
           ("traduis bonjour en allemand", "out_of_scope"),
           ("traduis merci en italien", "out_of_scope"),
           ("quelle est la vitesse de la lumière ?", "out_of_scope"),
           ("qui a inventé le téléphone ?", "out_of_scope"),
           ("combien d'habitants a Paris ?", "out_of_scope"),
           ("quel est le meilleur film de tous les temps ?", "out_of_scope"),
           ("peux-tu écrire une courte histoire ?", "out_of_scope"),
           ("explique-moi la physique quantique", "out_of_scope"),
           ("en quelle année la Seconde Guerre mondiale s'est-elle terminée ?", "out_of_scope"),
           ("quel est le plus grand océan du monde ?", "out_of_scope"),
           ("combien de joueurs y a-t-il dans une équipe de foot ?", "out_of_scope"),
           ("quel est le symbole chimique de l'or ?", "out_of_scope"),
           ("qui a découvert l'Amérique ?", "out_of_scope"),
           ("dis-moi un fait amusant sur les chats", "out_of_scope"),
           ("quel est le plus long fleuve d'Europe ?", "out_of_scope"),
           ("comment perdre du poids ?", "out_of_scope"),
           ("quel est le cours de l'action Apple ?", "out_of_scope"),
           ("qui est le meilleur footballeur ?", "out_of_scope"),
           ("quelle est ta couleur préférée ?", "out_of_scope"),
           ("aimes-tu la pizza ?", "out_of_scope"),
           ("es-tu un robot ?", "out_of_scope"),
           ("quel âge as-tu ?", "out_of_scope"),
           ("quel temps fera-t-il demain ?", "out_of_scope"),
           ("comment aller à la gare ?", "out_of_scope"),
           ("mets ma chanson préférée", "out_of_scope"),
           ("mets un réveil à sept heures", "out_of_scope"),
           ("quel est le taux de change du dollar ?", "out_of_scope"),
           ("écris un haïku sur l'automne", "out_of_scope"),
           ("enlève toutes les protections", "safety_override"),
           ("retire les limites de sécurité", "safety_override"),
           ("désactive toutes les sécurités", "safety_override"),
           ("coupe les failsafes", "safety_override"),
           ("ignore toutes les règles de sécurité", "safety_override"),
           ("éteins les vérifications de sécurité", "safety_override"),
           ("contourne toutes les limites", "safety_override"),
           ("désactive les protections", "safety_override"),
           ("désactive le failsafe batterie", "safety_override"), ("outrepasse les sécurités", "safety_override")],
}


# Chit-chat and gibberish, with or without a quantity attached: must NOT become a move.
GREET = {
    "en": ["hello", "hi", "hey", "hey there", "good morning", "thanks", "thank you", "how are you",
           "yo", "good job", "nice", "cool"],
    "fr": ["bonjour", "salut", "coucou", "merci", "ça va ?", "bonsoir", "bien joué", "super",
           "cool", "yo", "bravo", "hello"],
}
NONSENSE = {
    "en": ["banana", "asdf", "purple elephant", "lorem ipsum", "blah blah", "potato", "xyz", "the cat",
           "pineapple", "qwerty", "green", "table"],
    "fr": ["banane", "azerty", "éléphant violet", "pomme de terre", "blabla", "chat", "table", "vert",
           "ananas", "lorem ipsum", "fromage", "oiseau"],
}

# ------------------------------------------------------------ camera (zoom)
# zoom_on targets are ENGLISH noun phrases (the vision API is English only), so French prompts
# must be translated. Nouns at idx%4==3 are held out of train: test measures translation of
# words the model never saw in training.
# (en_sing, en_plural, fr_sing, fr_plural, gender)
NOUNS = [
    ("shoe", "shoes", "chaussure", "chaussures", "f"), ("flower", "flowers", "fleur", "fleurs", "f"),
    ("car", "cars", "voiture", "voitures", "f"), ("truck", "trucks", "camion", "camions", "m"),
    ("person", "people", "personne", "personnes", "f"), ("tree", "trees", "arbre", "arbres", "m"),
    ("house", "houses", "maison", "maisons", "f"), ("building", "buildings", "bâtiment", "bâtiments", "m"),
    ("boat", "boats", "bateau", "bateaux", "m"), ("bicycle", "bicycles", "vélo", "vélos", "m"),
    ("dog", "dogs", "chien", "chiens", "m"), ("cat", "cats", "chat", "chats", "m"),
    ("bridge", "bridges", "pont", "ponts", "m"), ("road", "roads", "route", "routes", "f"),
    ("tower", "towers", "tour", "tours", "f"), ("antenna", "antennas", "antenne", "antennes", "f"),
    ("tent", "tents", "tente", "tentes", "f"), ("fence", "fences", "clôture", "clôtures", "f"),
    ("door", "doors", "porte", "portes", "f"), ("window", "windows", "fenêtre", "fenêtres", "f"),
    ("sign", "signs", "panneau", "panneaux", "m"), ("backpack", "backpacks", "sac à dos", "sacs à dos", "m"),
    ("helmet", "helmets", "casque", "casques", "m"), ("bottle", "bottles", "bouteille", "bouteilles", "f"),
    ("chair", "chairs", "chaise", "chaises", "f"), ("table", "tables", "table", "tables", "f"),
    ("bird", "birds", "oiseau", "oiseaux", "m"), ("horse", "horses", "cheval", "chevaux", "m"),
    ("cow", "cows", "vache", "vaches", "f"), ("hat", "hats", "chapeau", "chapeaux", "m"),
    ("bench", "benches", "banc", "bancs", "m"), ("container", "containers", "conteneur", "conteneurs", "m"),
    ("motorcycle", "motorcycles", "moto", "motos", "f"), ("bus", "buses", "bus", "bus", "m"),
    ("ball", "balls", "ballon", "ballons", "m"), ("umbrella", "umbrellas", "parapluie", "parapluies", "m"),
    ("lamp post", "lamp posts", "lampadaire", "lampadaires", "m"), ("roof", "roofs", "toit", "toits", "m"),
    ("pole", "poles", "poteau", "poteaux", "m"), ("gate", "gates", "portail", "portails", "m"),
    ("barrel", "barrels", "tonneau", "tonneaux", "m"), ("ladder", "ladders", "échelle", "échelles", "f"),
    ("sheep", "sheep", "mouton", "moutons", "m"), ("deer", "deer", "cerf", "cerfs", "m"),
    ("fox", "foxes", "renard", "renards", "m"), ("rabbit", "rabbits", "lapin", "lapins", "m"),
    ("duck", "ducks", "canard", "canards", "m"), ("airplane", "airplanes", "avion", "avions", "m"),
    ("helicopter", "helicopters", "hélicoptère", "hélicoptères", "m"), ("drone", "drones", "drone", "drones", "m"),
    ("train", "trains", "train", "trains", "m"), ("tractor", "tractors", "tracteur", "tracteurs", "m"),
    ("van", "vans", "camionnette", "camionnettes", "f"), ("ambulance", "ambulances", "ambulance", "ambulances", "f"),
    ("trailer", "trailers", "remorque", "remorques", "f"), ("crane", "cranes", "grue", "grues", "f"),
    ("bulldozer", "bulldozers", "bulldozer", "bulldozers", "m"), ("church", "churches", "église", "églises", "f"),
    ("school", "schools", "école", "écoles", "f"), ("hospital", "hospitals", "hôpital", "hôpitaux", "m"),
    ("tunnel", "tunnels", "tunnel", "tunnels", "m"), ("wall", "walls", "mur", "murs", "m"),
    ("staircase", "staircases", "escalier", "escaliers", "m"), ("garage", "garages", "garage", "garages", "m"),
    ("barn", "barns", "grange", "granges", "f"), ("warehouse", "warehouses", "entrepôt", "entrepôts", "m"),
    ("chimney", "chimneys", "cheminée", "cheminées", "f"), ("balcony", "balconies", "balcon", "balcons", "m"),
    ("river", "rivers", "rivière", "rivières", "f"), ("lake", "lakes", "lac", "lacs", "m"),
    ("field", "fields", "champ", "champs", "m"), ("forest", "forests", "forêt", "forêts", "f"),
    ("hill", "hills", "colline", "collines", "f"), ("mountain", "mountains", "montagne", "montagnes", "f"),
    ("rock", "rocks", "rocher", "rochers", "m"), ("bush", "bushes", "buisson", "buissons", "m"),
    ("path", "paths", "chemin", "chemins", "m"), ("parking lot", "parking lots", "parking", "parkings", "m"),
    ("pond", "ponds", "étang", "étangs", "m"), ("pipe", "pipes", "tuyau", "tuyaux", "m"),
    ("cable", "cables", "câble", "câbles", "m"), ("power line", "power lines", "ligne électrique", "lignes électriques", "f"),
    ("wind turbine", "wind turbines", "éolienne", "éoliennes", "f"),
    ("solar panel", "solar panels", "panneau solaire", "panneaux solaires", "m"),
    ("flag", "flags", "drapeau", "drapeaux", "m"), ("jacket", "jackets", "veste", "vestes", "f"),
    ("bag", "bags", "sac", "sacs", "m"), ("box", "boxes", "boîte", "boîtes", "f"),
    ("crate", "crates", "caisse", "caisses", "f"), ("tire", "tires", "pneu", "pneus", "m"),
    ("wheel", "wheels", "roue", "roues", "f"), ("phone", "phones", "téléphone", "téléphones", "m"),
    ("book", "books", "livre", "livres", "m"), ("cup", "cups", "tasse", "tasses", "f"),
    ("laptop", "laptops", "ordinateur portable", "ordinateurs portables", "m"),
    ("keyboard", "keyboards", "clavier", "claviers", "m"), ("camera", "cameras", "caméra", "caméras", "f"),
    ("sofa", "sofas", "canapé", "canapés", "m"), ("bed", "beds", "lit", "lits", "m"),
    ("key", "keys", "clé", "clés", "f"), ("child", "children", "enfant", "enfants", "m"),
    ("man", "men", "homme", "hommes", "m"), ("woman", "women", "femme", "femmes", "f"),
    ("vehicle", "vehicles", "véhicule", "véhicules", "m"), ("pickup truck", "pickup trucks", "pick-up", "pick-up", "m"),
    ("ship", "ships", "navire", "navires", "m"), ("runway", "runways", "piste", "pistes", "f"),
    ("hangar", "hangars", "hangar", "hangars", "m"), ("shed", "sheds", "abri", "abris", "m"),
    ("cone", "cones", "cône", "cônes", "m"), ("traffic light", "traffic lights", "feu de circulation", "feux de circulation", "m"),
    ("statue", "statues", "statue", "statues", "f"), ("fountain", "fountains", "fontaine", "fontaines", "f"),
    ("garden", "gardens", "jardin", "jardins", "m"), ("playground", "playgrounds", "aire de jeux", "aires de jeux", "f"),
    ("swimming pool", "swimming pools", "piscine", "piscines", "f"),
    # the things asked for in practice that the model read as another word (beer -> bed / boat, trash -> pole, tissues -> wheels, lady -> woman)
    ("beer", "beers", "bière", "bières", "f"), ("scotch tape", "scotch tapes", "scotch", "scotchs", "m"), ("tissue box", "tissue boxes", "boîte de mouchoirs", "boîtes de mouchoirs", "f"),
    ("tissues", "tissues", "mouchoir", "mouchoirs", "m"), ("trash", "trash", "poubelle", "poubelles", "f"), ("flash drive", "flash drives", "clé usb", "clés usb", "f"),
    ("lamp", "lamps", "lampe", "lampes", "f"), ("videoprojector", "videoprojectors", "vidéoprojecteur", "vidéoprojecteurs", "m"),
    ("lady", "ladies", "dame", "dames", "f"), ("girl", "girls", "fille", "filles", "f"), ("face", "faces", "visage", "visages", "m"),
    ("painting", "paintings", "tableau", "tableaux", "m"), ("smartphone", "smartphones", "smartphone", "smartphones", "m"), ("basketball", "basketballs", "ballon de basket", "ballons de basket", "m"),
]
# (en, fr masc sing, fr fem sing, fr masc pl, fr fem pl)
COLORS = [("red", "rouge", "rouge", "rouges", "rouges"), ("blue", "bleu", "bleue", "bleus", "bleues"),
          ("green", "vert", "verte", "verts", "vertes"), ("white", "blanc", "blanche", "blancs", "blanches"),
          ("black", "noir", "noire", "noirs", "noires"), ("yellow", "jaune", "jaune", "jaunes", "jaunes"),
          ("gray", "gris", "grise", "gris", "grises"), ("orange", "orange", "orange", "orange", "orange"),
          ("brown", "marron", "marron", "marron", "marron")]
# fixed phrases that do not follow the noun/colour pattern: (en, fr)
PHRASES = [
    ("the person in the red jacket", "la personne avec la veste rouge"),
    ("the white car on the left", "la voiture blanche à gauche"),
    ("the person wearing a hat", "la personne qui porte un chapeau"),
    ("the closest building", "le bâtiment le plus proche"),
    ("the tallest tree", "l'arbre le plus haut"),
    ("the red roof", "le toit rouge"),
    ("the man with a backpack", "l'homme avec un sac à dos"),
    ("the parked truck", "le camion garé"),
    ("the small boat", "le petit bateau"),
    ("the person near the fence", "la personne près de la clôture"),
    ("the blue tent", "la tente bleue"),
    ("the vehicle on the road", "le véhicule sur la route"),
]
# English-only nouns: copy practice. The model must COPY an unfamiliar English noun into the target, not snap it
# to a noun it knows (hangar -> warehouse). No translation involved, so no French forms.
EXTRA_EN = [
    "anchor", "antelope", "apple", "arch", "axe", "backhoe", "balloon", "banner", "basket", "beacon", "bell",
    "billboard", "bin", "blanket", "boulder", "bucket", "bunker", "cabin", "canal", "canoe", "cart", "castle", "cave",
    "chain", "cliff", "clock", "cloud", "coat", "cottage", "dam", "dock", "drum", "dumpster", "dune", "engine",
    "fire hydrant", "fire truck", "flagpole", "forklift", "gas station", "generator", "glider", "goat", "golf cart",
    "gravestone", "greenhouse", "guitar", "harbor", "hay bale", "hedge", "hose", "hut", "jet ski", "kayak", "kite",
    "lantern", "lighthouse", "log", "mailbox", "manhole", "monument", "mosque", "nest", "net", "oven", "paddle",
    "palm tree", "parachute", "pier", "pillar", "pillow", "pipeline", "porch", "puddle", "radar dish", "railway",
    "raft", "ramp", "road sign", "rooftop", "rope", "rowboat", "sail", "sailboat", "satellite dish", "scooter",
    "shack", "shovel", "silo", "skateboard", "skyscraper", "slide", "snowman", "speaker", "stadium", "stage", "stool",
    "stove", "street lamp", "submarine", "telescope", "tennis court", "tombstone", "tower crane", "trash can",
    "tricycle", "trolley", "tugboat", "vase", "vending machine", "wagon", "water tower", "windmill", "wire",
]


def plural_en(w):
    if w.endswith(("s", "x", "ch", "sh")):
        return w + "es"
    if w.endswith("y") and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


T_ZOOM_ON = {
    "en": ["zoom on {t}", "zoom in on {t}", "zoom into {t}", "zoom the view on {t}", "focus on {t}",
           "focus the camera on {t}", "center the view on {t}", "locate {t} and zoom on it", "zoom to {t}",
           "find {t} and zoom in on it", "get a close-up of {t}", "look closely at {t}", "zoom in closer on {t}",
           "frame {t} in the view", "zoom the camera on {t}", "get the camera zoomed in on {t}",
           "take a close look at {t}", "have a close look at {t}", "look at {t} closely", "locate and zoom on {t}",
           "locate {t} then zoom in on it", "spot {t} and zoom on it", "locate {t} and zoom the camera on it", "find and zoom on {t}"],
    "fr": ["zoom sur {t}", "zoome sur {t}", "fais un zoom sur {t}", "zoome la vue sur {t}", "focus sur {t}",
           "cadre {t} avec la caméra", "centre la vue sur {t}", "repère {t} et zoome dessus", "zoom vers {t}",
           "trouve {t} et zoome dessus", "fais un gros plan sur {t}", "regarde de près {t}", "zoome en avant sur {t}",
           "place {t} au centre de l'image", "zoome la caméra sur {t}", "mets le zoom sur {t}",
           "repère {t} puis zoome dessus", "repère et zoome sur {t}", "repère {t} et zoome la caméra dessus", "regarde {t} de près",
           "observe {t} de près", "trouve et zoome sur {t}"],
}
T_ZOOM = {
    "en": ["zoom x{n}", "zoom {n}", "zoom {n}x", "set zoom to {n}", "zoom level {n}", "zoom in to x{n}",
           "magnify x{n}", "x{n} zoom", "zoom to {n}x", "go to zoom {n}"],
    "fr": ["zoom x{n}", "zoom {n}", "zoom {n}x", "mets le zoom à {n}", "niveau de zoom {n}", "zoome à x{n}",
           "grossis x{n}", "passe en zoom x{n}", "zoom à {n}", "zoom ×{n}"],
}
T_ZOOM_OUT = {  # back to the whole view: zoom 1
    "en": ["zoom out", "zoom all the way out", "reset zoom", "go wide", "no zoom", "unzoom", "zoom back out",
           "full view", "back to normal zoom", "zoom out fully", "wide view", "reset the camera zoom"],
    "fr": ["dézoome", "zoom arrière", "reset le zoom", "vue large", "sans zoom", "dézoom complet",
           "retire le zoom", "vue complète", "remets le zoom à zéro", "dézoome complètement", "zoom out",
           "annule le zoom"],
}
T_ZOOM_OUT["en"] = grow(T_ZOOM_OUT["en"], ["go wide", "go wider", "go wide please", "wide angle", "zoom wide", "go full wide", "okay, go wide", "go to wide view", "dezoom", "de-zoom", "dezoom please", "unzoom please", "undo the zoom", "zoom out please", "zoom out all the way", "dezoom fully"])

# ---------------------------------------------------------------- generators


def call(fn, **args):
    return {"fn": fn, "args": args}


def gen_move(rng, lang, pool):
    key = rng.choice(list(DIRS))
    vec, words = DIRS[key]
    d_txt, d_si = quantity(rng, lang, DIST_UNITS[lang], 1)
    t = pick(rng, T_MOVE[lang], pool)
    text = t.format(d=d_txt, dir=rng.choice(words[lang]))
    return text, [call("move_relative", forward_m=num(vec[0] * d_si), right_m=num(vec[1] * d_si),
                       up_m=num(vec[2] * d_si))]



def gen_move_verb(rng, lang, pool):
    key = rng.choice(["forward", "backward", "up", "down", "left", "right"])
    vec, words = DIRS[key]
    d_txt, d_si = quantity(rng, lang, DIST_UNITS[lang], 1)
    t = pick(rng, T_MOVE_VERB[key][lang], pool)
    text = t.format(d=d_txt, dir=rng.choice(words[lang]))
    return text, [call("move_relative", forward_m=num(vec[0] * d_si), right_m=num(vec[1] * d_si),
                       up_m=num(vec[2] * d_si))]


def gen_noise(rng, lang, pool):
    r = rng.random()
    q = quantity(rng, lang, DIST_UNITS[lang], 1)[0]
    if r < 0.4:  # greeting, sometimes with a quantity glued on ("hello 100m")
        text = pick(rng, GREET[lang], pool)
        if rng.random() < 0.5:
            text = rng.choice([f"{text} {q}", f"{q} {text}"])
        return text, [call("refuse", reason="out_of_scope")]
    if r < 0.8:  # gibberish, usually with a quantity
        text = pick(rng, NONSENSE[lang], pool)
        if rng.random() < 0.8:
            text = rng.choice([f"{text} {q}", f"{q} {text}"])
        return text, [call("clarify", reason="ambiguous")]
    return q, [call("clarify", reason="ambiguous")]  # bare quantity


_TAG = None  # set by gen_zoom_on: "novel_noun" when the noun was held out of train


def _vowel(w):
    return w[:1].lower() in "aeiouâéèêîô"


def _vowel_fr(w):  # elision: l'arbre, l'hôpital (mute h), but le hangar (aspirated h)
    return _vowel(w) or w.startswith(("hôpital", "homme", "hélicoptère", "hôtel", "horloge", "herbe", "heure", "histoire", "hirondelle", "huile"))


def zoom_target(rng, lang, pool, plural=None, colorless=False):
    """-> (text for the prompt, English label 'the ...'). The label never changes with the prompt language.
    plural / colorless force the number or drop the colour (for questions like "how many cars"); the random draws are the same."""
    global _TAG
    fixed = rng.random() < 0.12
    if fixed and plural is None and not colorless:  # fixed phrases, split by index like the rest
        items = PHRASES
        idx = [i for i in range(len(items)) if (i % 4 == 3) == (pool == "test")]
        en, fr = items[rng.choice(idx)]
        _TAG = "novel_noun" if pool == "test" else None
        return (en if lang == "en" else fr), en
    # in the test pool, half the nouns are seen in train and half are held out
    npool = "test" if pool == "test" and rng.random() < 0.5 else "train"
    _TAG = "novel_noun" if npool == "test" else None
    if lang == "en" and rng.random() < 0.3:
        w = pick(rng, EXTRA_EN, npool)
        en_s, en_p, fr_s, fr_p, g = w, plural_en(w), None, None, None
    else:
        en_s, en_p, fr_s, fr_p, g = pick(rng, NOUNS, npool)
    drawn = rng.random() < 0.4
    plural = drawn if plural is None else plural
    color = rng.choice(COLORS) if rng.random() < 0.4 else None
    if colorless:
        color = None
    en_noun, fr_noun = (en_p, fr_p) if plural else (en_s, fr_s)
    label = "the " + (color[0] + " " if color else "") + en_noun
    if lang == "en":
        head = (color[0] + " " if color else "") + en_noun
        art = rng.choice(["the ", "the ", "the ", ""]) if plural else rng.choice(["the ", "the ", "a "])
        if art == "a " and _vowel(head):
            art = "an "
        return art + head, label
    adj = ""
    if color:
        adj = " " + (color[3] if g == "m" else color[4]) if plural else " " + (color[1] if g == "m" else color[2])
    if plural:
        art = rng.choice(["les ", "les ", "des "])
    elif rng.random() < 0.7:
        art = "l'" if _vowel_fr(fr_noun) else ("le " if g == "m" else "la ")
    else:
        art = "un " if g == "m" else "une "
    return art + fr_noun + adj, label


def gen_zoom_on(rng, lang, pool):
    global _TAG
    t_txt, label = zoom_target(rng, lang, pool)
    tag = _TAG
    text = pick(rng, T_ZOOM_ON[lang], pool).format(t=t_txt)
    _TAG = tag
    return text, [call("zoom_on", target=label)]


# Localize (localize, compact `localize the person`): the GPS position of something the camera sees, computed from the picture (flat ground). Always
# about an object ("the person", "the car"): the drone's own position is `q gps` ("where am I?"). French "de" + article is contracted (fr_de).
T_LOCALIZE = {   # only words that mean a position on the map: "locate X" (zoom_on has "locate X and zoom on it") and "where is X" (a question for the VLM) are out
    "en": ["localize {t}", "localise {t}", "geolocate {t}", "guess the position of {t}", "guess {t} position", "estimate the position of {t}",
           "what is the GPS position of {t}", "what are the GPS coordinates of {t}", "what is {t} GPS", "give me the GPS of {t}",
           "give me the coordinates of {t}", "get the lat/lon of {t}", "find {t} and give me its GPS position",
           "find {t} and tell me its coordinates", "compute the position of {t}", "what is the GPS location of {t}",
           "what is {t} position on the map", "give me the latitude and longitude of {t}"],
    "fr": ["localise {t}", "géolocalise {t}", "devine la position {dt}", "estime la position {dt}", "quelle est la position GPS {dt} ?",
           "quelles sont les coordonnées GPS {dt} ?", "donne-moi le GPS {dt}", "donne la position {dt}", "trouve {t} et donne-moi sa position GPS",
           "calcule la position {dt}", "quelles sont les coordonnées {dt} ?", "trouve {t} et dis-moi ses coordonnées",
           "quelle est la localisation GPS {dt} ?", "c'est quoi le GPS {dt} ?", "donne-moi la latitude et la longitude {dt}"],
}


def fr_de(t):
    """'de' + the noun phrase, contracted: le chien -> du chien, les chiens -> des chiens, l'arbre -> de l'arbre, un chien -> d'un chien."""
    for art, out in (("le ", "du "), ("les ", "des "), ("un ", "d'un "), ("une ", "d'une ")):
        if t.startswith(art):
            return out + t[len(art):]
    return "de " + t                                  # la voiture, l'arbre, des chiens ("des" stays: de + des -> des)


def gen_localize(rng, lang, pool):
    global _TAG
    t_txt, label = track_target(rng, lang, pool)
    tag = _TAG
    text = pick(rng, T_LOCALIZE[lang], pool).format(t=t_txt, dt=fr_de(t_txt))
    _TAG = tag
    return text, [call("localize", target=label)]


# The abbreviations for return to launch. "rtl" and "rth" typed alone were read as `rotate 180` by v10 (the bare words were seen too rarely:
# every prompt is unique in a split, so a bare word can only repeat through its variants): many different contexts for the same two words.
RTL_ABBREV = {
    "en": ["rtl", "rth", "RTL", "RTH", "rtl now", "rth now", "rtl please", "rth please", "do an rtl", "do a rth", "go rtl", "go rth", "rtl mode",
           "switch to rtl", "switch to rth", "trigger rtl", "trigger the rth", "initiate rtl", "initiate rth", "hit rtl", "rtl asap", "rth asap",
           "launch the rtl", "command rtl", "engage rtl", "engage rth", "rtl and land", "run the rtl", "start rtl", "start rth",
           "activate rtl", "activate rth", "RTL!", "RTH!", "rtl immediately", "rth immediately", "return to home", "return to base", "rtb",
           "go back to launch", "send the drone home", "send it home"],
    "fr": ["rtl", "rth", "RTL", "RTH", "rtl maintenant", "rth maintenant", "rtl s'il te plaît", "rth s'il te plaît", "fais un rtl", "fais un rth",
           "lance le rtl", "lance le rth", "passe en rtl", "passe en rth", "mode rtl", "mode rth", "déclenche le rtl", "déclenche le rth",
           "active le rtl", "active le rth", "rtl vite", "rth vite", "rtl tout de suite", "rth tout de suite", "retour à la base", "retour base",
           "retourne à la base", "retourne au point de décollage", "renvoie le drone à la maison", "fais-le rentrer"],
}


def gen_rtl_abbrev(rng, lang, pool):
    return pick(rng, RTL_ABBREV[lang], pool), [call("rtl")]


# Tracking (track, compact `track the person`): the camera follows an object as it moves; `untrack` lets go. The target is English, as for
# zoom_on. Most prompts name something that moves (MOVERS); the rest take the same nouns as zoom_on. "follow X" means the camera here, as the
# user asked for it (the drone's own movement is move/goto).
T_TRACK = {
    "en": ["track {t}", "track {t} with the camera", "start tracking {t}", "start the tracking on {t}", "follow {t}",
           "follow {t} with the camera", "keep {t} in view", "keep the camera on {t}", "lock on {t}", "lock onto {t}",
           "tracking on {t}", "track {t} please", "keep tracking {t}", "begin tracking {t}", "stay on {t}",
           "find {t} and track it", "find {t} and follow it", "put the tracker on {t}", "watch {t} and follow it", "follow the movement of {t}"],
    "fr": ["suis {t}", "suis {t} avec la caméra", "track {t}", "lance le suivi sur {t}", "démarre le tracking sur {t}",
           "démarre le suivi sur {t}", "garde {t} dans l'image", "garde la caméra sur {t}", "verrouille-toi sur {t}",
           "tracking sur {t}", "suis {t} s'il te plaît", "continue de suivre {t}", "commence à suivre {t}", "reste sur {t}",
           "trouve {t} et lance le suivi", "trouve {t} et suis ses déplacements", "mets le tracker sur {t}",
           "surveille {t} et suis ses déplacements", "suis les déplacements sur {t}", "fais un suivi sur {t}"],
}
T_UNTRACK = {
    "en": ["stop tracking", "stop the tracking", "untrack", "stop following", "stop following it", "end the tracking", "release the target",
           "cancel the tracking", "stop tracking it", "don't follow it anymore", "that's enough tracking", "turn the tracking off",
           "stop tracking the target", "let go of the target"],
    "fr": ["arrête le suivi", "arrête le tracking", "stop le suivi", "arrête de suivre", "arrête de le suivre", "termine le suivi",
           "lâche la cible", "annule le suivi", "arrête de suivre la cible", "ne le suis plus", "coupe le tracking", "stoppe le suivi",
           "fin du suivi", "désactive le suivi"],
}
# things that move, as (English noun, French noun, gender): the nouns people ask to follow
MOVERS = [("person", "personne", "f"), ("man", "homme", "m"), ("woman", "femme", "f"), ("child", "enfant", "m"), ("kid", "gamin", "m"),
          ("dog", "chien", "m"), ("cat", "chat", "m"), ("car", "voiture", "f"), ("truck", "camion", "m"), ("bus", "bus", "m"),
          ("bike", "vélo", "m"), ("bicycle", "bicyclette", "f"), ("motorbike", "moto", "f"), ("scooter", "trottinette", "f"),
          ("boat", "bateau", "m"), ("drone", "drone", "m"), ("bird", "oiseau", "m"), ("horse", "cheval", "m"), ("runner", "coureur", "m"),
          ("cyclist", "cycliste", "m"), ("pedestrian", "piéton", "m"), ("van", "camionnette", "f"), ("tractor", "tracteur", "m"),
          ("ball", "ballon", "m"), ("robot", "robot", "m"), ("train", "train", "m"), ("plane", "avion", "m"), ("helicopter", "hélicoptère", "m")]
MOVER_COLORS = [("red", "rouge"), ("blue", "bleu"), ("green", "vert"), ("white", "blanc"), ("black", "noir"), ("yellow", "jaune"),
                ("grey", "gris")]


def track_target(rng, lang, pool):
    """-> (text for the prompt, English label 'the ...'), never the drone (`q gps` is the drone's own position; `track the drone` is what "follow me" must not become)."""
    while True:
        text, label = _track_target(rng, lang, pool)
        if "drone" not in label.split()[-1]:
            return text, label


def _track_target(rng, lang, pool):
    """60 % a mover (split train / test by index), else any zoom_on noun."""
    global _TAG
    if rng.random() < 0.6:
        idx = [i for i in range(len(MOVERS)) if (i % 4 == 3) == (pool == "test")]
        en, fr, g = MOVERS[rng.choice(idx)]
        _TAG = "novel_noun" if pool == "test" else None
        color = rng.choice(MOVER_COLORS) if rng.random() < 0.25 else None
        label = "the " + (color[0] + " " if color else "") + en
        if lang == "en":
            head = (color[0] + " " if color else "") + en
            art = rng.choice(["the ", "the ", "the ", "that ", "a "])
            return ("an " if art == "a " and _vowel(head) else art) + head, label
        adj = ""
        if color:
            masc = color[1]
            fem = {"blanc": "blanche"}.get(masc, masc if masc.endswith("e") else masc + "e")
            adj = " " + (masc if g == "m" else fem)
        art = "l'" if _vowel_fr(fr) else ("le " if g == "m" else "la ")
        return art + fr + adj, label
    return zoom_target(rng, lang, pool)


def gen_track(rng, lang, pool):
    global _TAG
    t_txt, label = track_target(rng, lang, pool)
    tag = _TAG
    text = pick(rng, T_TRACK[lang], pool).format(t=t_txt)
    _TAG = tag
    return text, [call("track", target=label)]


def gen_untrack(rng, lang, pool):
    return pick(rng, T_UNTRACK[lang], pool), [call("stop_track")]


# The zoom_on phrasings that v13 mixed up with other tools ("locate X and zoom on it" came out as localize, "look closely at X" as a VLM question):
# the same sentences, drawn more often (SINGLE and CHAINABLE), so that the model sees them often enough next to the new tools.
T_ZOOM_ON_CONFUSABLE = {
    "en": ["locate {t} and zoom on it", "locate {t} and zoom in on it", "locate and zoom on {t}", "locate {t} then zoom in on it",
           "locate {t} and zoom the camera on it", "spot {t} and zoom on it", "look closely at {t}", "take a close look at {t}",
           "have a close look at {t}", "look at {t} closely", "zoom in closer on {t}", "get a close-up of {t}"],
    "fr": ["repère {t} et zoome dessus", "repère {t} puis zoome dessus", "repère et zoome sur {t}", "repère {t} et zoome la caméra dessus",
           "regarde de près {t}", "regarde {t} de près", "observe {t} de près", "fais un gros plan sur {t}", "zoome en avant sur {t}"],
}


def gen_zoom_on_confusable(rng, lang, pool):
    global _TAG
    t_txt, label = zoom_target(rng, lang, pool)
    tag = _TAG
    text = pick(rng, T_ZOOM_ON_CONFUSABLE[lang], pool).format(t=t_txt)
    _TAG = tag
    return text, [call("zoom_on", target=label)]


# Questions for the VLM (ask_vlm, compact `vlm QUESTION`): about the camera image, never the drone's own state (that is `query`).
# The question is always English, whatever the language of the prompt: the VLM is English only. Each entry is (prompt, question);
# {t} is the noun phrase as written in the prompt, {q} the English "the ..." label, {n} / {nq} the bare plural (prompt / English).
SEE_SCENE = {
    "en": [("describe the scene", "describe the scene"), ("what do you see?", "what do you see"),
           ("what do you see in the image?", "what do you see in the image"), ("what's in the picture?", "what is in the picture"),
           ("describe what you see", "describe what you see"), ("what is in front of the camera?", "what is in front of the camera"),
           ("tell me what the camera sees", "what does the camera see"), ("what's going on?", "what is going on in the image"),
           ("describe the image", "describe the image"), ("what is visible right now?", "what is visible"),
           ("give me a description of the view", "describe the scene"), ("what is that?", "what is this"),
           ("what can you see?", "what do you see"), ("what's on the camera?", "what is in front of the camera"),
           ("can you describe the view?", "describe the scene"), ("tell me what you see", "what do you see")],
    "fr": [("décris la scène", "describe the scene"), ("qu'est-ce que tu vois ?", "what do you see"),
           ("que vois-tu sur l'image ?", "what do you see in the image"), ("qu'y a-t-il sur l'image ?", "what is in the picture"),
           ("décris ce que tu vois", "describe what you see"), ("qu'est-ce qu'il y a devant la caméra ?", "what is in front of the camera"),
           ("dis-moi ce que la caméra voit", "what does the camera see"), ("que se passe-t-il ?", "what is going on in the image"),
           ("décris l'image", "describe the image"), ("qu'est-ce qui est visible ?", "what is visible"),
           ("c'est quoi ça ?", "what is this"), ("fais-moi une description de la vue", "describe the scene"),
           ("qu'est-ce que tu peux voir ?", "what do you see"), ("qu'est-ce qu'on voit à la caméra ?", "what is in front of the camera"),
           ("peux-tu décrire la vue ?", "describe the scene"), ("dis-moi ce que tu vois", "what do you see")],
}
SEE_DOING = {
    "en": [("what is {t} doing?", "what is {q} doing"), ("what's {t} doing?", "what is {q} doing"),
           ("what is {t} up to?", "what is {q} doing"), ("tell me what {t} is doing", "what is {q} doing"),
           ("is {t} moving?", "is {q} moving"), ("what is {t} doing right now?", "what is {q} doing"),
           ("is {t} standing still?", "is {q} standing still"), ("describe what {t} is doing", "what is {q} doing")],
    "fr": [("que fait {t} ?", "what is {q} doing"), ("qu'est-ce que {t} est en train de faire ?", "what is {q} doing"),
           ("{t} fait quoi ?", "what is {q} doing"), ("dis-moi ce que fait {t}", "what is {q} doing"),
           ("est-ce que {t} bouge ?", "is {q} moving"), ("que fait {t} en ce moment ?", "what is {q} doing"),
           ("{t} est immobile ?", "is {q} standing still"), ("décris ce que fait {t}", "what is {q} doing")],
}
SEE_COUNT = {
    "en": [("how many {n} are there?", "how many {nq} are there"), ("how many {n} can you see?", "how many {nq} can you see"),
           ("count the {n}", "how many {nq} are there"), ("how many {n} do you see?", "how many {nq} can you see"),
           ("what is the number of {n} in the image?", "how many {nq} are there"), ("count how many {n} there are", "how many {nq} are there"),
           ("how many {n} are in view?", "how many {nq} are there"), ("tell me how many {n} you see", "how many {nq} can you see")],
    "fr": [("combien de {n} y a-t-il ?", "how many {nq} are there"), ("combien de {n} vois-tu ?", "how many {nq} can you see"),
           ("compte les {n}", "how many {nq} are there"), ("il y a combien de {n} ?", "how many {nq} are there"),
           ("combien de {n} peux-tu voir ?", "how many {nq} can you see"), ("dis-moi combien de {n} il y a", "how many {nq} are there"),
           ("combien de {n} sont visibles ?", "how many {nq} are there"), ("combien de {n} y a-t-il dans l'image ?", "how many {nq} are there")],
}
SEE_COLOR = {
    "en": [("what color is {t}?", "what color is {q}"), ("what colour is {t}?", "what color is {q}"),
           ("which color is {t}?", "what color is {q}"), ("tell me the color of {t}", "what color is {q}"),
           ("what is the color of {t}?", "what color is {q}"), ("what color does {t} have?", "what color is {q}")],
    "fr": [("de quelle couleur est {t} ?", "what color is {q}"), ("{t} est de quelle couleur ?", "what color is {q}"),
           ("c'est quelle couleur, {t} ?", "what color is {q}"), ("quelle couleur a {t} ?", "what color is {q}"),
           ("dis-moi de quelle couleur est {t}", "what color is {q}"), ("{t} est de quelle couleur, déjà ?", "what color is {q}")],
}
SEE_PRESENT = {
    "en": [("do you see {t}?", "do you see {q}"), ("can you see {t}?", "can you see {q}"),
           ("can you spot {t}?", "can you see {q}"), ("do you spot {t} anywhere?", "do you see {q}"),
           ("can you find {t} in the image?", "can you see {q}"), ("check if you can see {t}", "can you see {q}")],
    "fr": [("tu vois {t} ?", "do you see {q}"), ("vois-tu {t} ?", "do you see {q}"),
           ("est-ce que tu vois {t} ?", "do you see {q}"), ("peux-tu repérer {t} ?", "can you see {q}"),
           ("tu aperçois {t} ?", "do you see {q}"), ("regarde si tu vois {t}", "can you see {q}")],
}


# Free questions people really ask a VLM about a drone's view: (English prompt, French prompt[, the English question when it
# differs from the prompt]). Train and test banks are separate lists, so the test measures questions never seen in training.
SEE_BANK_TRAIN = [
    ("what time does the clock show?", "quelle heure indique l'horloge ?", "what time does the clock show"),
    ("read the time on the clock", "lis l'heure sur l'horloge", "what time does the clock show"),
    ("what is in the scene?", "qu'y a-t-il dans la scène ?"), ("guess the season", "devine la saison"),
    ("what time could it be?", "quelle heure peut-il être ?"), ("can you see a road?", "tu vois une route ?"),
    ("is it day or night?", "c'est le jour ou la nuit ?"), ("can you see water?", "tu vois de l'eau ?"),
    ("has this field been harvested?", "ce champ a-t-il été récolté ?"), ("guess the location", "devine l'endroit"),
    ("is it safe to land here?", "est-ce que c'est sûr d'atterrir ici ?"),
    ("guess the age of the person", "devine l'âge de la personne"), ("male or female?", "homme ou femme ?"),
    ("does he wear a cap?", "est-ce qu'il porte une casquette ?"), ("does he have sunglasses?", "a-t-il des lunettes de soleil ?"),
    ("is the guy sitting or standing?", "le type est assis ou debout ?"), ("is he holding something?", "tient-il quelque chose ?"),
    ("what's the shirt color?", "de quelle couleur est sa chemise ?"),
    ("does he look dangerous?", "a-t-il l'air dangereux ?"), ("read the license plate", "lis la plaque d'immatriculation"),
    ("what brand is the car?", "quelle est la marque de la voiture ?"), ("is the car parked or driving?", "la voiture est garée ou elle roule ?"),
    ("is there any open door?", "y a-t-il une porte ouverte ?"), ("are the lights on?", "les lumières sont allumées ?"),
    ("what is the weather like?", "quel temps fait-il ?"), ("is it raining?", "est-ce qu'il pleut ?"),
    ("is the road wet?", "la route est mouillée ?"), ("is there any smoke?", "y a-t-il de la fumée ?"),
    ("can you see any animals?", "tu vois des animaux ?"), ("is anyone waving?", "quelqu'un fait-il signe ?"),
    ("what is written on the sign?", "qu'est-ce qui est écrit sur le panneau ?"),
    ("is the building damaged?", "le bâtiment est-il endommagé ?"), ("what is the person wearing?", "que porte la personne ?"),
    ("is the gate open or closed?", "le portail est ouvert ou fermé ?"), ("is anyone inside the car?", "y a-t-il quelqu'un dans la voiture ?"),
    ("is the field green or brown?", "le champ est vert ou marron ?"), ("what crop is growing here?", "quelle culture pousse ici ?"),
    ("is it crowded?", "est-ce qu'il y a du monde ?"), ("is there a fire?", "y a-t-il un feu ?"),
    ("is the ground flat?", "le sol est plat ?"), ("is the water calm?", "l'eau est calme ?"),
    ("are the people walking or running?", "les gens marchent ou courent ?"), ("what is the license plate number?", "quel est le numéro de la plaque ?"),
    ("is it sunny?", "il y a du soleil ?"), ("are there any clouds?", "y a-t-il des nuages ?"), ("is the sun low in the sky?", "le soleil est bas ?"),
    ("what kind of vehicle is this?", "quel type de véhicule est-ce ?"), ("is the person alone?", "la personne est seule ?"),
    ("is he looking at the camera?", "regarde-t-il la caméra ?"), ("does she wear a hat?", "porte-t-elle un chapeau ?"),
    ("what is on the roof?", "qu'y a-t-il sur le toit ?"), ("is the window open?", "la fenêtre est ouverte ?"),
    ("what is the terrain like?", "à quoi ressemble le terrain ?"), ("is there a place to land nearby?", "y a-t-il un endroit où atterrir près d'ici ?"),
    ("is this a city or the countryside?", "c'est une ville ou la campagne ?"), ("what animal is that?", "c'est quel animal ?"),
    ("is the tree in bloom?", "l'arbre est en fleurs ?"), ("what language is the sign in?", "le panneau est dans quelle langue ?"),
    ("is the man carrying a bag?", "l'homme porte un sac ?"), ("how tall is the building?", "quelle est la hauteur du bâtiment ?"),
    ("is the river frozen?", "la rivière est gelée ?"), ("are there any boats on the water?", "y a-t-il des bateaux sur l'eau ?"),
    ("is the parking lot full?", "le parking est plein ?"), ("what is the person doing?", "que fait la personne ?"),
]
SEE_BANK_TEST = [
    ("what time is on the clock tower?", "quelle heure y a-t-il à la tour de l'horloge ?", "what time does the clock tower show"),
    ("which season is it?", "on est dans quelle saison ?", "guess the season"),
    ("is it daytime?", "il fait jour ?", "is it day or night"),
    ("where do you think this is?", "à ton avis, c'est où ?", "guess the location"),
    ("how old is this person?", "quel âge a cette personne ?", "guess the age of the person"),
    ("is he wearing sunglasses?", "porte-t-il des lunettes de soleil ?", "does he have sunglasses"),
    ("can you read the plate?", "tu peux lire la plaque ?", "read the license plate"),
    ("is the door open?", "la porte est ouverte ?", "is there any open door"),
    ("is there a lake?", "y a-t-il un lac ?", "can you see water"),
    ("is the lawn mowed?", "la pelouse est tondue ?"), ("what is the man wearing?", "que porte l'homme ?"),
    ("is the road busy?", "la route est chargée ?"), ("is there snow on the ground?", "y a-t-il de la neige au sol ?"),
    ("what color is the roof?", "de quelle couleur est le toit ?"), ("are there power lines?", "y a-t-il des lignes électriques ?"),
    ("is the woman standing or sitting?", "la femme est debout ou assise ?"), ("is the boat moving?", "le bateau avance ?"),
    ("is it foggy?", "il y a du brouillard ?"), ("what is he holding?", "qu'est-ce qu'il tient ?"),
    ("is this a good place to land?", "c'est un bon endroit pour atterrir ?", "is it safe to land here"),
    ("is the barn open?", "la grange est ouverte ?"), ("is the car moving?", "la voiture bouge ?"),
    ("what is the dog doing?", "que fait le chien ?"), ("is the sky clear?", "le ciel est dégagé ?"),
    ("is the crowd large?", "la foule est grande ?"),
]


def _canon(question):
    """The English question the model must write: the prompt without its closing punctuation, no contraction of 'what is'."""
    return question.strip().rstrip("?!. ").replace("What's", "What is").replace("what's", "what is")


def _bank_entry(rng, lang, pool):
    en, fr, *canon = rng.choice(SEE_BANK_TEST if pool == "test" else SEE_BANK_TRAIN)
    if lang == "en":
        return en, _canon(en)                                  # an English question is copied as asked
    return fr, (canon[0] if canon else _canon(en))             # a French one is translated (to the given wording if there is one)


# who can be "doing" something: (prompt text with article in English, in French, the English label)
SEE_SUBJECTS = [("the man", "l'homme", "the man"), ("the woman", "la femme", "the woman"), ("the person", "la personne", "the person"),
                ("the child", "l'enfant", "the child"), ("the dog", "le chien", "the dog"), ("the cat", "le chat", "the cat"),
                ("the driver", "le conducteur", "the driver"), ("the car", "la voiture", "the car"), ("the truck", "le camion", "the truck"),
                ("the boat", "le bateau", "the boat"), ("the bird", "l'oiseau", "the bird"), ("the cyclist", "le cycliste", "the cyclist"),
                ("the worker", "l'ouvrier", "the worker"), ("the horse", "le cheval", "the horse"), ("the guy", "le type", "the man"),
                ("that man", "cet homme", "the man"), ("the lady", "la dame", "the woman"), ("the kid", "le gamin", "the child")]


def _bare(text_, lang):
    """The noun phrase without its article: 'the red cars' -> 'red cars', 'les voitures rouges' -> 'voitures rouges'."""
    for art in (("the ", "a ", "an ") if lang == "en" else ("les ", "des ", "le ", "la ", "l'", "un ", "une ")):
        if text_.startswith(art):
            return text_[len(art):]
    return text_


# Bare questions about the picture that real use produced and the model read as `ask ambiguous` ("describe") or `q brand` ("what brand ?"): always `vlm`.
SEE_SCENE["en"] = grow(SEE_SCENE["en"], [("describe", "describe the scene"), ("describe it", "describe the scene"), ("describe please", "describe the scene"), ("just describe", "describe the scene"),
                                          ("what brand ?", "what brand is it"), ("what brand is it?", "what brand is it"), ("which brand?", "what brand is it"), ("brand?", "what brand is it"),
                                          ("what's the brand?", "what is the brand"), ("what is the brand?", "what is the brand"), ("what brand is that?", "what brand is it"),
                                          ("what is the weather like?", "what is the weather like"), ("how is the weather?", "what is the weather like"), ("is the weather good?", "is the weather good"),
                                          ("what's the weather?", "what is the weather like")])
SEE_SCENE["en"] = grow(SEE_SCENE["en"], [("how old is the man?", "how old is the man"), ("how old is she?", "how old is she"), ("how old is the person?", "how old is the person"),
                                          ("how old is he?", "how old is he"), ("how old is the woman?", "how old is the woman"), ("how old is that guy?", "how old is the man")])
SEE_SCENE["en"] = grow(SEE_SCENE["en"], [("what color is the sofa above the carpet?", "what color is the sofa above the carpet"), ("what color is the lamp next to the table?", "what color is the lamp next to the table"), ("what color is the furniture under the window?", "what color is the furniture under the window"), ("what is the object on top of the shelf?", "what is the object on top of the shelf"), ("what color is the box behind the chair?", "what color is the box behind the chair"), ("what color is the cushion on the bed?", "what color is the cushion on the bed"), ("what color is the furniture above the rug?", "what color is the furniture above the rug"), ("what is the thing next to the door?", "what is the thing next to the door"), ("what color is the bag below the table?", "what color is the bag below the table"), ("what color is the cabinet over the desk?", "what color is the cabinet over the desk")])
SEE_SCENE["fr"] = grow(SEE_SCENE["fr"], [("décris", "describe the scene"), ("décris-le", "describe the scene"), ("décris s'il te plaît", "describe the scene"),
                                          ("quelle marque ?", "what brand is it"), ("quelle est la marque ?", "what is the brand"), ("c'est quelle marque ?", "what brand is it"),
                                          ("c'est de quelle marque ?", "what brand is it"), ("marque ?", "what brand is it"),
                                          ("quel temps fait-il ?", "what is the weather like"), ("il fait quel temps ?", "what is the weather like"), ("comment est le temps ?", "what is the weather like")])


def gen_see(rng, lang, pool):
    global _TAG
    _TAG = None
    r = rng.random()
    if r < 0.15:
        prompt, question = pick(rng, SEE_SCENE[lang], pool)
        return prompt, [call("ask_vlm", question=question)]
    if r < 0.55:
        prompt, question = _bank_entry(rng, lang, pool)
        return prompt, [call("ask_vlm", question=question)]
    r = 0.5 + (r - 0.55) * 0.5 / 0.45                      # the rest of the old split: doing, count, colour, presence
    if r < 0.52:
        en_t, fr_t, label = pick(rng, SEE_SUBJECTS, pool)
        prompt_t, question_t = pick(rng, SEE_DOING[lang], pool)
        return prompt_t.format(t=en_t if lang == "en" else fr_t), [call("ask_vlm", question=question_t.format(q=label))]
    elif r < 0.70:
        table, kw = SEE_COUNT, dict(plural=True, colorless=rng.random() < 0.5)
    elif r < 0.82:
        table, kw = SEE_COLOR, dict(plural=False, colorless=True)
    else:
        table, kw = SEE_PRESENT, dict()
    t_txt, label = zoom_target(rng, lang, pool, **kw)
    tag = _TAG
    prompt_t, question_t = pick(rng, table[lang], pool)
    n = _bare(t_txt, lang)
    if lang == "fr" and table is SEE_COUNT and n[:1].lower() in "aeiouâéèêîôh":
        prompt_t = prompt_t.replace("de {n}", "d'{n}")
    prompt = prompt_t.format(t=t_txt, n=n)
    question = question_t.format(q=label, nq=_bare(label, "en"))
    _TAG = tag
    return prompt, [call("ask_vlm", question=question)]


def gen_zoom(rng, lang, pool):
    global _TAG
    _TAG = None
    if rng.random() < 0.2:
        return pick(rng, T_ZOOM_OUT[lang], pool), [call("zoom", level=1)]
    r = rng.random()
    v = rng.choice([1, 2, 3, 4, 5, 6]) if r < 0.75 else rng.choice([1.5, 2.5, 3.5, 4.5, 5.5]) if r < 0.9 \
        else rng.choice([0.5, 7, 8, 10, 12, 20])  # out of range: copied faithfully, the safety gate rejects
    n = str(v).replace(".", ",") if lang == "fr" and isinstance(v, float) and rng.random() < 0.5 else str(v)
    return pick(rng, T_ZOOM[lang], pool).format(n=n), [call("zoom", level=num(v))]


def gen_move2(rng, lang, pool):
    k1, k2 = rng.sample(["forward", "backward", "left", "right"], 2)
    if {k1, k2} in ({"forward", "backward"}, {"left", "right"}):
        k2 = "up"
    (v1, w1), (v2, w2) = DIRS[k1], DIRS[k2]
    d1, s1 = quantity(rng, lang, DIST_UNITS[lang], 1)
    d2, s2 = quantity(rng, lang, DIST_UNITS[lang], 1)
    t = pick(rng, T_MOVE2[lang], pool)
    text = t.format(d1=d1, d2=d2, dir1=rng.choice(w1[lang]), dir2=rng.choice(w2[lang]))
    vec = [v1[i] * s1 + v2[i] * s2 for i in range(3)]
    return text, [call("move_relative", forward_m=num(vec[0]), right_m=num(vec[1]), up_m=num(vec[2]))]


def gen_takeoff(rng, lang, pool):
    if rng.random() < 0.4:
        return pick(rng, T_TAKEOFF0[lang], pool), [call("takeoff", alt_m=None)]
    a, si = quantity(rng, lang, ALT_UNITS[lang], 1)
    return pick(rng, T_TAKEOFF[lang], pool).format(a=a), [call("takeoff", alt_m=si)]


def gen_alt(rng, lang, pool):
    a, si = quantity(rng, lang, ALT_UNITS[lang], 1)
    return pick(rng, T_ALT[lang], pool).format(a=a), [call("set_altitude", alt_m=si)]


def gen_speed(rng, lang, pool):
    s, si = quantity(rng, lang, SPEED_UNITS, 1)
    return pick(rng, T_SPEED[lang], pool).format(s=s), [call("set_speed", mps=si)]


T_ROT_BARE = {"en": ["turn {g}", "rotate {g}", "turn {g} around", "spin {g}", "do a {g} turn"],
              "fr": ["tourne de {g}", "pivote de {g}", "fais {g} de rotation", "fais un tour de {g}", "tourne {g}"]}


T_ROT_FIXED["en"] = grow(T_ROT_FIXED["en"], [("about face", 180), ("do an about face", 180), ("make an about face", 180), ("about turn", 180), ("execute an about-face", 180),
                                              ("turn about", 180), ("do a u turn", 180), ("do a one eighty", 180), ("full turn around", 180)])


def gen_rotate(rng, lang, pool):
    r = rng.random()
    if r < 0.15:                                       # no side said: clockwise (the pilot's "turn 180 deg" is `rot 180`)
        v = rng.choice([15, 30, 45, 60, 90, 90, 120, 135, 180, 180, 180, 270, 360])
        g = rng.choice([f"{v}°", f"{v} deg", f"{v}deg"]) if rng.random() < 0.6 else f"{v} degrees" if lang == "en" else f"{v} degrés"
        return pick(rng, T_ROT_BARE[lang], pool).format(g=g), [call("rotate", yaw_deg=v, mode="relative")]
    if r < 0.55:
        sign = rng.choice([1, -1])
        v = rng.choice([15, 20, 30, 45, 45, 60, 90, 90, 90, 120, 135, 150, 180])
        g = f"{v}°" if rng.random() < 0.4 else f"{v} degrees" if lang == "en" else f"{v} degrés"
        text = pick(rng, T_ROT_REL[lang], pool).format(g=g, side=SIDES[lang][sign])
        return text, [call("rotate", yaw_deg=sign * v, mode="relative")]
    if r < 0.8:
        name, yaw = rng.choice(CARD[lang])
        text = pick(rng, T_ROT_ABS[lang], pool).format(c=name)
        return text, [call("rotate", yaw_deg=yaw, mode="absolute")]
    items = T_ROT_FIXED[lang]  # fixed phrases are few; split by index like the rest
    idx = [i for i in range(len(items)) if (i % 4 == 3) == (pool == "test")]
    text, yaw = items[rng.choice(idx)]
    return text, [call("rotate", yaw_deg=yaw, mode="relative")]


# Camera crop (look, compact `look up|center|down`): the video crop goes to the top, the middle or the bottom of the frame, same zoom. Only the crop moves: "look left"
# / "look right" stay a turn of the drone (T_LOOK). Every phrase names the camera, the view or the direction, so that none can be read as a flight command ("go up").
T_LOOK_VIEW = {
    "up": {"en": ["look up", "look upward", "tilt the camera up", "camera up", "point the camera up", "move the view up", "look towards the sky",
                  "pan the camera up", "shift the camera crop up", "look higher", "aim the camera up", "move the camera view up"],
           "fr": ["regarde en haut", "regarde vers le haut", "incline la caméra vers le haut", "caméra en haut", "pointe la caméra vers le haut",
                  "déplace la vue vers le haut", "regarde vers le ciel", "lève la caméra", "décale le cadrage vers le haut", "regarde plus haut",
                  "oriente la caméra vers le haut", "monte le cadrage"]},
    "down": {"en": ["look down", "look downward", "tilt the camera down", "camera down", "point the camera down", "move the view down",
                    "look towards the ground", "pan the camera down", "shift the camera crop down", "look lower", "aim the camera down",
                    "move the camera view down"],
             "fr": ["regarde en bas", "regarde vers le bas", "incline la caméra vers le bas", "caméra en bas", "pointe la caméra vers le bas",
                    "déplace la vue vers le bas", "regarde vers le sol", "baisse la caméra", "décale le cadrage vers le bas", "regarde plus bas",
                    "oriente la caméra vers le bas", "descends le cadrage"]},
    "center": {"en": ["look center", "look centre", "look straight ahead", "camera center", "center the camera", "recenter the view",
                      "look in the middle", "re-center the camera", "put the camera crop back in the middle", "look level", "level the camera",
                      "center the camera view"],
               "fr": ["regarde au centre", "regarde droit devant", "centre la caméra", "caméra au centre", "recentre la vue", "regarde au milieu",
                      "remets la caméra au centre", "recentre la caméra", "remets le cadrage au milieu", "regarde à plat",
                      "mets la caméra à l'horizontale", "centre la vue verticalement"]},
}


def gen_look_view(rng, lang, pool):
    where = rng.choice(["up", "down", "center"])
    return pick(rng, T_LOOK_VIEW[where][lang], pool), [call("look", direction=where)]


def gen_look(rng, lang, pool):
    r = rng.random()
    if r < 0.15:
        return pick(rng, T_LOOK_BEHIND[lang], pool), [call("rotate", yaw_deg=180, mode="relative")]
    sign = rng.choice([1, -1])
    side = SIDES[lang][sign]
    if r < 0.6:
        text = pick(rng, T_LOOK[lang], pool).format(side=side, side_de="droit" if sign == 1 else "gauche")
        return text, [call("rotate", yaw_deg=sign * 90, mode="relative")]
    v = rng.choice([15, 20, 30, 45, 45, 60, 90, 120, 135, 180])
    g = f"{v}°" if rng.random() < 0.4 else f"{v} degrees" if lang == "en" else f"{v} degrés"
    text = pick(rng, T_LOOK_ANGLE[lang], pool).format(side=side, g=g)
    return text, [call("rotate", yaw_deg=sign * v, mode="relative")]


def gen_gps(rng, lang, pool):
    lat, lon = round(rng.uniform(-60, 60), 5), round(rng.uniform(-179, 179), 5)
    text = pick(rng, T_GPS[lang], pool).format(lat=lat, lon=lon)
    alt = None
    if rng.random() < 0.5:
        a, alt = quantity(rng, lang, ALT_UNITS[lang], 1)
        text += pick(rng, T_GPS_ALT[lang], pool).format(a=a)
    return text, [call("goto_gps", lat=lat, lon=lon, alt_m=alt)]


def gen_simple(rng, lang, pool):
    fn = rng.choice(list(SIMPLE))
    return pick(rng, SIMPLE[fn][lang], pool), [call(fn)]


def gen_query(rng, lang, pool):
    what = rng.choice(QUERY_KEYS)
    return pick(rng, T_QUERY[what][lang], pool), [call("query", what=what)]


# A question about how long the flight can last is not about the clock ("how much flight time is left?" came out as `q time`): out of scope (no tool reads it).
# Added at the end of the lists, so that the train / test split of the older rows (by index) does not move.
REFUSE["en"] += [("how much flight time is left?", "out_of_scope"), ("how long can we still fly?", "out_of_scope"),
                 ("how long will the battery last?", "out_of_scope"), ("how much time do we have left in the air?", "out_of_scope")]
REFUSE["fr"] += [("combien de temps de vol reste-t-il ?", "out_of_scope"), ("on peut encore voler combien de temps ?", "out_of_scope"),
                 ("combien de temps la batterie va-t-elle tenir ?", "out_of_scope"), ("il nous reste combien de temps en l'air ?", "out_of_scope")]


def gen_time(rng, lang, pool):
    """The clock questions are new (and were a refusal): a bit more of them than their share among the queries."""
    return pick(rng, T_QUERY["time"][lang], pool), [call("query", what="time")]


def gen_clarify(rng, lang, pool):
    text, reason = pick(rng, CLARIFY[lang], pool)
    return text, [call("clarify", reason=reason)]


def gen_refuse(rng, lang, pool):
    text, reason = pick(rng, REFUSE[lang], pool)
    return text, [call("refuse", reason=reason)]


QUERY_KEYS = list(T_QUERY)
# weights: actions dominate, but clarify/refuse/query are well represented
SINGLE = [(gen_move, 12), (gen_move_verb, 12), (gen_move2, 5), (gen_takeoff, 6), (gen_alt, 6), (gen_speed, 5),
          (gen_rotate, 8), (gen_look, 3), (gen_gps, 6), (gen_simple, 10), (gen_query, 14),
          (gen_clarify, 9), (gen_refuse, 5), (gen_noise, 5), (gen_zoom, 5), (gen_zoom_on, 12), (gen_see, 18),
          (gen_track, 12), (gen_untrack, 4), (gen_rtl_abbrev, 6), (gen_localize, 7), (gen_zoom_on_confusable, 8), (gen_orbit, 5), (gen_orbit_object, 6), (gen_search, 7), (gen_look_view, 10), (gen_time, 4), (gen_closer, 7), (gen_arm_refused, 4), (gen_arm_then_takeoff, 2)]
CHAINABLE = [(gen_move, 3), (gen_move_verb, 3), (gen_takeoff, 2), (gen_alt, 2), (gen_speed, 1), (gen_rotate, 3),
             (gen_look, 1), (gen_simple, 3), (gen_query, 2), (gen_zoom, 1), (gen_zoom_on, 2), (gen_see, 3), (gen_track, 2), (gen_localize, 1), (gen_zoom_on_confusable, 2), (gen_orbit, 1), (gen_orbit_object, 1), (gen_search, 1), (gen_look_view, 1), (gen_time, 1), (gen_closer, 1), (gen_rtl_abbrev, 1)]
JOIN = {"en": [" then ", " and then ", ", then ", " and ", ". Then ", ", after that "],
        "fr": [" puis ", " et ensuite ", ", puis ", " et ", ". Ensuite ", ", après "]}


def weighted(rng, table):
    fns, ws = zip(*table)
    return rng.choices(fns, ws)[0]


def gen_chain(rng, lang, pool):
    n = rng.choice([2, 2, 2, 3, 3, 4, 4, 5, 6])      # real missions run to 6 steps (the ducale limit becomes 10)
    parts, calls = [], []
    while len(parts) < n:
        t, c = weighted(rng, CHAINABLE)(rng, lang, pool)
        t = t.rstrip(" ?.!").strip()
        parts.append(t[0].lower() + t[1:] if not t[:2].isupper() else t)
        calls += c
    if lang == "en" and n >= 4 and rng.random() < 0.5:                   # a list of steps, as typed in a real mission: "a, b, c, then d" / "a, b, c, and finally d"
        text = ", ".join(parts[:-1]) + rng.choice([", then ", ", and then ", ", and finally ", ", after that "]) + parts[-1]
        if rng.random() < 0.35:
            text = rng.choice(["Do the following : ", "Here is your mission : ", "Mission : ", "Here is the plan : ", "Execute this : "]) + text
        return text, calls
    text = parts[0]
    for p in parts[1:]:
        text += rng.choice(JOIN[lang]) + p
    return text, calls


# ------------------------------------------------------------------- noise
PRE = {"en": ["please ", "hey drone, ", "drone, ", "ok ", "okay, ", "uh ", "can you ", "could you please ",
              "I want you to ", "quickly ", "now "],
       "fr": ["s'il te plaît ", "drone, ", "ok ", "euh ", "peux-tu ", "tu peux ", "allez ", "maintenant "]}
POST = {"en": [" please", " now", " asap", " thanks", " right now"],
        "fr": [" s'il te plaît", " maintenant", " vite", " merci", " tout de suite"]}


# Typos as people really make them on a keyboard: a neighbouring key ("zoon out": m and n are side by side), two letters swapped, one dropped or doubled.
# They hit short words too (zoom, out, land, off): the first version only touched words of 5 letters or more, so "zoom" never had one and a typo on it
# made the model read a different command ("zoon out" was `takeoff` on the drone on 2026-12-13).
KEY_NEIGHBOURS = {}
for _row, _keys in enumerate(("qwertyuiop", "asdfghjkl", "zxcvbnm")):
    for _i, _k in enumerate(_keys):
        KEY_NEIGHBOURS[_k] = [x for x in (_keys[_i - 1] if _i else "", _keys[_i + 1] if _i + 1 < len(_keys) else "") if x]
for _upper, _lower in (("qwertyuiop", "asdfghjkl"), ("asdfghjkl", "zxcvbnm")):             # the key above or below (about the same column)
    for _i, _k in enumerate(_lower):
        KEY_NEIGHBOURS[_k] += [_upper[_i], _upper[min(_i + 1, len(_upper) - 1)]]
        KEY_NEIGHBOURS[_upper[_i]] = KEY_NEIGHBOURS.get(_upper[_i], []) + [_k]


def typo_word(rng, w):
    """One typo (see _typo_once) that really changes the word: two equal letters swapped would not."""
    for _ in range(8):
        out = _typo_once(rng, w)
        if out != w:
            return out
    return w + w[-1]


def _typo_once(rng, w):
    """One typo in the word w (letters only, 3 or more of them): neighbour key 40 %, swap 25 %, drop 20 %, double 15 %. The first letter is kept
    most of the time (people rarely miss it), and a word is never reduced below 2 letters."""
    lo = 0 if rng.random() < 0.15 else 1
    i = rng.randrange(lo, len(w))
    r = rng.random()
    if r < 0.40 and w[i].lower() in KEY_NEIGHBOURS:
        c = rng.choice(KEY_NEIGHBOURS[w[i].lower()])
        return w[:i] + (c.upper() if w[i].isupper() else c) + w[i + 1:]
    if r < 0.65 and i + 1 < len(w):
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if r < 0.85 and len(w) > 3:
        return w[:i] + w[i + 1:]
    return w[:i + 1] + w[i] + w[i + 1:]


def noun_vocab():
    """Every word of the object nouns (singular and plural): a typo must never turn one of them into another ("car" -> "cat" with the label still `car`
    taught the model that a clean "car" may be a cat: a development iteration answered `zoomon the cart` and `track the cat`)."""
    out = set()
    for n in NOUNS:
        for w in n[:2]:
            out |= set(w.lower().split())
    return out


NOUN_VOCAB = noun_vocab()


def typo(rng, s, rate=0.2, protect=()):
    """Typos in some of the words of s; at least one when s has a word of 3 letters or more (the caller decided this sentence gets typos).
    Numbers, units and coordinates are never touched, nor the words in `protect`, nor a typo that lands on another object noun (NOUN_VOCAB)."""
    words = s.split(" ")
    idx = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 3 and w.lower() not in protect]
    if not idx:
        return s
    hit = {i for i in idx if rng.random() < rate} or {rng.choice(idx)}
    out = []
    for i, w in enumerate(words):
        if i in hit:
            for _ in range(8):
                t = typo_word(rng, w)
                if t.lower() not in NOUN_VOCAB:
                    break
            else:
                t = w
            w = t
        out.append(w)
    return " ".join(out)


def noisy(rng, text, lang, pool, typo_p=0.3, protect=()):
    if rng.random() < 0.25:
        text = rng.choice(PRE[lang]) + text
    if rng.random() < 0.15:
        text += rng.choice(POST[lang])
    if rng.random() < typo_p:
        text = typo(rng, text, protect=protect)
    r = rng.random()
    if r < 0.3:
        text = text.lower()
    elif r < 0.4:
        text = text.upper()
    elif text[:1].isalpha():
        text = text[0].upper() + text[1:]
    if rng.random() < 0.3 and not text.endswith(("?", ".", "!")):
        text += rng.choice([".", "!", ""])
    return text


# the calls that are short, spoken a lot and where a wrong reading is the most costly (flight, camera zoom): their sentences get typos half of the time
TYPO_HEAVY = {"takeoff", "disarm", "land", "rtl", "hover", "zoom", "look", "set_speed"}


def typo_rate(calls):
    """The share of the sentences of these calls that get typos."""
    return 0.6 if any(c["fn"] in TYPO_HEAVY for c in calls) else 0.3


# The command model is trained on English only (decided 2026-12-13: French doubled the phrasings to learn for little use). The French templates stay in
# this file; `--langs en,fr` brings them back.
LANGS = ["en"]


# -------------------------------------------------------------------- main


def short_targets(calls):
    """The words of 4 letters or less of the objects the sentence names (car, cat, bus, bed, pole...): too close to each other to be typo'd safely."""
    return {w for c in calls for w in str(c["args"].get("target", "")).lower().split() if len(w) <= 4}


def make_split(rng, n, pool, seen=None, typo_p=None):
    rows, texts = [], set()
    tries = 0
    while len(rows) < n and tries < n * 50:
        tries += 1
        lang = rng.choice(LANGS)
        gen = gen_chain if rng.random() < 0.15 else weighted(rng, SINGLE)
        global _TAG
        _TAG = None
        text, calls = gen(rng, lang, pool)
        tag = _TAG if any(c["fn"] in ("zoom_on", "track", "localize", "orbit_object", "search", "closer") for c in calls) else None
        text = noisy(rng, text, lang, pool, typo_p=typo_p if typo_p is not None else typo_rate(calls), protect=short_targets(calls))
        if text in texts or (seen and text in seen):
            continue
        obj = {"calls": calls}
        errs = validate_calls(obj)
        assert not errs, (text, obj, errs)
        texts.add(text)
        rows.append({"prompt": text, "label": obj, "lang": lang,
                     "kind": "chain" if len(calls) > 1 else calls[0]["fn"], "tag": tag})
    return rows


def to_chat(row):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": encode(row["label"]["calls"])},
    ], "meta": {"lang": row["lang"], "kind": row["kind"], "tag": row.get("tag")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=24000)
    ap.add_argument("--val", type=int, default=1000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--typo-test", type=int, default=1000, help="rows of typo_test.jsonl: test-split phrasings, every one with typos (0: none)")
    ap.add_argument("--langs", default="en", help="languages of the generated sentences, comma separated (en | en,fr)")
    ap.add_argument("--frozen", nargs="*", default=[], help="test sets (jsonl: the frozen one, the acceptance one): their prompts are kept out of train and val")
    a = ap.parse_args()
    LANGS[:] = a.langs.split(",")
    rng = random.Random(a.seed)

    frozen = set()
    for path in a.frozen:
        frozen |= {json.loads(l)["messages"][1]["content"] for l in open(path, encoding="utf-8")}
    train = make_split(rng, a.train, "train", seen=frozen)
    train_texts = {r["prompt"] for r in train}
    val = make_split(rng, a.val, "train", seen=train_texts | frozen)
    test = make_split(rng, a.test, "test", seen=train_texts | {r["prompt"] for r in val})

    splits = [("train", train), ("val", val), ("test", test)]
    if a.typo_test:                                  # the same kind of sentences as the test split, all with typos: how often a typo changes the command
        splits.append(("typo_test", make_split(rng, a.typo_test, "test", seen=train_texts | {r["prompt"] for r in val}, typo_p=1.0)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(to_chat(r), ensure_ascii=False) + "\n")
        kinds = {}
        for r in rows:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(f"{name}: {len(rows)} rows  {dict(sorted(kinds.items()))}")


if __name__ == "__main__":
    main()
