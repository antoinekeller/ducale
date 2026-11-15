"""The geometry of "zoom on the shoes", done by ducale so that every stage is a step of the plan.

The camera API's own `POST /zoom_on` does all of this in one call (find, refine, zoom). `ducale` calls its parts instead:
`/vlm/encode`, `/vlm/detect` on the encoded image, then `POST /view`, and uses the functions below to pick the box and the view
(the same rules as platform/jetson/services/vision-api/vision-api.py: a test keeps the two in step).

Boxes are (x0, y0, x1, y1) in pixels of the 3840x2160 source frame; a view is (cx, cy, zoom).
"""
SRC_W, SRC_H = 3840, 2160
ZOOM_MIN, ZOOM_MAX = 1.0, 6.0
PADDING = 1.6                  # final window = box x padding
DURATION = 2.0                 # the final zoom animation, seconds
REFINE_CONTEXT = 3.0           # the closer view is a window of at least box x this
REFINE_OVERHEAD = 0.3          # snapshot + I/O around the second VLM pass (s)
COARSE_MARGIN = 1.0            # the first move outlasts the second pass by this (s)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def enclosing(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def view_for_box(box, padding=PADDING):
    """(cx, cy, zoom): centred on the box, which fits with `padding` margin in the 16:9 window; zoom within the camera's range."""
    bw, bh = max(box[2] - box[0], 1.0), max(box[3] - box[1], 1.0)
    zoom = min(SRC_W / (bw * padding), SRC_H / (bh * padding))
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, clamp(zoom, ZOOM_MIN, ZOOM_MAX))


def wide_view_for_box(box, padding=PADDING):
    """The window to fly to while the second pass looks again: wider than the final one."""
    return view_for_box(box, max(padding * 1.8, REFINE_CONTEXT))


def coarse_move_duration(timings, duration=DURATION):
    """How long the move to the wide window lasts: longer than the second pass, estimated from the first pass's encode + detect time."""
    expected = timings.get("encode", 2.0) + timings.get("detect", 1.0) + REFINE_OVERHEAD
    return round(max(duration, expected + COARSE_MARGIN), 2)


def refine_choice(first, boxes):
    """Among the boxes of the second pass, the object of the first pass (all of the overlapping ones, enclosed); None if none overlaps."""
    near = [b for b in boxes if intersection(b, first) > 0]
    return enclosing(near) if near else None
