"""The geometry of "zoom on the shoes", done by ducale so that every stage is a step of the plan.

`ducale` calls the camera API's parts, one request and one step each: `/vlm/encode`, `/vlm/detect` on the encoded image, then `POST /view` on the first
detection (there is no one-call `/zoom_on` any more: nothing used it, removed 2026-12-15). This module picks the view.

Boxes are (x0, y0, x1, y1) in pixels of the 3840x2160 source frame; a view is (cx, cy, zoom).
"""
SRC_W, SRC_H = 3840, 2160
ZOOM_MIN, ZOOM_MAX = 1.0, 6.0
PADDING = 1.6                  # final window = box x padding
DURATION = 2.0                 # the zoom animation, seconds


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def look_view(view, where):
    """(cx, cy, zoom) of the window moved to the top ("up"), the middle ("center") or the bottom ("down") of the frame: same zoom, same horizontal
    position. At x1 the window is the whole frame, so all three are the same view."""
    cx, cy, zoom = view
    half_h = SRC_H / zoom / 2.0
    return cx, {"up": half_h, "center": SRC_H / 2.0, "down": SRC_H - half_h}[where], zoom


def enclosing(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def view_for_box(box, padding=PADDING):
    """(cx, cy, zoom): centred on the box, which fits with `padding` margin in the 16:9 window; zoom within the camera's range."""
    bw, bh = max(box[2] - box[0], 1.0), max(box[3] - box[1], 1.0)
    zoom = min(SRC_W / (bw * padding), SRC_H / (bh * padding))
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, clamp(zoom, ZOOM_MIN, ZOOM_MAX))
