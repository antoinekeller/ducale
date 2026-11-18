#!/usr/bin/env python3
"""Draw a checkerboard for camera calibration (OpenCV), sized for a screen, and optionally show it fullscreen.

    .venv/bin/python tools/calibration/checkerboard.py            # writes checkerboard_9x6.png (+ .json) next to this file
    .venv/bin/python tools/calibration/checkerboard.py --show     # also shows it fullscreen at 100 % (q or Esc closes it)

The pattern is COLS x ROWS *inner corners* (9 x 6 by default, so 10 x 7 squares), which is what cv2.findChessboardCorners and
cv2.calibrateCamera want. Squares are a whole number of screen pixels (no scaling, no blur) and the board keeps a white margin of
at least one square on every side (the detector needs it). The image has exactly the screen's resolution so that it can be shown
pixel for pixel.

The physical size of a square is `square_px x (screen width in mm / screen width in px)`. The width in mm comes from the display's
EDID (xrandr), which is often rounded: MEASURE a row of squares with a ruler once the board is on the screen, and put the result in
the .json (`square_mm_measured`); calibration needs the real size to give a metric result (focal lengths in pixels do not).
"""
import argparse
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def screen_from_xrandr():
    """((width_px, height_px), (width_mm, height_mm)) of the primary (else the first connected) output, or None."""
    try:
        out = subprocess.run(["xrandr", "--query"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [ln for ln in out.splitlines() if " connected" in ln]
    lines.sort(key=lambda ln: " primary " not in ln)
    for ln in lines:
        m = re.search(r"(\d+)x(\d+)\+\d+\+\d+.*?(\d+)mm x (\d+)mm", ln)
        if m and int(m.group(3)) > 0:
            return (int(m.group(1)), int(m.group(2))), (int(m.group(3)), int(m.group(4)))
    return None


def make_board(cols, rows, square_px, screen_w, screen_h):
    """A white (screen_h x screen_w) image with the board centred; returns (image, (x0, y0) of the board's top-left corner)."""
    nx, ny = cols + 1, rows + 1
    if (nx + 2) * square_px > screen_w or (ny + 2) * square_px > screen_h:
        raise SystemExit(f"{nx}x{ny} squares of {square_px} px (+ a one-square margin) do not fit {screen_w}x{screen_h}")
    img = np.full((screen_h, screen_w), 255, np.uint8)
    x0, y0 = (screen_w - nx * square_px) // 2, (screen_h - ny * square_px) // 2
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:                                    # top-left square is black
                img[y0 + j * square_px:y0 + (j + 1) * square_px, x0 + i * square_px:x0 + (i + 1) * square_px] = 0
    return img, (x0, y0)


def show(img, name="checkerboard (q or Esc to close)"):
    cv2.namedWindow(name, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(name, img)
    while cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1:
        if cv2.waitKey(100) in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cols", type=int, default=9, help="inner corners along the width (default 9)")
    ap.add_argument("--rows", type=int, default=6, help="inner corners along the height (default 6)")
    ap.add_argument("--screen", metavar="WxH", help="screen resolution in pixels (default: ask xrandr)")
    ap.add_argument("--screen-mm", metavar="WxH", help="screen size in millimetres (default: ask xrandr; rounded by the display)")
    ap.add_argument("--square-px", type=int, help="square size in pixels (default: the largest that fits with a margin)")
    ap.add_argument("--out", help="output PNG (default checkerboard_COLSxROWS.png next to this script)")
    ap.add_argument("--show", action="store_true", help="show it fullscreen after writing it")
    a = ap.parse_args(argv)

    found = screen_from_xrandr()
    if a.screen:
        px = tuple(int(v) for v in a.screen.lower().split("x"))
    elif found:
        px = found[0]
    else:
        raise SystemExit("cannot read the screen size: pass --screen WxH")
    if a.screen_mm:
        mm = tuple(int(v) for v in a.screen_mm.lower().split("x"))
    else:
        mm = found[1] if found else None
    nx, ny = a.cols + 1, a.rows + 1
    square_px = a.square_px or min(px[0] // (nx + 2), px[1] // (ny + 2))
    img, (x0, y0) = make_board(a.cols, a.rows, square_px, *px)

    # the board must be one the detector accepts
    ok, corners = cv2.findChessboardCorners(img, (a.cols, a.rows))
    if not ok:
        raise SystemExit("OpenCV does not find the pattern in the image it was given: something is wrong with the sizes")

    out = a.out or os.path.join(HERE, f"checkerboard_{a.cols}x{a.rows}.png")
    cv2.imwrite(out, img)
    mm_per_px = mm[0] / px[0] if mm else None
    meta = {"pattern": "chessboard", "cols_inner_corners": a.cols, "rows_inner_corners": a.rows, "squares": [nx, ny],
            "square_px": square_px, "image_px": list(px), "board_px": [nx * square_px, ny * square_px],
            "screen_mm_edid": list(mm) if mm else None,
            "square_mm_nominal": round(square_px * mm_per_px, 2) if mm_per_px else None,
            "square_mm_measured": None}
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print(f"wrote {out} ({px[0]}x{px[1]}), {nx}x{ny} squares of {square_px} px = {a.cols}x{a.rows} inner corners; "
          f"OpenCV finds all {len(corners)} of them")
    if mm_per_px:
        print(f"nominal square: {meta['square_mm_nominal']} mm (screen {mm[0]}x{mm[1]} mm from the display, rounded). "
              f"Measure a row of squares with a ruler and put the real size of ONE square in the .json (square_mm_measured).")
    if a.show:
        show(img)


if __name__ == "__main__":
    sys.exit(main())
