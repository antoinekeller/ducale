#!/usr/bin/env python3
"""Capture camera-calibration frames of the checkerboard on the Jetson, at the camera's full resolution (3840x2160, no zoom, no crop).

Run it ON THE JETSON, with the camera free (the video service holds /dev/video0, so stop it first and start it again after):

    sudo systemctl stop video-keepalive video-streaming
    python3 capture.py                       # frames go to ~/calibration/<date-time>/
    sudo systemctl start video-streaming video-keepalive

Show tools/calibration/checkerboard_9x6.png fullscreen on a screen and move the camera, or the screen, around. The script watches the
camera, and saves a frame by itself when ALL of this holds: the whole board is found (9 x 6 inner corners), it has not moved for
two consecutive looks (no motion blur), and it is a new pose (a different place in the image, distance or tilt than every frame
already saved). It prints what it saved and which parts of the image and which tilts are still missing. Ctrl-C ends early; it also
ends at --count frames.

Good calibration data: the board in every part of the image (corners and edges included, not just the middle), near and far (large
and small in the image), tilted left, right, up and down by up to about 45 degrees, always entirely in view, held steady, in even
light without glare on the screen. 25 to 40 frames are plenty.

Frames are written as JPEG quality 100 at the camera's resolution. A calibration is valid for the resolution it was made at:
intrinsics for another resolution follow from these by scaling (and by shifting the principal point for a crop).
The camera's controls (focus, exposure...) are saved in capture.json; focus must be fixed, since the intrinsics change with it.

--source takes a video file or an image-sequence pattern instead of the camera (used by the tests, and to re-run on a recorded video).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time

try:
    import cv2
    import numpy as np
except ImportError as e:                                   # pragma: no cover
    sys.exit(f"{e}: needs OpenCV and numpy for python3 (on the Jetson: sudo apt install python3-opencv python3-numpy)")

FULL = (3840, 2160)
GRID = 3                                                   # coverage is reported on a 3 x 3 grid of the image


# -- pose of the board in the image: where, how big, how tilted --------------------------------------------------------

def orient(corners):
    """Corner order as the detector gives it can be flipped by 180 degrees; make index 0 the upper end."""
    c = corners.reshape(-1, 2)
    return c[::-1] if c[0][1] > c[-1][1] else c


def signature(corners, cols, rows, size):
    """(cx, cy, scale, skew_h, skew_v) of a found board. cx, cy: centre as a fraction of the image; scale: sqrt of the board's area
    as a fraction of the image's; skew_h: how much shorter the far horizontal edge is than the near one ((top - bottom) / mean),
    skew_v the same for the vertical edges: both are 0 when the board faces the camera."""
    c = orient(corners)
    tl, tr, bl, br = c[0], c[cols - 1], c[(rows - 1) * cols], c[-1]
    w, h = size
    cx, cy = c[:, 0].mean() / w, c[:, 1].mean() / h
    area = 0.5 * abs((tr[0] - tl[0]) * (bl[1] - tl[1]) - (bl[0] - tl[0]) * (tr[1] - tl[1])) \
        + 0.5 * abs((tr[0] - br[0]) * (bl[1] - br[1]) - (bl[0] - br[0]) * (tr[1] - br[1]))
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    return (float(cx), float(cy), float(math.sqrt(area / (w * h))),
            float((top - bottom) / ((top + bottom) / 2)), float((left - right) / ((left + right) / 2)))


def is_new(sig, saved, step=1.0):
    """A pose is new when it differs enough from every saved one in at least one way: position (8 % of the image), size (15 %),
    or tilt (0.08 of an edge's length)."""
    for s in saved:
        d = max(abs(sig[0] - s[0]) / 0.08, abs(sig[1] - s[1]) / 0.08, abs(sig[2] - s[2]) / (0.15 * max(s[2], 1e-6)),
                abs(sig[3] - s[3]) / 0.08, abs(sig[4] - s[4]) / 0.08)
        if d < step:
            return False
    return True


def coverage(saved):
    """What the saved poses have covered: cells of the image where the board's centre was, near/far, tilts."""
    cells = {(min(GRID - 1, int(s[0] * GRID)), min(GRID - 1, int(s[1] * GRID))) for s in saved}
    scales = [s[2] for s in saved]
    return {"cells": len(cells), "of": GRID * GRID, "missing_cells": [(i, j) for j in range(GRID) for i in range(GRID) if (i, j) not in cells],
            "near_far": (min(scales), max(scales)) if scales else None,
            "tilt_h": (min(s[3] for s in saved), max(s[3] for s in saved)) if saved else None,
            "tilt_v": (min(s[4] for s in saved), max(s[4] for s in saved)) if saved else None}


def advice(saved):
    """A short sentence on what is still missing."""
    if not saved:
        return "show the board to the camera"
    c, tips = coverage(saved), []
    names = {0: "left", 1: "centre", 2: "right"}
    rows = {0: "top", 1: "middle", 2: "bottom"}
    if c["missing_cells"]:
        tips.append("put the board at: " + ", ".join(f"{rows[j]}-{names[i]}" for i, j in c["missing_cells"][:4]))
    lo, hi = c["near_far"]
    if hi < 1.5 * lo:
        tips.append("vary the distance (nearer and farther)")
    if c["tilt_h"][0] > -0.05 or c["tilt_h"][1] < 0.05:
        tips.append("tilt it left and right")
    if c["tilt_v"][0] > -0.05 or c["tilt_v"][1] < 0.05:
        tips.append("tilt it up and down")
    return "; ".join(tips) or "coverage looks good"


# -- frame sources ----------------------------------------------------------------------------------------------------

class Device:
    """/dev/video0 in MJPEG at full resolution. A thread keeps taking frames off the driver so that the one we look at is the newest,
    not one that waited in the queue while the board was being searched for."""

    def __init__(self, path, size, fps):
        self.cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}. If the video service is running it holds the camera: "
                             "sudo systemctl stop video-keepalive video-streaming")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._want, self._ready, self._stop, self._frame = threading.Event(), threading.Event(), threading.Event(), None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            if not self.cap.grab():
                time.sleep(0.01)
                continue
            if self._want.is_set():
                ok, frame = self.cap.retrieve()
                self._frame = frame if ok else None
                self._want.clear()
                self._ready.set()

    def read(self):
        self._ready.clear()
        self._want.set()
        return self._frame if self._ready.wait(3.0) else None

    def close(self):
        self._stop.set()
        self._thread.join(2)
        self.cap.release()


class File:
    """A recorded video or an image sequence (frame_%04d.png): every frame in order, then the end."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


def camera_controls(path="/dev/video0"):
    try:
        return subprocess.run(["v4l2-ctl", "-d", path, "--list-ctrls"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def autofocus_on(controls):
    """True if `v4l2-ctl --list-ctrls` shows an automatic-focus control set to 1."""
    return any("focus" in ln and "auto" in ln and "value=1" in ln.replace(" ", "") for ln in controls.splitlines())


# -- the capture loop -------------------------------------------------------------------------------------------------

def find_board(frame, cols, rows, scale):
    """Corners in full-resolution pixels, or None. The search runs on a reduced copy (full resolution is slow)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else gray
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(small, (cols, rows), flags)
    return corners.reshape(-1, 2) / scale if ok else None


def run(source, out_dir, cols=9, rows=6, count=30, detect_scale=0.5, still_px=3.0, pause=1.0, max_seconds=0, log=print):
    """Look at frames until `count` good, new poses are saved (or the source ends, Ctrl-C, max_seconds). Returns the saved poses."""
    os.makedirs(out_dir, exist_ok=True)
    saved, previous, last_save, size, seen, t0 = [], None, 0.0, None, 0, time.time()
    try:
        while len(saved) < count and not (max_seconds and time.time() - t0 > max_seconds):
            frame = source.read()
            if frame is None:
                if isinstance(source, File):
                    break                                  # the recording ended
                continue
            seen += 1
            h, w = frame.shape[:2]
            if size is None:
                size = (w, h)
                log(f"camera frames are {w}x{h}")
            corners = find_board(frame, cols, rows, detect_scale)
            if corners is None:
                previous = None
                continue
            steady = previous is not None and float(np.abs(corners - previous).max()) < still_px
            previous = corners
            if not steady or time.time() - last_save < pause:
                continue
            sig = signature(corners, cols, rows, size)
            if not is_new(sig, saved):
                continue
            path = os.path.join(out_dir, f"frame_{len(saved) + 1:04d}.jpg")
            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 100])
            saved.append(sig)
            last_save = time.time()
            log(f"saved {len(saved)}/{count}  {os.path.basename(path)}  centre=({sig[0]:.2f},{sig[1]:.2f}) size={sig[2]:.2f} "
                f"tilt=({sig[3]:+.2f},{sig[4]:+.2f})  -> {advice(saved)}")
    except KeyboardInterrupt:
        log("stopped")
    return saved, size, seen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default="/dev/video0", help="the camera (default /dev/video0), or a video file / image-sequence pattern")
    ap.add_argument("--out", help="output folder (default ~/calibration/<date-time>)")
    ap.add_argument("--count", type=int, default=30, help="frames to save (default 30)")
    ap.add_argument("--cols", type=int, default=9, help="inner corners along the width (default 9)")
    ap.add_argument("--rows", type=int, default=6, help="inner corners along the height (default 6)")
    ap.add_argument("--size", default="3840x2160", help="camera frame size (default 3840x2160, the full sensor)")
    ap.add_argument("--fps", type=int, default=20, help="camera frame rate (default 20, what 4K MJPEG gives)")
    ap.add_argument("--detect-scale", type=float, default=0.5, help="search for the board on a copy at this scale (default 0.5)")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after this long (default: no limit)")
    a = ap.parse_args(argv)

    out = a.out or os.path.expanduser(time.strftime("~/calibration/%Y%m%d-%H%M%S"))
    want = tuple(int(v) for v in a.size.lower().split("x"))
    from_camera = a.source.startswith("/dev/")
    source = Device(a.source, want, a.fps) if from_camera else File(a.source)
    print(f"capturing into {out}: {a.count} frames of a {a.cols}x{a.rows} checkerboard; Ctrl-C ends early")
    if from_camera:
        ctrls = camera_controls(a.source)
        if autofocus_on(ctrls):
            print("WARNING: autofocus looks ON; intrinsics change with focus, lock it before calibrating")
    else:
        ctrls = ""
    try:
        saved, size, seen = run(source, out, a.cols, a.rows, a.count, a.detect_scale, max_seconds=a.max_seconds)
    finally:
        source.close()
    if size and from_camera and size != want:
        print(f"WARNING: asked for {want[0]}x{want[1]} but the camera gives {size[0]}x{size[1]}")
    meta = {"pattern": "chessboard", "cols_inner_corners": a.cols, "rows_inner_corners": a.rows,
            "image_size": list(size) if size else None, "frames": len(saved), "frames_looked_at": seen,
            "source": a.source, "controls": ctrls, "coverage": coverage(saved) if saved else None,
            "poses": [list(s) for s in saved], "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out, "capture.json"), "w") as f:
        json.dump(meta, f, indent=2, default=list)
        f.write("\n")
    print(f"{len(saved)} frames in {out}" + (f"; coverage: {advice(saved)}" if saved else ""))
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
