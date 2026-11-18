"""Follow an object with the camera: an OpenCV tracker on full-view snapshots steers the camera's crop (POST /view).

The video the camera shows is a window cut from the 3840x2160 frame (virtual pan and zoom). `GET /snapshot` at zoom 1 gives the WHOLE
field of view, scaled to 1280x720, whatever window is showing, so the object is always in the picture and the crop can chase it:
the tracker looks at the whole view, the crop only follows. The tracker is initialised on the box the VLM found, and since the VLM
needs a few seconds (encode, detect) during which the object moves, a recorder keeps the snapshots taken meanwhile: the tracker is
initialised on the one that matches the picture the VLM saw and runs through the later ones to catch up with now.

    recorder = Recorder(camera).start()           # before the encode request
    ... encode, detect, zoom ...
    follower = start_following(camera, recorder, "the car", box_src, t_encode, zoom, notify)

Needs OpenCV (opencv-contrib for CSRT / KCF; MIL, in the main package, is the fallback). `notify` is called from the tracker's thread with
{"kind": "started" | "lost" | "stopped" | "error", "text": ..., "target": ...}.
"""
import os
import threading
import time
from collections import deque

from . import zoom as zm
from .errors import CameraError

TRACKERS = ("csrt", "kcf", "mil")         # best first; DUCALE_TRACKER=kcf (or csrt, mil) picks one
MAX_BACKLOG = 4                           # when the tracker is slower than the snapshots, only the newest frames are used
LOST_AFTER = 12                           # consecutive failed updates before the object counts as lost (about 2 s)
DEADZONE = 0.04                           # the crop does not move while the object is within this fraction of the crop's size
SMOOTH = 0.5                              # weight of the newest position in the smoothed one
MIN_MATCH = 0.25                          # a box whose picture matches the object's (correlation) less than this counts as a miss
MOVE_SECONDS = 0.4                        # each steering command animates the crop over this long (the video API keeps its velocity)


def opencv_dir():
    """A folder with its own OpenCV build that ducale prefers to the system's, or None: $DUCALE_OPENCV, else <install folder>/pylib when it holds cv2.
    The Jetson's OpenCV (JetPack) has no CSRT or KCF; a contrib wheel put there (pip3 install --target ~/drone-ai/pylib --no-deps
    opencv-contrib-python-headless) gives them to ducale without replacing the system's OpenCV for the other programs."""
    for d in (os.environ.get("DUCALE_OPENCV"), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pylib")):
        if d and os.path.isdir(os.path.join(d, "cv2")):
            return d
    return None


def cv():
    """(cv2, numpy), imported on use: tracking is the only part of ducale that needs OpenCV."""
    import sys
    if "cv2" not in sys.modules and opencv_dir() and opencv_dir() not in sys.path:
        sys.path.insert(0, opencv_dir())              # before the first import: a module cannot be swapped afterwards
    try:
        import cv2
        import numpy as np
    except ImportError as e:
        raise RuntimeError(f"tracking needs OpenCV and numpy for python3 ({e}); on the Jetson: sudo apt install python3-opencv") from None
    return cv2, np


def make_tracker(name=None):
    """-> (name, a new OpenCV tracker). The first available of CSRT, KCF, MIL (or the one asked for first)."""
    cv2, _ = cv()
    wanted = (name or os.environ.get("DUCALE_TRACKER") or "").lower()
    order = ([wanted] if wanted in TRACKERS else []) + [t for t in TRACKERS if t != wanted]
    for n in order:
        for ns in (getattr(cv2, "legacy", None), cv2):
            create = getattr(ns, f"Tracker{n.upper()}_create", None) if ns is not None else None
            if create is not None:
                try:
                    return n, create()
                except Exception:
                    continue
    raise RuntimeError("this OpenCV has no CSRT, KCF or MIL tracker (opencv-contrib-python has them all)")


def patch(img, box, size=24):
    """The picture inside `box` (x, y, w, h), grey, reduced to size x size, zero mean and unit length (None if the box is outside the picture)."""
    cv2, np = cv()
    x, y, w, h = (int(round(v)) for v in box)
    h_img, w_img = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w_img, x + w), min(h_img, y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    n = float(np.linalg.norm(g))
    return g / n if n > 1e-6 else None


def match(a, b):
    """Correlation of two patches (1 = the same picture, about 0 = unrelated)."""
    return 0.0 if a is None or b is None else float((a * b).sum())


def decode(jpeg):
    cv2, np = cv()
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise CameraError("the camera API gave a picture that is not a JPEG")
    return img


class Recorder:
    """Takes snapshots of the whole view as fast as the camera API gives them (at most 12 a second), keeping the last `window` seconds of
    them (JPEG bytes) with the time each was taken. It stops by itself after `ttl` seconds unless a Follower took it over (a plan that
    fails half-way must not leave it running)."""

    def __init__(self, camera, window=20.0, ttl=60.0, min_period=0.08):
        self.camera, self.frames, self.ttl, self.window, self.min_period = camera, deque(), ttl, window, min_period
        self.seq, self.error, self.adopted = 0, None, False
        self._lock, self._stop = threading.Lock(), threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.started = time.time()

    def start(self):
        self.started = time.time()
        self.thread.start()
        return self

    def _run(self):
        fails = 0
        while not self._stop.is_set():
            if not self.adopted and time.time() - self.started > self.ttl:
                break
            t0 = time.time()
            try:
                jpeg = self.camera.snapshot()
            except CameraError as e:
                fails += 1
                self.error = str(e)
                if fails >= 10:
                    break
                self._stop.wait(0.3)
                continue
            fails = 0
            with self._lock:
                self.seq += 1
                self.frames.append((self.seq, (t0 + time.time()) / 2, jpeg))
                while len(self.frames) > 1 and (time.time() - self.frames[0][1] > self.window or len(self.frames) > 400):
                    self.frames.popleft()
            self._stop.wait(max(0.0, self.min_period - (time.time() - t0)))

    def since(self, seq):
        with self._lock:
            return [f for f in self.frames if f[0] > seq]

    def alive(self):
        return self.thread.is_alive()

    def stop(self):
        self._stop.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(2)


def pick_start(frames, t_ref):
    """Of the recorded frames, the one taken closest to t_ref (when the encode request was sent: the picture the VLM saw)."""
    return min(frames, key=lambda f: abs(f[1] - t_ref))


def steer(target, view, zoom, deadzone=DEADZONE):
    """The centre to send the crop to so that it follows `target` (x, y in source pixels), or None while the target is inside the dead zone
    around the crop's centre `view`. The centre is held where the crop can really be (it never leaves the frame)."""
    half_w, half_h = zm.SRC_W / zoom / 2, zm.SRC_H / zoom / 2
    tx, ty = zm.clamp(target[0], half_w, zm.SRC_W - half_w), zm.clamp(target[1], half_h, zm.SRC_H - half_h)
    if abs(tx - view[0]) < deadzone * 2 * half_w and abs(ty - view[1]) < deadzone * 2 * half_h:
        return None
    return tx, ty


class Follower:
    """The tracker and the thread that feeds it frames and moves the crop. Created by start_following()."""

    def __init__(self, camera, recorder, tracker, tracker_name, target, zoom, view, scale, notify, last_seq, ref=None):
        self.camera, self.recorder, self.tracker, self.tracker_name = camera, recorder, tracker, tracker_name
        self.ref_first, self.ref_now = ref, ref          # what the object looked like at the start, and a slowly adapting copy
        self.target, self.zoom, self.view, self.scale, self.notify = target, zoom, view, scale, notify
        self.last_seq, self.lost, self.center, self.smooth = last_seq, 0, None, None
        self.frames_seen, self.fps_t0, self.fps = 0, time.time(), 0.0
        self._stop, self.thread, self.ended = threading.Event(), None, False

    def update(self, frame_jpeg):
        """One tracker step on a recorded frame; returns True if the object was found. Sets self.center (source pixels)."""
        img = decode(frame_jpeg)
        ok, box = self.tracker.update(img)
        x, y, w, h = box
        if not ok or w < 4 or h < 4:
            self.lost += 1
            return False
        if self.ref_first is not None:                    # OpenCV's trackers say "found" even when they drifted onto the background
            now = patch(img, box)
            score = max(match(now, self.ref_first), match(now, self.ref_now))
            if score < MIN_MATCH:
                self.lost += 1
                return False
            if score > 0.6:                               # the object changes slowly (turns, gets closer): follow its look
                self.ref_now = 0.9 * self.ref_now + 0.1 * now
        self.lost = 0
        self.center = ((x + w / 2) * self.scale, (y + h / 2) * self.scale)
        self.smooth = self.center if self.smooth is None else (
            (1 - SMOOTH) * self.smooth[0] + SMOOTH * self.center[0], (1 - SMOOTH) * self.smooth[1] + SMOOTH * self.center[1])
        return True

    def catch_up(self):
        """Run the tracker over every recorded frame after the starting one, now. False if the object was lost on the way."""
        for seq, _, jpeg in self.recorder.since(self.last_seq):
            self.last_seq = seq
            if not self.update(jpeg) and self.lost >= LOST_AFTER:
                return False
        return self.center is not None

    def move(self):
        """Send the crop after the (smoothed) position, unless it is already within the dead zone."""
        if self.smooth is None:
            return
        goal = steer(self.smooth, self.view, self.zoom)
        if goal is None:
            return
        self.camera.set_view(goal[0], goal[1], self.zoom, MOVE_SECONDS)
        self.view = goal

    def start(self):
        self.recorder.adopted = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        reason = "stopped"
        try:
            while not self._stop.is_set():
                frames = self.recorder.since(self.last_seq)
                if not frames:
                    if not self.recorder.alive():
                        raise CameraError(self.recorder.error or "the camera stopped giving pictures")
                    self._stop.wait(0.02)
                    continue
                for seq, _, jpeg in frames[-MAX_BACKLOG:]:          # behind: skip the stale ones
                    self.last_seq = seq
                    self.update(jpeg)
                    self.frames_seen += 1
                self.last_seq = frames[-1][0]
                if self.lost >= LOST_AFTER:
                    reason = "lost"
                    break
                self.move()
                now = time.time()
                if now - self.fps_t0 >= 2.0:
                    self.fps, self.fps_t0, self.frames_seen = self.frames_seen / (now - self.fps_t0), now, 0
        except CameraError as e:
            self.ended = True
            self.recorder.stop()
            self.notify({"kind": "error", "target": self.target, "text": f"tracking '{self.target}' stopped: {e}"})
            return
        except Exception as e:                                       # a bug in the tracker must not take ducale down
            self.ended = True
            self.recorder.stop()
            self.notify({"kind": "error", "target": self.target, "text": f"tracking '{self.target}' failed: {type(e).__name__}: {e}"})
            return
        self.ended = True
        self.recorder.stop()
        if reason == "lost":
            self.notify({"kind": "lost", "target": self.target,
                         "text": f"lost '{self.target}' (no match for {LOST_AFTER} pictures): the camera stays where it is"})

    def stop(self, reason="stopped"):
        was_running = not self.ended                  # the thread marks itself ended when it exits: look before asking it to
        self._stop.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(3)
        self.recorder.stop()
        if was_running:
            self.ended = True
            self.notify({"kind": "stopped", "target": self.target, "text": f"stopped tracking '{self.target}' ({reason})"})

    def status(self):
        return {"target": self.target, "tracker": self.tracker_name, "fps": round(self.fps, 1), "lost": self.lost, "center": self.center}


def start_following(camera, recorder, target, box_src, t_ref, zoom, view, notify):
    """Initialise the tracker on the box the VLM found (x0, y0, x1, y1 in source pixels) and catch up with the frames recorded since;
    returns (the running Follower, the tracker's name, the number of frames caught up on). Raises RuntimeError if there is nothing to track on or the object is lost already."""
    cv2, _ = cv()
    frames = recorder.since(0)
    if not frames:
        raise RuntimeError(recorder.error or "no picture from the camera to track on")
    first = pick_start(frames, t_ref)
    if abs(first[1] - t_ref) > 1.5:
        raise RuntimeError("the pictures recorded do not include the moment the VLM looked (the camera API was too slow): try again")
    img = decode(first[2])
    scale = zm.SRC_W / img.shape[1]                                  # the snapshot is the whole view at 1280 x 720
    x0, y0, x1, y1 = (v / scale for v in box_src)
    name, tracker = make_tracker()
    box = (int(round(x0)), int(round(y0)), max(8, int(round(x1 - x0))), max(8, int(round(y1 - y0))))
    tracker.init(img, box)
    follower = Follower(camera, recorder, tracker, name, target, zoom, view, scale, notify, first[0], ref=patch(img, box))
    if not follower.catch_up():
        recorder.stop()
        raise RuntimeError(f"lost '{target}' while catching up with the camera: it moved too far or was hidden")
    follower.move()                                                  # to where it is now, not where it was
    follower.start()
    notify({"kind": "started", "target": target, "text": f"tracking '{target}' with {name}"})
    return follower, name, follower.last_seq - first[0]            # the frames it caught up on
