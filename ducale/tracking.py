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
    """A frame -> a BGR picture. A JPEG (what the camera API gives) is decoded; a numpy picture (what the on-board tracker gets from the pipeline) is used as it is."""
    cv2, np = cv()
    if isinstance(jpeg, np.ndarray):
        return cv2.cvtColor(jpeg, cv2.COLOR_GRAY2BGR) if jpeg.ndim == 2 else jpeg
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

    def __init__(self, camera, recorder, tracker, tracker_name, target, zoom, view, scale, notify, last_seq, ref=None, zoom_s=None):
        self.camera, self.recorder, self.tracker, self.tracker_name = camera, recorder, tracker, tracker_name
        self.zoom_s = zoom_s                             # not None: the first move goes to `zoom` whatever the dead zone, over this many seconds (the tracker does the zoom)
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
        seconds = MOVE_SECONDS
        if self.zoom_s is not None:                           # the first move: the zoom on the object, even when it is already in the middle
            goal, seconds, self.zoom_s = steer(self.smooth, self.view, self.zoom, deadzone=0), self.zoom_s, None
        else:
            goal = steer(self.smooth, self.view, self.zoom)
        if goal is None:
            return
        self.camera.set_view(goal[0], goal[1], self.zoom, seconds)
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


def start_following(camera, recorder, target, box_src, t_ref, zoom, view, notify, zoom_s=None):
    """Initialise the tracker on the box the VLM found (x0, y0, x1, y1 in source pixels) and catch up with the frames recorded since;
    returns (the running Follower, the tracker's name, the number of frames caught up on). With `zoom_s` the tracker also zooms: its first move goes to
    `zoom` on the object over that many seconds (the camera does not have to be zoomed on it beforehand). Raises RuntimeError if there is nothing to track on or the object is lost already."""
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
    follower = Follower(camera, recorder, tracker, name, target, zoom, view, scale, notify, first[0], ref=patch(img, box), zoom_s=zoom_s)
    if not follower.catch_up():
        recorder.stop()
        raise RuntimeError(f"lost '{target}' while catching up with the camera: it moved too far or was hidden")
    follower.move()                                                  # to where it is now, not where it was
    follower.start()
    notify({"kind": "started", "target": target, "text": f"tracking '{target}' with {name}"})
    return follower, name, follower.last_seq - first[0]            # the frames it caught up on


# ---------------------------------------------------------------------------------------------------------------------------------
# On-board tracking: the tracker runs inside the video service (platform/jetson/services/video-streaming/video-rtsp.py), on the frames
# of the pipeline itself (every frame the camera gives, no HTTP, no JPEG), and moves the crop directly. ducale only starts and stops it
# and hears what it says (RemoteFollower). The old path (Recorder + Follower in ducale, on /snapshot) stays for a video service that
# does not have /track yet.
# ---------------------------------------------------------------------------------------------------------------------------------

TRACK_PREPARE_TTL = 60.0          # a prepared ring that nobody adopted (a plan that failed half-way) stops by itself after this
TRACK_STALL = 3.0                 # no frame from the pipeline for this long: the camera stopped, the tracking ends


class FrameRing:
    """Duck-types Recorder for the Follower: the last `window` seconds of frames, pushed by the pipeline instead of polled from /snapshot.
    A frame is (seq, time, picture). `on_stop` is called once when the ring ends (the pipeline closes its valve)."""

    def __init__(self, window=5.0, ttl=TRACK_PREPARE_TTL, on_stop=None, clock=time.time):
        self.frames, self.window, self.ttl, self.on_stop, self.clock = deque(), window, ttl, on_stop, clock
        self.seq, self.error, self.adopted, self.stopped = 0, None, False, False
        self.started, self.last_push = clock(), None
        self._lock = threading.Lock()

    def push(self, picture, t=None):
        t = self.clock() if t is None else t
        with self._lock:
            if self.stopped:
                return
            self.seq += 1
            self.frames.append((self.seq, t, picture))
            self.last_push = t
            while len(self.frames) > 1 and t - self.frames[0][1] > self.window:
                self.frames.popleft()

    def tick(self):
        """Called often by the pipeline's reader: an unclaimed ring times out."""
        if not self.stopped and not self.adopted and self.clock() - self.started > self.ttl:
            self.stop()

    def since(self, seq):
        with self._lock:
            return [f for f in self.frames if f[0] > seq]

    def alive(self):
        if self.stopped:
            return False
        last = self.started if self.last_push is None else self.last_push
        if self.clock() - last > TRACK_STALL:
            self.error = "the camera stopped giving pictures"
            return False
        return True

    def stop(self):
        with self._lock:
            if self.stopped:
                return
            self.stopped = True
            self.frames.clear()
        if self.on_stop:
            self.on_stop()


class _ViewSetter:
    def __init__(self, fn):
        self.set_view = fn


class OnboardTracker:
    """What the video service runs for `track`: prepare() starts collecting frames (before the VLM looks), start() initialises the tracker on
    the box the VLM found and catches up, stop() ends it. `open_valve(bool)` lets the pipeline feed frames only while this is needed;
    `set_view(cx, cy, zoom, seconds)` moves the crop. Events (lost, error, ...) are kept for ducale to read with events(since)."""

    def __init__(self, open_valve, set_view, window=5.0, clock=time.time, on_event=None):
        self.open_valve, self.view, self.window, self.clock = open_valve, _ViewSetter(set_view), window, clock
        self.on_event = on_event                              # called with every event (the recording keeps them)
        self.ring, self.follower, self._events, self._n = None, None, deque(maxlen=50), 0
        self._lock = threading.RLock()

    def _notify(self, info):
        with self._lock:
            self._n += 1
            self._events.append(dict(info, id=self._n))
        if self.on_event is not None:
            try:
                self.on_event(dict(info))
            except Exception:
                pass

    def _closed(self):
        self.open_valve(False)

    def push(self, picture, t=None):
        ring = self.ring
        if ring is not None:
            ring.push(picture, t)

    def tick(self):
        ring = self.ring
        if ring is not None:
            ring.tick()

    def prepare(self):
        """Start collecting frames. Raises RuntimeError when OpenCV is missing (the message says how to get it)."""
        cv()                                                  # fail now, clearly
        with self._lock:
            self.stop("a new tracking")
            self.ring = FrameRing(self.window, on_stop=self._closed, clock=self.clock)
            self.open_valve(True)
        return {"ok": True}

    def start(self, target, box, age_s, zoom, view, zoom_s=None):
        """box: x0, y0, x1, y1 in source pixels of the picture the VLM saw `age_s` seconds ago. `zoom_s`: also zoom on it, over that many seconds.
        Returns {"tracker", "caught_up"}."""
        with self._lock:
            ring = self.ring
            if ring is None or ring.stopped:
                raise RuntimeError("no tracking was prepared (or it timed out): try again")
            follower, name, caught = start_following(self.view, ring, target, box, self.clock() - age_s, zoom, tuple(view), self._notify, zoom_s)
            self.follower = follower
        return {"tracker": name, "caught_up": caught}

    def stop(self, reason="stopped"):
        """Ends the tracking and the ring; returns the target that was followed, or None."""
        with self._lock:
            ring, follower, self.ring, self.follower = self.ring, self.follower, None, None
        target = None
        if follower is not None:
            target = follower.target
            follower.stop(reason)
        if ring is not None:
            ring.stop()
        return target

    def status(self, since=0):
        with self._lock:
            f = self.follower
            active = f is not None and not f.ended
            out = {"active": active, "events": [e for e in self._events if e["id"] > since]}
            if f is not None:
                out.update(f.status())
        return out


class RemoteRecorder:
    """ducale's handle on the video service's frame ring while the plan is being built (what Executor.recorder holds)."""

    def __init__(self, camera):
        self.camera = camera
        self.adopted = False

    def stop(self):
        if not self.adopted:
            try:
                self.camera.track_stop("plan ended")
            except CameraError:
                pass


class RemoteFollower:
    """ducale's handle on a tracking that runs in the video service: stop() it, and a thread forwards what it says (lost, error)."""

    def __init__(self, camera, target, tracker_name, notify, period=0.4):
        self.camera, self.target, self.tracker_name, self.notify, self.period = camera, target, tracker_name, notify, period
        self.ended, self._stop, self.fps, self.lost, self.center, self._since = False, threading.Event(), 0.0, 0, None, 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        fails = 0
        while not self._stop.wait(self.period):
            try:
                st = self.camera.track_status(self._since)
                fails = 0
            except CameraError as e:
                fails += 1
                if fails >= 10:
                    self.ended = True
                    self.notify({"kind": "error", "target": self.target, "text": f"tracking '{self.target}' stopped: {e}"})
                    return
                continue
            for e in st.get("events", ()):
                self._since = max(self._since, e.get("id", 0))
                if e.get("kind") in ("lost", "error"):                # started / stopped are told by this side
                    self.ended = True
                    self.notify({"kind": e["kind"], "target": self.target, "text": e.get("text", "")})
                    return
            self.fps, self.lost, self.center = st.get("fps", 0.0), st.get("lost", 0), st.get("center")
            if not st.get("active"):
                self.ended = True
                return

    def stop(self, reason="stopped"):
        was_running = not self.ended
        self._stop.set()
        self.ended = True
        try:
            self.camera.track_stop(reason)
        except CameraError:
            pass
        if was_running:
            self.notify({"kind": "stopped", "target": self.target, "text": f"stopped tracking '{self.target}' ({reason})"})

    def status(self):
        return {"target": self.target, "tracker": self.tracker_name, "fps": self.fps, "lost": self.lost, "center": self.center}
