#!/usr/bin/env python3
"""Replay a recording of the tracker's pictures (a colour 1280 x 720 MP4 made with the Camera tab of the Jetson's web page, or POST /record/start) through several OpenCV
trackers, on the same field of view the on-board tracker sees (turned into its 960 x 540 grey), and compare them. Nothing is sent to the drone or the camera.

    .venv/bin/python tools/tracker_replay/replay.py /data/video/2026-12-15_19-31-38.mp4                # MIL, KCF, CSRT, from the recording's track_start
    .venv/bin/python tools/tracker_replay/replay.py a.mp4 --trackers csrt,mil --out /tmp/replay          # also one annotated video per tracker
    .venv/bin/python tools/tracker_replay/replay.py a.mp4 --box 1800,900,2100,1400 --at 3.5              # your own box (source pixels, 3840x2160) at 3.5 s from the start

A recording is made while nothing is tracked, so the start is normally `--box` and `--at` (read the box off a picture of the video: x and y of 1280 x 720 times 3).
A recording that has a `track_start` event (the box the VLM found on the picture it saw `age_s` seconds before the request) can do without. Each tracker is initialised on the picture closest to that moment, then given every following picture in order, and judged by the same rule as
the live tracker (ducale.onboard.tracker.Follower.update: the box must look like the object, or it counts as a miss; 12 misses in a row = lost).

The table says, for each tracker: the milliseconds per picture on THIS computer (the Jetson is several times slower: compare the trackers with each other,
and look at `fps` against the camera's 20 pictures a second), how long it followed the object, and how far its centre is from the reference tracker's
(`--reference`, default the first one given) while both followed it. There is no ground truth: a tracker that agrees with the others may all be wrong,
so look at the videos (`--out`) before choosing."""
import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from ducale.onboard import recording as rec        # noqa: E402
from ducale.onboard import tracker as tk          # noqa: E402
from ducale.geo import zoom as zm              # noqa: E402

PICTURE_W, PICTURE_H = 960, 540            # the tracker's pictures (video-rtsp.py TRACK_W, TRACK_H)


def start_time(events, box=None, at=0.0, which=0):
    """-> (clock time of the start, box in source pixels, target): from the `which`-th track_start event of the recording (the moment the VLM saw the
    picture), or from `box` and `at` (seconds after the first picture)."""
    if box is not None:
        t_first = next((e["t_frame"] for e in events if e.get("kind") == "first_frame"), 0.0)
        return t_first + at, [float(v) for v in box], "box"
    starts = [e for e in events if e.get("kind") == "track_start"]
    if not starts:
        raise ValueError("no track_start in this recording: give --box x0,y0,x1,y1 (source pixels) and --at seconds")
    e = starts[which]
    return e["t"] - e.get("age_s", 0.0), [float(v) for v in e["box"]], e.get("target", "object")


def load(path, t_from=None, t_to=None, size=(PICTURE_W, PICTURE_H)):
    """-> (frames [(clock time, grey picture of `size`)], events): the pictures from `t_from` to `t_to` (clock seconds; None = all). The tracker works on a
    grey picture of 960 x 540, so each picture is turned into one (the recording is 1280 x 720 colour); only the window asked for is kept in memory. The clock
    time of a picture is the recording's `first_frame` time plus its time in the MP4."""
    cv2, _ = tk.cv()
    events = rec.read_events(path)
    t_first = next((e["t_frame"] for e in events if e.get("kind") == "first_frame"), None)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"cannot open {path} (is it an MP4 of the recorder?)")
    frames, k = [], 0
    while True:
        if not cap.grab():
            break
        pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        t = (t_first or 0.0) + (pos if pos > 0 or k == 0 else k / 20.0)
        k += 1
        if t_from is not None and t < t_from:
            continue
        if t_to is not None and t > t_to:
            break
        ok, img = cap.retrieve()
        if not ok:
            break
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img.shape[1] != size[0]:
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        frames.append((t, img))
    cap.release()
    return frames, events


def start_of(frames, t_ref):
    """The index of the picture closest to the start time."""
    if not frames:
        raise ValueError("the recording has no picture at that time")
    return min(range(len(frames)), key=lambda k: abs(frames[k][0] - t_ref))


def replay(frames, first, box_src, name, lost_after=tk.LOST_AFTER):
    """Run one tracker from picture `first` on. -> dict: name, centres [(t, x, y) in source pixels or None per picture], ms per picture, lost_at (index or None)."""
    cv2, _ = tk.cv()
    got, tracker = tk.make_tracker(name)
    if got != name:
        raise RuntimeError(f"this OpenCV has no {name.upper()} tracker (it gave {got.upper()}): opencv-contrib-python has them all")
    scale = zm.SRC_W / frames[first][1].shape[1]
    img = tk.decode(frames[first][1])
    x0, y0, x1, y1 = (v / scale for v in box_src)
    box = (int(round(x0)), int(round(y0)), max(8, int(round(x1 - x0))), max(8, int(round(y1 - y0))))
    t0 = time.perf_counter()
    tracker.init(img, box)
    init_ms = (time.perf_counter() - t0) * 1000
    follower = tk.Follower(None, None, tracker, name, "replay", 1.0, (zm.SRC_W / 2, zm.SRC_H / 2), scale, lambda e: None, 0, ref=tk.patch(img, box))
    centres, ms, lost_at = [], [], None
    for k in range(first + 1, len(frames)):
        t1 = time.perf_counter()
        ok = follower.update(frames[k][1])
        ms.append((time.perf_counter() - t1) * 1000)
        centres.append((frames[k][0], *follower.center) if ok else None)
        if follower.lost >= lost_after and lost_at is None:
            lost_at = k
            break
    return {"name": name, "first": first, "init_ms": init_ms, "centres": centres, "ms": ms, "lost_at": lost_at,
            "lost_s": None if lost_at is None else frames[lost_at][0] - frames[first][0]}


def compare(result, reference):
    """One row of numbers for the table: the tracker's speed, how long it followed, and its distance to the reference's centres (source pixels)."""
    ms = result["ms"]
    mean = statistics.fmean(ms) if ms else 0.0
    found = [c for c in result["centres"] if c is not None]
    row = {"tracker": result["name"], "pictures": len(result["centres"]), "found_pct": 100.0 * len(found) / max(1, len(result["centres"])),
           "ms_mean": mean, "ms_p95": sorted(ms)[int(0.95 * (len(ms) - 1))] if ms else 0.0, "fps": 1000.0 / mean if mean else 0.0,
           "init_ms": result["init_ms"], "lost_at_s": None, "dist_px": None}
    if result["lost_s"] is not None:
        row["lost_at_s"] = round(result["lost_s"], 1)
    if reference is not None and reference is not result:
        d = [((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5 for a, b in zip(result["centres"], reference["centres"]) if a is not None and b is not None]
        row["dist_px"] = statistics.fmean(d) if d else None
    return row


def write_video(path, frames, first, result, fps=20.0):
    """An MP4 of the pictures with the tracker's centre drawn (green when it followed the object, red when it missed)."""
    cv2, _ = tk.cv()
    h, w = frames[0][1].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    scale = zm.SRC_W / w
    for k, c in enumerate(result["centres"]):
        img = cv2.cvtColor(frames[first + 1 + k][1], cv2.COLOR_GRAY2BGR)
        if c is not None:
            cv2.circle(img, (int(c[1] / scale), int(c[2] / scale)), 14, (0, 220, 0), 2)
        else:
            cv2.putText(img, "missed", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(img, f"{result['name'].upper()}  {k + 1}", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out.write(img)
    out.release()


def table(rows):
    head = ("tracker", "pictures", "found %", "ms/pic", "p95 ms", "fps", "init ms", "lost at s", "dist px")
    lines = [head]
    for r in rows:
        lines.append((r["tracker"].upper(), str(r["pictures"]), f"{r['found_pct']:.0f}", f"{r['ms_mean']:.1f}", f"{r['ms_p95']:.1f}", f"{r['fps']:.0f}",
                      f"{r['init_ms']:.0f}", "-" if r["lost_at_s"] is None else str(r["lost_at_s"]), "-" if r["dist_px"] is None else f"{r['dist_px']:.0f}"))
    widths = [max(len(line[i]) for line in lines) for i in range(len(head))]
    return "\n".join("  ".join(c.rjust(w) for c, w in zip(line, widths)) for line in lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recording", help="an .mp4 of the recorder (its .events.jsonl is read next to it)")
    ap.add_argument("--trackers", default="mil,kcf,csrt")
    ap.add_argument("--reference", help="the tracker the others are measured against (default: the first of --trackers)")
    ap.add_argument("--which", type=int, default=0, help="which track_start of the recording to replay (0 = the first)")
    ap.add_argument("--box", help="x0,y0,x1,y1 in source pixels (3840x2160), instead of the recording's track_start")
    ap.add_argument("--at", type=float, default=0.0, help="with --box: seconds from the first picture")
    ap.add_argument("--seconds", type=float, default=60.0, help="how long to replay from the start (default 60: the pictures are kept in memory)")
    ap.add_argument("--out", help="a folder for one annotated MP4 per tracker")
    a = ap.parse_args(argv)
    try:
        events = rec.read_events(a.recording)
        box = [float(v) for v in a.box.split(",")] if a.box else None
        t_ref, box, target = start_time(events, box, a.at, a.which)
        frames, events = load(a.recording, t_ref - 1.0, t_ref + a.seconds)
        first = start_of(frames, t_ref)
    except (ValueError, IndexError) as e:
        print(f"error: {e}")
        return 2
    span = max(1e-6, frames[-1][0] - frames[0][0])
    print(f"{a.recording}: {len(frames)} pictures over {span:.1f} s ({len(frames) / span:.1f} a second); replaying '{target}' from picture {first} "
          f"(t = {frames[first][0] - frames[0][0]:.1f} s into the window), box {[round(v) for v in box]}")
    names = [n.strip().lower() for n in a.trackers.split(",") if n.strip()]
    results = []
    for n in names:
        try:
            results.append(replay(frames, first, box, n))
        except RuntimeError as e:
            print(f"{n}: {e}")
    if not results:
        return 1
    ref = next((r for r in results if r["name"] == (a.reference or names[0]).lower()), results[0])
    print(table([compare(r, ref) for r in results]))
    print(f"(distance to {ref['name'].upper()}; speeds are of this computer, not the Jetson's)")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        for r in results:
            p = os.path.join(a.out, f"{os.path.splitext(os.path.basename(a.recording))[0]}_{r['name']}.mp4")
            write_video(p, frames, first, r)
            print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
