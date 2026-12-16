#!/usr/bin/env python3
"""IMU check: is the accelerometer calibration right, and is the EKF happy with it? Read-only.

  scripts/imu_check.py                 fetch the newest ULog from the Jetson (ssh, read-only) and check it
  scripts/imu_check.py FILE.ulg        check that log
  scripts/imu_check.py --fit FILE.ulg  fit a calibration from a log in which you held the drone still (about 15 s each, powered for 2 minutes first, no
                                       parameter changed during the log) in: flat, nose down, tail down, left side, right side, upside down, then TWO
                                       more tilted poses of your choice (about 45 degrees), then flat again.
                                       Six sides give exactly six equations for six unknowns: a pose that was not still would go unnoticed. The two
                                       extra poses and the repeated flat one are what let the tool tell. After applying the result, run the check.

Why this exists (2026-12-06, an hour lost to "High accelerometer bias"): what QGC and MAVLink's HIGHRES_IMU show already has the EKF's own bias
correction applied, which hides a bad calibration; and a calibration fitted on that signal absorbs the bias. The logged `sensor_combined` is the
calibrated signal *without* the EKF bias. At rest its magnitude must be 9.81 m/s2, whatever the EKF thinks.

Checks (the log needs 60 s or more after boot, the drone still):
  gravity    |a| of the bias-free accelerometer at rest: within 0.15 m/s2 of 9.807 is good
  EKF bias   the accel bias the EKF settled on: under 0.15 per axis is good; over 0.8 * EKF2_ABL_LIM fails the pre-flight check; pinned at the limit
             means the EKF is compensating for a calibration error it cannot absorb
  handling   x/y bias but a good z: the drone was moved during the first minute after boot; power-cycle it and leave it alone for 2 minutes
  height     the EKF height must not drift while parked (a bias in the filter makes it climb)
  CAL_ACC0   scales 0.95 to 1.05; offsets under 1 m/s2 (outside that a calibration went wrong, the sensor does not do that by itself)
Needs pyulog and numpy.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

G = 9.80665
OK, WARN, FAIL = "OK", "WARN", "FAIL"
GRAV_OK, GRAV_WARN = 0.15, 0.30
BIAS_OK = 0.15
SCALE_RANGE, OFFSET_MAX = (0.95, 1.05), 1.0
DRIFT_WARN_M_PER_MIN = 0.5
HELD_OUT_MAX = 0.1
JETSON = os.environ.get("JETSON_HOST", "nano@192.168.55.1")
JETSON_LOGS = "/data/logs/mavlink /home/nano/logs/mavlink"      # the NVMe first, the card when the logger fell back to it


# ---------------------------------------------------------------- the logic (pure: arrays in, verdicts out)
def still_bins(t, acc, bin_s=1.0, max_std=0.25, max_step=0.15):
    """1 s bins of the accelerometer: (start second, mean xyz, still?) where still = small spread and the mean barely moved from the previous bin."""
    sec = np.floor(t).astype(int)
    rows = []
    for s in range(sec.min(), sec.max() + 1):
        m = sec == s
        if m.sum() >= 5:
            rows.append((s, acc[m].mean(0), acc[m].std(0).max()))
    out, prev = [], None
    for s, mean, std in rows:
        out.append((s, mean, std < max_std and prev is not None and prev[0] == s - 1 and np.linalg.norm(mean - prev[1]) < max_step))
        prev = (s, mean)
    return out


def longest_rest(bins, min_bins=20):
    """The longest run of still bins -> (first second, last second, mean xyz) or None."""
    best, cur = (0, None), []
    for s, mean, ok in bins + [(None, None, False)]:
        if ok:
            cur.append((s, mean))
        else:
            if len(cur) > best[0]:
                best = (len(cur), list(cur))
            cur = []
    if best[0] < min_bins:
        return None
    run = best[1]
    return run[0][0], run[-1][0], np.mean([m for _, m in run], axis=0)


def height_drift(t, z, at_rest_from, at_rest_to):
    """EKF height change in m per minute (z is NED, so up is negative) over the rest window."""
    m = (t >= at_rest_from) & (t <= at_rest_to)
    if m.sum() < 5 or at_rest_to - at_rest_from < 20:
        return None
    return float(-np.polyfit(t[m], z[m], 1)[0] * 60)


def judge(rest_mean, bias, abl_lim, cal, drift=None):
    """Verdicts [(level, topic, message)] from: the bias-free mean accel at rest, the EKF accel bias xyz, EKF2_ABL_LIM, CAL_ACC0 params, height drift."""
    v = []
    mag = float(np.linalg.norm(rest_mean))
    err = mag - G
    lvl = OK if abs(err) <= GRAV_OK else WARN if abs(err) <= GRAV_WARN else FAIL
    msg = f"|a| at rest = {mag:.3f} m/s2 (gravity {G:.3f}, off by {err:+.3f})"
    if lvl != OK:
        msg += ": the calibration is wrong. Re-fit it (--fit) instead of calibrating again blindly"
    v.append((lvl, "gravity", msg))

    b = np.asarray(bias, float)
    worst = float(np.abs(b).max())
    limit = 0.8 * abl_lim
    if worst >= 0.98 * abl_lim:
        v.append((FAIL, "EKF bias", f"bias x {b[0]:+.3f} y {b[1]:+.3f} z {b[2]:+.3f}: an axis is pinned at EKF2_ABL_LIM ({abl_lim:.2f}); the EKF cannot absorb the error "
                                    f"and the pre-flight check fails"))
    elif worst >= limit:
        v.append((FAIL, "EKF bias", f"bias x {b[0]:+.3f} y {b[1]:+.3f} z {b[2]:+.3f}: above {limit:.2f} (0.8 * EKF2_ABL_LIM) the pre-flight check fails"))
    elif worst > BIAS_OK:
        v.append((WARN, "EKF bias", f"bias x {b[0]:+.3f} y {b[1]:+.3f} z {b[2]:+.3f}: larger than usual (under {BIAS_OK} is good)"))
    else:
        v.append((OK, "EKF bias", f"bias x {b[0]:+.3f} y {b[1]:+.3f} z {b[2]:+.3f}"))
    if abs(b[2]) <= BIAS_OK and max(abs(b[0]), abs(b[1])) > BIAS_OK:
        v.append((WARN, "handling", "x/y bias but z is fine: the drone was moved in the first minute after boot. Power-cycle it and do not touch it for 2 minutes"))

    if drift is not None:
        lvl = OK if abs(drift) <= DRIFT_WARN_M_PER_MIN else WARN
        v.append((lvl, "height", f"the EKF height drifts {drift:+.1f} m/min while parked" + ("" if lvl == OK else ": the vertical filter is inconsistent (bias, or a bad calibration)")))

    sc = [cal.get(f"CAL_ACC0_{a}SCALE") for a in "XYZ"]
    off = [cal.get(f"CAL_ACC0_{a}OFF") for a in "XYZ"]
    if None not in sc + off:
        bad = [f"{a}scale {s:.3f}" for a, s in zip("XYZ", sc) if not SCALE_RANGE[0] <= s <= SCALE_RANGE[1]]
        bad += [f"{a}off {o:+.3f}" for a, o in zip("XYZ", off) if abs(o) > OFFSET_MAX]
        txt = "offsets " + " ".join(f"{o:+.3f}" for o in off) + ", scales " + " ".join(f"{s:.3f}" for s in sc)
        v.append((WARN, "CAL_ACC0", f"{txt}: outside the usual range ({', '.join(bad)})") if bad else (OK, "CAL_ACC0", txt))
    return v


def segment_poses(t, acc, min_s=4, max_std=0.3, max_step=0.25):
    """Still poses in a log -> list of mean xyz (each pose held min_s seconds or more)."""
    bins = still_bins(t, acc, max_std=max_std, max_step=max_step)
    poses, cur = [], []
    for s, mean, ok in bins + [(None, None, False)]:
        if ok:
            cur.append(mean)
        else:
            if len(cur) >= min_s:
                poses.append(np.mean(cur, axis=0))
            cur = []
    return np.array(poses)


def missing_sides(poses, min_g=0.6):
    """Which of the six sides (x+ x- y+ y- z+ z-) no pose is mostly along."""
    seen = set()
    for p in poses:
        k = int(np.abs(p).argmax())
        if abs(p[k]) > min_g * np.linalg.norm(p):
            seen.add("xyz"[k] + ("+" if p[k] > 0 else "-"))
    return sorted(set(a + s for a in "xyz" for s in "+-") - seen)


def fit_poses(poses, iters=50):
    """Gauss-Newton: offset b and scale s (per axis) so that |s * (p - b)| = g for every pose. Returns (b, s, rms residual in m/s2)."""
    P = np.asarray(poses, float)
    x = np.r_[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    for _ in range(iters):
        b, s = x[:3], x[3:]
        d = P - b
        q = d * s
        n = np.linalg.norm(q, axis=1)
        r = n - G
        J = np.hstack([-(q * s) / n[:, None], (q * d) / n[:, None]])
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        x = x + step
        if np.abs(step).max() < 1e-10:
            break
    b, s = x[:3], x[3:]
    r = np.linalg.norm((P - b) * s, axis=1) - G
    return b, s, float(np.sqrt((r ** 2).mean()))


def distinct(poses, tol=1.0):
    """Poses held in the same orientation (within tol m/s2) are one: -> (mean poses, spread of each group = how much the MAGNITUDE of repeats differs;
    a placement a degree different moves the vector by 0.1 or 0.2 m/s2 and is no error: calibration is about the magnitude)."""
    groups = []
    for p in poses:
        for g in groups:
            if np.linalg.norm(np.mean(g, axis=0) - p) < tol:
                g.append(p)
                break
        else:
            groups.append([p])
    means = np.array([np.mean(g, axis=0) for g in groups])
    spreads = [float(np.ptp([np.linalg.norm(a) for a in g])) if len(g) > 1 else 0.0 for g in groups]
    return means, spreads


def held_out_error(poses):
    """Worst error (m/s2) with which a fit WITHOUT one pose predicts that pose (poses: distinct orientations, at least 8)."""
    P = np.asarray(poses, float)
    worst = 0.0
    for i in range(len(P)):
        b, s, _ = fit_poses(np.delete(P, i, axis=0))
        worst = max(worst, abs(float(np.linalg.norm((P[i] - b) * s)) - G))
    return worst


MIN_DISTINCT, REPEAT_MAX = 8, 0.05


def pose_problems(poses):
    """What is wrong with the recorded poses (empty list: fine): sides missing, too few distinct orientations, a repeated pose that does not repeat."""
    means, spreads = distinct(poses)
    problems = []
    miss = missing_sides(means)
    if miss:
        problems.append("no pose along " + ", ".join(miss))
    if len(means) < MIN_DISTINCT:
        problems.append(f"{len(means)} distinct orientations: need {MIN_DISTINCT} (the six sides and two other tilted poses), else a pose that was not still goes unnoticed")
    if max(spreads) > REPEAT_MAX:
        problems.append(f"the same pose reads {max(spreads):.2f} m/s2 differently between two placements (over {REPEAT_MAX}): the surface or the holding was not steady")
    return problems


def combine(cal, delta_b, factor):
    """The log's data are already calibrated with `cal`: new offset = off + delta/scale, new scale = scale * factor."""
    off = np.array([cal[f"CAL_ACC0_{a}OFF"] for a in "XYZ"])
    sc = np.array([cal[f"CAL_ACC0_{a}SCALE"] for a in "XYZ"])
    return off + delta_b / sc, sc * factor


# ---------------------------------------------------------------- the log
def newest_ulog_from_jetson(dest_dir):
    """Newest ULog with some content on the Jetson, copied to dest_dir (read-only: ls and scp)."""
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", JETSON]
    ls = subprocess.run(ssh + ["ls -t " + " ".join(d + "/*.ulg" for d in JETSON_LOGS.split()) + " 2>/dev/null"], capture_output=True, text=True, timeout=30)
    for remote in ls.stdout.split():
        size = subprocess.run(ssh + [f"stat -c %s {remote}"], capture_output=True, text=True, timeout=30).stdout.strip()
        if size.isdigit() and int(size) > 100_000:
            local = os.path.join(dest_dir, os.path.basename(remote))
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{JETSON}:{remote}", local], check=True, timeout=120)
            return local
    raise SystemExit("no ULog with content on the Jetson (is the drone connected over USB?)")


def read_log(path):
    from pyulog import ULog
    u = ULog(path, disable_str_exceptions=True)
    D = {x.name: x.data for x in u.data_list if x.multi_id == 0}
    t0 = u.start_timestamp / 1e6
    if "sensor_combined" not in D:
        raise SystemExit(f"{path}: no sensor_combined in this log")
    c = D["sensor_combined"]
    L = {"t": c["timestamp"] / 1e6, "acc": np.array([c[f"accelerometer_m_s2[{i}]"] for i in range(3)]).T, "params": dict(u.initial_parameters),
         "changed": [p[1] for p in u.changed_parameters], "t0": t0}
    if "estimator_sensor_bias" in D:
        b = D["estimator_sensor_bias"]
        L["bt"], L["bias"] = b["timestamp"] / 1e6, np.array([b[f"accel_bias[{i}]"] for i in range(3)]).T
    if "vehicle_local_position" in D:
        L["zt"], L["z"] = D["vehicle_local_position"]["timestamp"] / 1e6, D["vehicle_local_position"]["z"]
    L["messages"] = [(m.timestamp / 1e6, m.message) for m in u.logged_messages]
    return L


def check(path):
    L = read_log(path)
    rest = longest_rest(still_bins(L["t"], L["acc"]))
    if rest is None:
        print(f"{os.path.basename(path)}: no 20 s window with the drone still. Leave it flat and untouched for 2 minutes after power-up, then run again.")
        return 2
    a, b, mean = rest
    if "bias" not in L:
        print("no estimator_sensor_bias in this log")
        return 2
    bias = L["bias"][(L["bt"] >= a) & (L["bt"] <= b)].mean(0)
    drift = height_drift(L["zt"], L["z"], a, b) if "z" in L else None
    print(f"{os.path.basename(path)}: drone still from {a - L['t0']:.0f} s to {b - L['t0']:.0f} s after the start of the log")
    verdicts = judge(mean, bias, L["params"].get("EKF2_ABL_LIM", 0.4), L["params"], drift)
    for lvl, topic, msg in verdicts:
        print(f"  [{lvl:4}] {topic:9} {msg}")
    fails = any(v[0] == FAIL for v in verdicts)
    print("RESULT:", "FAIL: do not fly on this" if fails else "OK" if all(v[0] == OK for v in verdicts) else "WARN: look at the lines above")
    return 1 if fails else 0


def fit(path, since=None):
    L = read_log(path)
    if since is not None:         # only the poses after this many seconds from the start of the log: the sensor warms up for the first half hour
        keep = L["t"] >= L["t0"] + since
        L["t"], L["acc"] = L["t"][keep], L["acc"][keep]
    if any(n.startswith("CAL_ACC") for n in L["changed"]):
        print("a CAL_ACC parameter changed during this log: the poses were not measured with one calibration. Record again.")
        return 2
    poses = segment_poses(L["t"], L["acc"])
    means, spreads = distinct(poses)
    print(f"{len(poses)} still poses found, {len(means)} distinct orientations")
    for p in poses:
        print("   x %7.3f  y %7.3f  z %7.3f  |a| %.3f" % (*p, np.linalg.norm(p)))
    problems = pose_problems(poses)
    if problems:
        print("cannot fit yet: " + "; ".join(problems))
        return 2
    d, f, rms = fit_poses(means)
    off, sc = combine(L["params"], d, f)
    held = held_out_error(means)
    good = rms < 0.05 and held < HELD_OUT_MAX
    print(f"fit residual {rms:.4f} m/s2; worst pose predicted without itself: {held:.3f} m/s2" + ("" if good else f"  (over {HELD_OUT_MAX}: a pose was not still or flat; record again)"))
    print("set these (QGC, or the parameter tool), then run the check:")
    for a, o, s in zip("XYZ", off, sc):
        print(f"  CAL_ACC0_{a}OFF   {o:+.3f}      CAL_ACC0_{a}SCALE  {s:.3f}")
    return 0 if good else 1


def main():
    ap = argparse.ArgumentParser(description="IMU check (read-only)")
    ap.add_argument("ulog", nargs="?", help="a ULog; default: the newest on the Jetson")
    ap.add_argument("--fit", action="store_true", help="fit offsets and scales from a six-sides log")
    ap.add_argument("--since", type=float, metavar="SECONDS", help="with --fit: use only the part of the log after this many seconds from its start (the idle warm-up before the poses reads a different gravity: it grows by about 0.02 m/s2 per degree)")
    a = ap.parse_args()
    path = a.ulog
    if path is None:
        import tempfile
        path = newest_ulog_from_jetson(tempfile.mkdtemp(prefix="imu-check-"))
    return fit(path, a.since) if a.fit else check(path)


if __name__ == "__main__":
    sys.exit(main())
