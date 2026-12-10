#!/usr/bin/env python3
"""Live help for the accelerometer calibration: how well is each side of the drone placed? Read-only (it only listens to HIGHRES_IMU).

Why (2026-12-10): QGC's calibration came out wrong with its four lateral sides held 17 to 20 degrees tilted ("front side result [-9.275 0.569
-3.199]"). The tilt itself is not an error for the sensor: a proper fit (|s * (p - b)| = g for every pose, imu_check.py's fit_poses) on those very
poses gives the right calibration (offsets 0.08 -0.15 -0.29, scales 0.999 1.002 0.984; the clean poses then read 9.79-9.82). PX4 itself turned the
same poses into XSCALE 1.0417 / ZSCALE 0.957, so its computation takes each axis alone (offset = midpoint of the two sides of an axis, scale from the
axis component) and every degree of tilt goes into the result. Until that is settled, the tilt is what you can control: place the sides within a few degrees.

  scripts/imu_pose_guide.py [--connect tcp:10.42.0.1:5760]

Hold the drone on a side, wait until it says STILL and OK, then let QGC measure it. The tilt is the angle between the nearest axis and gravity: keep it under 4 degrees.
Uses the EKF-corrected signal of HIGHRES_IMU: a 0.3 m/s2 bias moves an angle by under 2 degrees, good enough to place a side (the calibration itself uses the raw data).
"""
import argparse
import sys
import time

import numpy as np

SIDES = {"x+": "tail down (x up)", "x-": "nose down", "y+": "left side down", "y-": "right side down", "z+": "upside down", "z-": "flat, right side up"}
TILT_OK = 4.0          # degrees from the axis (4 degrees changes the axis component by 0.25 %)
STILL_STD = 0.08       # m/s2 over the window


def pose_report(samples):
    """samples: (n, 3) accelerometer readings (m/s2) over about a second -> (side, tilt in degrees, still?, off-axis components)."""
    a = np.asarray(samples, float)
    mean, std = a.mean(0), a.std(0).max()
    k = int(np.abs(mean).argmax())
    side = "xyz"[k] + ("+" if mean[k] > 0 else "-")
    tilt = float(np.degrees(np.arccos(min(1.0, abs(mean[k]) / np.linalg.norm(mean)))))
    off = np.delete(mean, k)
    return side, tilt, bool(std < STILL_STD), off


def line(rep):
    side, tilt, still, off = rep
    ok = tilt < TILT_OK
    return (f"{SIDES[side]:22s} tilt {tilt:5.1f} deg  off-axis {off[0]:+5.2f} {off[1]:+5.2f} m/s2  "
            f"{'STILL' if still else 'moving'}  {'OK to measure' if ok and still else 'tilted: lean it, use a corner or a box' if not ok else ''}")


def main():
    ap = argparse.ArgumentParser(description="live tilt of each calibration side (read-only)")
    ap.add_argument("--connect", default="tcp:10.42.0.1:5760")
    a = ap.parse_args()
    from pymavlink import mavutil
    m = mavutil.mavlink_connection(a.connect)
    buf, last = [], 0.0
    print("Hold a side; Ctrl-C to stop.")
    while True:
        g = m.recv_match(type="HIGHRES_IMU", blocking=True, timeout=5)
        if g is None:
            print("no HIGHRES_IMU for 5 s")
            continue
        buf.append((g.xacc, g.yacc, g.zacc))
        buf = buf[-14:]                      # about a second at 14 Hz
        if len(buf) >= 10 and time.time() - last > 0.5:
            last = time.time()
            print("\r" + line(pose_report(buf)) + " " * 10, end="", flush=True)


if __name__ == "__main__":
    sys.exit(main())
