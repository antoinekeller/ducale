#!/usr/bin/env python3
"""Look at what ducale/geo/geolocate.py would say about the live drone, WITHOUT sending anything: read GLOBAL_POSITION_INT and ATTITUDE from PX4 (SITL or the real
Pixhawk), and print where a few pixels of the camera meet the flat ground. Tilt or turn the vehicle and watch the numbers move the way they should.

    .venv/bin/python tools/geolocate/check_live.py                       # listens on UDP 14550, the GCS port: never on 14540, which ducale holds
    .venv/bin/python tools/geolocate/check_live.py --pixel 1920 1500     # also this pixel (u, v of the 3840x2160 sensor)

Checks to make: on the ground (height < 0.5 m) it refuses; hovering level at height h with the camera 20 degrees down, the image centre must meet the ground at
h / tan(20 degrees) = 2.75 h straight ahead of the nose, at the bearing of the heading; rolling or pitching the vehicle moves the points as the signs in
tests/test_geolocate.py say (nose up: farther; right wing down: the point swings left); the top of the picture is above the horizon.
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from ducale.geo import geolocate as g        # noqa: E402
from ducale.devices.link import State            # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--connect", default="udpin:0.0.0.0:14550")
    ap.add_argument("--pixel", nargs=2, type=float, action="append", metavar=("U", "V"), help="a pixel to place (repeatable)")
    ap.add_argument("--seconds", type=float, default=0, help="keep printing for this long (default: once)")
    a = ap.parse_args(argv)
    from pymavlink import mavutil
    m = mavutil.mavlink_connection(a.connect, source_system=254, source_component=190)
    model = g.load_model()
    K = model["intrinsics"]["camera_matrix"]
    pixels = [(K[0][2], K[1][2], "image centre")] + [(u, v, f"pixel {u:g},{v:g}") for u, v in (a.pixel or [])]
    pixels += [(K[0][2], 400, "top (y=400)"), (K[0][2], 1700, "lower (y=1700)")]
    have, end = {}, time.time() + 15
    while time.time() < end:
        msg = m.recv_match(type=["GLOBAL_POSITION_INT", "ATTITUDE"], blocking=True, timeout=1)
        if msg is not None:
            have[msg.get_type()] = msg
        if len(have) == 2:
            s = State(lat=have["GLOBAL_POSITION_INT"].lat / 1e7, lon=have["GLOBAL_POSITION_INT"].lon / 1e7,
                      rel_alt=have["GLOBAL_POSITION_INT"].relative_alt / 1e3, roll=math.degrees(have["ATTITUDE"].roll),
                      pitch=math.degrees(have["ATTITUDE"].pitch), heading=math.degrees(have["ATTITUDE"].yaw) % 360)
            print(f"height {s.rel_alt:.2f} m  roll {s.roll:+.1f}  pitch {s.pitch:+.1f}  heading {s.heading:.1f}  at {s.lat:.6f}, {s.lon:.6f}"
                  f"   (camera {model['mount']['pitch_down_deg']:g} deg down)")
            for u, v, name in pixels:
                try:
                    r = g.locate((u, v), s, model)
                    print(f"  {name:<16} {g.describe(r)}   depression {r['depression_deg']:.1f} deg")
                except ValueError as e:
                    print(f"  {name:<16} refused: {e}")
            have = {}
            if time.time() > end - 14 + a.seconds or not a.seconds:
                break
            time.sleep(1.0)
            end = time.time() + 15
    else:
        print("no GLOBAL_POSITION_INT and ATTITUDE from PX4 on", a.connect, "(is the simulator running?)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
