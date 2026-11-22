#!/usr/bin/env python3
"""Look at what a MAVLink endpoint says, WITHOUT sending anything: who is on it, whether PX4 is there, armed or not, what it streams, whether it has a position.

    .venv/bin/python tools/mavlink/peek.py                          # the real drone through the Jetson's mavlink-router, over the USB link (tcp:192.168.55.1:5760)
    .venv/bin/python tools/mavlink/peek.py udpin:0.0.0.0:14550      # the simulator (its GCS port; never 14540, which ducale holds)
    .venv/bin/python tools/mavlink/peek.py tcp:127.0.0.1:5760       # on the Jetson itself

What it answers: "my drone is connected but ducale says no drone". ducale connects to a PX4 heartbeat, then wants a position (GLOBAL_POSITION_INT): a vehicle that has
no GPS fix yet (indoors, on a desk) streams the attitude and the local position but no global one, and `ducale` used to call that "no drone".
"""
import argparse
import collections
import math
import sys
import time

FIX = {0: "no GPS", 1: "no fix", 2: "2D fix", 3: "3D fix", 4: "DGPS", 5: "RTK float", 6: "RTK fixed"}
MAIN = {1: "MANUAL", 2: "ALTCTL", 3: "POSCTL", 4: "AUTO", 5: "ACRO", 6: "OFFBOARD", 7: "STABILIZED"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("address", nargs="?", default="tcp:192.168.55.1:5760")
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args(argv)
    from pymavlink import mavutil
    m = mavutil.mavlink_connection(a.address, source_system=254, source_component=190)
    kinds, heartbeats, last = collections.Counter(), {}, {}
    end = time.time() + a.seconds
    while time.time() < end:
        msg = m.recv_match(blocking=True, timeout=1)
        if msg is None:
            continue
        t = msg.get_type()
        kinds[t] += 1
        last[t] = msg
        if t == "HEARTBEAT":
            heartbeats[(msg.get_srcSystem(), msg.get_srcComponent())] = msg
    if not kinds:
        print(f"nothing received from {a.address} in {a.seconds:g} s (is the router running, the Pixhawk powered, the address right?)")
        return 1
    print(f"{sum(kinds.values())} messages in {a.seconds:g} s from {a.address}, MAVLink {m.WIRE_PROTOCOL_VERSION[0]}")
    print("who is on it:")
    for (sysid, comp), hb in sorted(heartbeats.items()):
        kind = "PX4" if hb.autopilot == 12 else "ArduPilot" if hb.autopilot == 3 else "a GCS or companion" if hb.type == 6 else f"autopilot {hb.autopilot}"
        extra = ""
        if hb.autopilot == 12:
            main, sub = (hb.custom_mode >> 16) & 255, (hb.custom_mode >> 24) & 255
            extra = f", {'ARMED' if hb.base_mode & 128 else 'disarmed'}, mode {MAIN.get(main, main)}/{sub}"
        print(f"  sysid {sysid} compid {comp}: {kind}{extra}")
    px4 = [k for k, hb in heartbeats.items() if hb.autopilot == 12]
    gcs = [k for k, hb in heartbeats.items() if hb.type == 6 and k[0] == 255]
    if not px4:
        print("-> no PX4 heartbeat: ducale will not connect")
    if len(gcs) and sum(1 for _ in gcs) and kinds["HEARTBEAT"] > 3 * a.seconds:
        print(f"-> {kinds['HEARTBEAT']} heartbeats in {a.seconds:g} s: much more than the vehicle's 1 a second: several GCS clients (an old ducale that did not let go?) are heartbeating")
    has_global = "GLOBAL_POSITION_INT" in kinds
    print("position:", "GLOBAL_POSITION_INT streamed" if has_global else "no GLOBAL_POSITION_INT (no global position estimate: no GPS fix yet?)",
          "| local position:", "yes" if "LOCAL_POSITION_NED" in kinds else "no")
    if "GPS_RAW_INT" in last:
        g = last["GPS_RAW_INT"]
        print(f"GPS: {FIX.get(g.fix_type, g.fix_type)}, {g.satellites_visible} satellites")
    elif not has_global:
        print("GPS: not reported (ask for GPS_RAW_INT, or there is no GPS)")
    if "ATTITUDE" in last:
        at = last["ATTITUDE"]
        print(f"attitude: roll {math.degrees(at.roll):+.1f}  pitch {math.degrees(at.pitch):+.1f}  yaw {math.degrees(at.yaw) % 360:.0f}")
    if "SYS_STATUS" in last:
        s = last["SYS_STATUS"]
        print(f"battery: {s.battery_remaining}%  {s.voltage_battery / 1000:.1f} V")
    print("streams (messages seen):", ", ".join(f"{k} {v}" for k, v in kinds.most_common(8)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
