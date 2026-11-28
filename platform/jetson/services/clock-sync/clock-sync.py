#!/usr/bin/env python3
"""Set the Jetson's clock from the autopilot's GPS time when there is no network time.

The Jetson has no battery-backed clock: after a power-off it restarts from the time it last saved, and at the field it has no
network to correct it (one morning it was 40 minutes slow). PX4 sets its own clock from the GPS, so once it has a 3D fix (about a
minute after power-on) its SYSTEM_TIME is right. This service listens to mavlink-router, and when the Jetson's clock differs from that by
more than a few seconds and the network has not set it (systemd-timesyncd says not synchronised), it steps the clock and writes it to
the hardware clock (kept if there is a coin cell). After a big step (over a minute) it restarts mavlink-logger once, so that the log files
it opens from then on carry the right date in their names (the first minute of a boot stays under the old name).

It checks again every 10 minutes. Needs root (clock_settime, systemctl); see clock-sync.service.

    clock-sync.py [--connect tcp:127.0.0.1:5760] [--threshold 3] [--restart-over 60] [--recheck 600]
"""
import argparse
import subprocess
import sys
import time

MIN_VALID_UNIX = 1735689600          # 2025-01-01: a SYSTEM_TIME below this is an uptime clock, not a real time


def say(text):
    print(text, flush=True)


def ntp_synchronised(run=subprocess.run):
    """True when systemd-timesyncd (or chrony) has set the clock from the network."""
    try:
        out = run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() == "yes"
    except Exception:
        return False


def set_system_clock(unix):
    time.clock_settime(time.CLOCK_REALTIME, unix)
    try:
        subprocess.run(["hwclock", "--systohc"], check=False, timeout=10)      # keep it across a power-off, if there is an RTC cell
    except Exception:
        pass


def restart_logger(unit="mavlink-logger.service"):
    subprocess.run(["systemctl", "restart", unit], check=False, timeout=30)


class Watcher:
    """Feed it MAVLink messages; it decides when to step the clock. Everything it touches is injected, so tests need no Jetson."""

    def __init__(self, set_clock=set_system_clock, restart=restart_logger, ntp=ntp_synchronised, now=time.time,
                 threshold=3.0, restart_over=60.0, recheck=600.0):
        self.set_clock, self.restart, self.ntp, self.now = set_clock, restart, ntp, now
        self.threshold, self.restart_over, self.recheck = threshold, restart_over, recheck
        self.ap = None                     # (system id, component id) of the PX4 heartbeat
        self.fix = 0
        self.next_check = 0.0

    def feed(self, msg):
        """-> None (nothing to say), or (what, offset): what is 'ok', 'set', 'set+logger' or 'ntp'; offset in seconds, positive when this clock is slow."""
        kind = msg.get_type()
        src = (msg.get_srcSystem(), msg.get_srcComponent())
        if kind == "HEARTBEAT":
            if msg.autopilot == 12 and msg.type != 6:              # PX4, not a ground station
                self.ap = src
            return None
        if src != self.ap:
            return None
        if kind == "GPS_RAW_INT":
            self.fix = msg.fix_type
            return None
        if kind != "SYSTEM_TIME":
            return None
        t = self.now()
        if t < self.next_check or self.fix < 3 or msg.time_unix_usec / 1e6 < MIN_VALID_UNIX:
            return None
        self.next_check = t + self.recheck
        if self.ntp():
            return ("ntp", 0.0)
        fc = msg.time_unix_usec / 1e6
        off = fc - t
        if abs(off) <= self.threshold:
            return ("ok", off)
        self.set_clock(fc)
        if abs(off) > self.restart_over:
            self.restart()
            return ("set+logger", off)
        return ("set", off)


def describe(off):
    s = abs(round(off))
    amount = f"{s // 60} min {s % 60} s" if s >= 120 else f"{s} s"
    return f"{amount} {'slow' if off > 0 else 'fast'}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--connect", default="tcp:127.0.0.1:5760", help="mavlink-router's TCP port")
    ap.add_argument("--threshold", type=float, default=3.0, help="seconds of difference below which nothing is done")
    ap.add_argument("--restart-over", type=float, default=60.0, help="restart mavlink-logger after a step bigger than this (s)")
    ap.add_argument("--recheck", type=float, default=600.0, help="seconds between two checks")
    a = ap.parse_args(argv)
    from pymavlink import mavutil
    w = Watcher(threshold=a.threshold, restart_over=a.restart_over, recheck=a.recheck)
    while True:
        try:
            say(f"clock-sync: connecting to {a.connect}")
            m = mavutil.mavlink_connection(a.connect, source_system=252, source_component=193)
            w.ap, w.fix = None, 0
            while True:
                msg = m.recv_match(type=["HEARTBEAT", "GPS_RAW_INT", "SYSTEM_TIME"], blocking=True, timeout=30)
                if msg is None:
                    raise IOError("no message for 30 s")
                res = w.feed(msg)
                if res is None:
                    continue
                what, off = res
                if what == "ntp":
                    say("clock-sync: the network has set the clock; nothing to do")
                elif what == "ok":
                    say(f"clock-sync: the clock agrees with the autopilot's GPS time ({off:+.1f} s)")
                else:
                    say(f"clock-sync: the clock was {describe(off)} against the autopilot's GPS time; set" + ("; mavlink-logger restarted" if what == "set+logger" else ""))
        except Exception as e:
            say(f"clock-sync: {e}; retrying in 10 s")
            time.sleep(10)


if __name__ == "__main__":
    sys.exit(main())
